// src/models/nemochonk/kernels/wide_residual.cu - 3-stream wide_residual write + dual read + RMSNorm + MXFP8 act quant.
//
// Each block processes one token (256 threads = 8 warps). Hidden size D (3072) is strided across 256 threads
// (12 elements/thread), keeping the mixed stream values in registers for zero extra global traffic.
#include "models/nemochonk/kernels/wide_residual.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kStreams = 3;
constexpr int kBlockThreads = 512;
constexpr int kWarps = kBlockThreads / 32;
constexpr int kMaxPerThread = 8;  // covers up to hidden_size = 4096 (NemoChonk uses 3072 -> 6)

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem, int tid) {
    v = warp_reduce_sum(v);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float total = (lane < kWarps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

// Compute upward power-of-2 UE8M0 scale and inverse scale matching ref-vllm wide_residual.py:88-96.
__device__ __forceinline__ void ue8m0_from_amax(float amax, uint8_t& e8m0_out, float& inv_scale_out) {
    const float scaled = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(scaled);
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    const uint32_t round_up = (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exponent + round_up;
    if (e8m0 > 254u) e8m0 = 254u;
    e8m0_out = static_cast<uint8_t>(e8m0);
    inv_scale_out = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_clamped(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    const __nv_fp8_e4m3 q(x);
    return static_cast<uint8_t>(q.__x);
}

// Stage function: optional 3-stream write + dual read + RMSNorm + optional 1x32 MXFP8 dynamic quant.
__device__ void wide_residual_write_dual_read_stage(
    int tok,
    int tid,
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    uint8_t* __restrict__ q1_fp8,
    uint8_t* __restrict__ scale1_ue8m0,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];

    const bool do_write = (update != nullptr);
    const bool do_extra = (extra_update != nullptr);
    const bool do_read1 = (read_logit1 != nullptr && norm_w1 != nullptr && out1 != nullptr);
    const bool do_read2 = (read_logit2 != nullptr && norm_w2 != nullptr && out2 != nullptr);
    const bool do_quant1 = do_read1 && (q1_fp8 != nullptr && scale1_ue8m0 != nullptr);

    float w_fac[kStreams], r_fac[kStreams];
    float f1[kStreams], f2[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        w_fac[s] = do_write ? (2.0f * sigmoid_f(write_logit[s])) : 0.0f;
        r_fac[s] = do_write ? fmaf(-max_forget, sigmoid_f(-retention_logit[s]), 1.0f) : 1.0f;
        // Exact BF16 rounding of sigmoid(read_logit) matching wide_residual.py:196.
        f1[s] = do_read1 ? __bfloat162float(__float2bfloat16(sigmoid_f(read_logit1[s]))) : 0.0f;
        f2[s] = do_read2 ? __bfloat162float(__float2bfloat16(sigmoid_f(read_logit2[s]))) : 0.0f;
    }

    __nv_bfloat16* row_s = streams + static_cast<size_t>(tok) * (kStreams * hidden_size);
    const __nv_bfloat16* row_u = do_write ? (update + static_cast<size_t>(tok) * hidden_size) : nullptr;
    const __nv_bfloat16* row_eu = do_extra ? (extra_update + static_cast<size_t>(tok) * hidden_size) : nullptr;

    float mix1_reg[kMaxPerThread];
    float mix2_reg[kMaxPerThread];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    int count = 0;
    for (int d = tid; d < hidden_size; d += kBlockThreads) {
        float u = 0.0f;
        if (do_write) {
            u = __bfloat162float(row_u[d]);
            if (do_extra) u += __bfloat162float(row_eu[d]);
        }
        float m1 = 0.0f;
        float m2 = 0.0f;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            __nv_bfloat16* ptr = row_s + static_cast<size_t>(s) * hidden_size + d;
            float xv = __bfloat162float(*ptr);
            if (do_write) {
                const __nv_bfloat16 xnew = __float2bfloat16(fmaf(u, w_fac[s], xv * r_fac[s]));
                *ptr = xnew;
                xv = __bfloat162float(xnew);
            }
            m1 = fmaf(f1[s], xv, m1);
            if (do_read2) m2 = fmaf(f2[s], xv, m2);
        }
        // Round mix to BF16 before RMSNorm variance, matching wide_residual.py:77.
        const float x1 = __bfloat162float(__float2bfloat16(m1));
        mix1_reg[count] = x1;
        ss1 = fmaf(x1, x1, ss1);
        if (do_read2) {
            const float x2 = __bfloat162float(__float2bfloat16(m2));
            mix2_reg[count] = x2;
            ss2 = fmaf(x2, x2, ss2);
        }
        ++count;
    }

    if (do_read1) {
        const float inv_rms1 = rsqrtf(block_reduce_sum(ss1, smem, tid) / static_cast<float>(hidden_size) + eps);
        __nv_bfloat16* dst1 = out1 + static_cast<size_t>(tok) * hidden_size;

        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (!do_quant1) {
            int i = 0;
            for (int d = tid; d < hidden_size; d += kBlockThreads) {
                dst1[d] = __float2bfloat16(mix1_reg[i++] * inv_rms1 * norm_w1[d]);
            }
        } else {
            // Store normed values to dst1, then quantize contiguous 32-element groups (1 warp per 32 elems).
            int i = 0;
            for (int d = tid; d < hidden_size; d += kBlockThreads) {
                dst1[d] = __float2bfloat16(mix1_reg[i++] * inv_rms1 * norm_w1[d]);
            }
            __syncthreads();
            const int n_groups = hidden_size / 32;
            uint8_t* q_row = q1_fp8 + static_cast<size_t>(tok) * hidden_size;
            uint8_t* s_row = scale1_ue8m0 + static_cast<size_t>(tok) * n_groups;
            for (int g = warp; g < n_groups; g += kWarps) {
                const int d = g * 32 + lane;
                const float y = __bfloat162float(dst1[d]);
                const float amax = warp_reduce_max(fabsf(y));
                uint8_t e8m0 = 0;
                float inv_s = 0.0f;
                ue8m0_from_amax(amax, e8m0, inv_s);
                q_row[d] = f32_to_e4m3_clamped(y * inv_s);
                if (lane == 0) s_row[g] = e8m0;
            }
        }
    }

    if (do_read2) {
        const float inv_rms2 = rsqrtf(block_reduce_sum(ss2, smem, tid) / static_cast<float>(hidden_size) + eps);
        __nv_bfloat16* dst2 = out2 + static_cast<size_t>(tok) * hidden_size;
        int i = 0;
        for (int d = tid; d < hidden_size; d += kBlockThreads) {
            dst2[d] = __float2bfloat16(mix2_reg[i++] * inv_rms2 * norm_w2[d]);
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kBlockThreads) void wide_residual_write_dual_read_kernel(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    uint8_t* __restrict__ q1_fp8,
    uint8_t* __restrict__ scale1_ue8m0,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    int hidden_size,
    float eps) {
    wide_residual_write_dual_read_stage(
        blockIdx.x, threadIdx.x, streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit1, norm_w1, out1, q1_fp8, scale1_ue8m0, read_logit2, norm_w2, out2, hidden_size, eps);
}

void launch_wide_residual_write_dual_read(
    __nv_bfloat16* streams,
    const __nv_bfloat16* update,
    const __nv_bfloat16* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit1,
    const float* norm_w1,
    __nv_bfloat16* out1,
    uint8_t* q1_fp8,
    uint8_t* scale1_ue8m0,
    const float* read_logit2,
    const float* norm_w2,
    __nv_bfloat16* out2,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    wide_residual_write_dual_read_kernel<<<num_tokens, kBlockThreads, 0, stream>>>(
        streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit1, norm_w1, out1, q1_fp8, scale1_ue8m0, read_logit2, norm_w2, out2, hidden_size, eps);
}

void launch_wide_residual_readout(
    const __nv_bfloat16* streams,
    const float* read_logit,
    const float* norm_w,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    wide_residual_write_dual_read_kernel<<<num_tokens, kBlockThreads, 0, stream>>>(
        const_cast<__nv_bfloat16*>(streams), nullptr, nullptr, nullptr, nullptr, 0.0f,
        read_logit, norm_w, out, nullptr, nullptr, nullptr, nullptr, nullptr, hidden_size, eps);
}

}  // namespace basalt::models::nemochonk
