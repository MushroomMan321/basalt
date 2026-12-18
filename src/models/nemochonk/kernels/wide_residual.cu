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
constexpr int kBlockThreads = 256;
constexpr int kWarps = kBlockThreads / 32;
constexpr int kMaxVecPerThread = 4;  // 4 x uint2 (16 BF16s) per thread -> covers up to hidden_size = 4096 (3072 -> 3)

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

// Single-barrier dual block reduction for ss1 and ss2 simultaneously (1 __syncthreads instead of 6!).
__device__ __forceinline__ void block_reduce_sum2(float v1, float v2, float* smem1, float* smem2, int tid,
                                                  float& out1, float& out2) {
    v1 = warp_reduce_sum(v1);
    v2 = warp_reduce_sum(v2);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        smem1[warp] = v1;
        smem2[warp] = v2;
    }
    __syncthreads();
    float t1 = (lane < kWarps) ? smem1[lane] : 0.0f;
    float t2 = (lane < kWarps) ? smem2[lane] : 0.0f;
    out1 = warp_reduce_sum(t1);
    out2 = warp_reduce_sum(t2);
}

__device__ __forceinline__ float4 bf16x4_load(const __nv_bfloat16* ptr) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void bf16x4_store(__nv_bfloat16* ptr, float a, float b, float c, float d) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&lo);
    raw.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(ptr) = raw;
}

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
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
    __shared__ float smem1[kWarps];
    __shared__ float smem2[kWarps];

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
        f1[s] = do_read1 ? bf16_round(sigmoid_f(read_logit1[s])) : 0.0f;
        f2[s] = do_read2 ? bf16_round(sigmoid_f(read_logit2[s])) : 0.0f;
    }

    __nv_bfloat16* row_s = streams + static_cast<size_t>(tok) * (kStreams * hidden_size);
    const __nv_bfloat16* row_u = do_write ? (update + static_cast<size_t>(tok) * hidden_size) : nullptr;
    const __nv_bfloat16* row_eu = do_extra ? (extra_update + static_cast<size_t>(tok) * hidden_size) : nullptr;

    float4 mix1_reg[kMaxVecPerThread];
    float4 mix2_reg[kMaxVecPerThread];
    float ss1 = 0.0f;
    float ss2 = 0.0f;

    const int n_vec = hidden_size / 4;
    int count = 0;
    for (int v = tid; v < n_vec; v += kBlockThreads) {
        const int d = v * 4;
        float4 u = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (do_write) {
            u = bf16x4_load(row_u + d);
            if (do_extra) {
                const float4 eu = bf16x4_load(row_eu + d);
                u.x += eu.x; u.y += eu.y; u.z += eu.z; u.w += eu.w;
            }
        }
        float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            __nv_bfloat16* ptr = row_s + static_cast<size_t>(s) * hidden_size + d;
            float4 xv = bf16x4_load(ptr);
            if (do_write) {
                const float nx = bf16_round(fmaf(u.x, w_fac[s], xv.x * r_fac[s]));
                const float ny = bf16_round(fmaf(u.y, w_fac[s], xv.y * r_fac[s]));
                const float nz = bf16_round(fmaf(u.z, w_fac[s], xv.z * r_fac[s]));
                const float nw = bf16_round(fmaf(u.w, w_fac[s], xv.w * r_fac[s]));
                bf16x4_store(ptr, nx, ny, nz, nw);
                xv = make_float4(nx, ny, nz, nw);
            }
            m1.x = fmaf(f1[s], xv.x, m1.x);
            m1.y = fmaf(f1[s], xv.y, m1.y);
            m1.z = fmaf(f1[s], xv.z, m1.z);
            m1.w = fmaf(f1[s], xv.w, m1.w);
            if (do_read2) {
                m2.x = fmaf(f2[s], xv.x, m2.x);
                m2.y = fmaf(f2[s], xv.y, m2.y);
                m2.z = fmaf(f2[s], xv.z, m2.z);
                m2.w = fmaf(f2[s], xv.w, m2.w);
            }
        }
        const float4 x1 = make_float4(bf16_round(m1.x), bf16_round(m1.y), bf16_round(m1.z), bf16_round(m1.w));
        mix1_reg[count] = x1;
        ss1 = fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, fmaf(x1.w, x1.w, ss1))));
        if (do_read2) {
            const float4 x2 = make_float4(bf16_round(m2.x), bf16_round(m2.y), bf16_round(m2.z), bf16_round(m2.w));
            mix2_reg[count] = x2;
            ss2 = fmaf(x2.x, x2.x, fmaf(x2.y, x2.y, fmaf(x2.z, x2.z, fmaf(x2.w, x2.w, ss2))));
        }
        ++count;
    }

    float tot1 = 0.0f, tot2 = 0.0f;
    if (do_read1 || do_read2) {
        block_reduce_sum2(ss1, ss2, smem1, smem2, tid, tot1, tot2);
    }

    if (do_read1) {
        const float inv_rms1 = rsqrtf(tot1 / static_cast<float>(hidden_size) + eps);
        __nv_bfloat16* dst1 = out1 + static_cast<size_t>(tok) * hidden_size;

        int i = 0;
        for (int v = tid; v < n_vec; v += kBlockThreads) {
            const int d = v * 4;
            const float4 nw = *reinterpret_cast<const float4*>(norm_w1 + d);
            const float4 x1 = mix1_reg[i++];
            bf16x4_store(dst1 + d, x1.x * inv_rms1 * nw.x, x1.y * inv_rms1 * nw.y,
                         x1.z * inv_rms1 * nw.z, x1.w * inv_rms1 * nw.w);
        }
        if (do_quant1) {
            __syncthreads();
            const int lane = tid & 31;
            const int warp = tid >> 5;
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
        const float inv_rms2 = rsqrtf(tot2 / static_cast<float>(hidden_size) + eps);
        __nv_bfloat16* dst2 = out2 + static_cast<size_t>(tok) * hidden_size;
        int i = 0;
        for (int v = tid; v < n_vec; v += kBlockThreads) {
            const int d = v * 4;
            const float4 nw = *reinterpret_cast<const float4*>(norm_w2 + d);
            const float4 x2 = mix2_reg[i++];
            bf16x4_store(dst2 + d, x2.x * inv_rms2 * nw.x, x2.y * inv_rms2 * nw.y,
                         x2.z * inv_rms2 * nw.z, x2.w * inv_rms2 * nw.w);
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
