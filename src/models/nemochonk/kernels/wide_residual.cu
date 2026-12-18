// src/models/nemochonk/kernels/wide_residual.cu - 3-stream wide_residual write + dual read + RMSNorm + MXFP8 act quant.
//
// Each block processes one token (256 threads = 8 warps). Hidden size D (3072) is strided across 256 threads
// (12 elements/thread), keeping the mixed stream values in registers for zero extra global traffic.
#include "models/nemochonk/kernels/wide_residual.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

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
    float eps,
    bool skip_stream_store) {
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
                if (!skip_stream_store) {
                    bf16x4_store(ptr, nx, ny, nz, nw);
                }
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

__device__ __forceinline__ void bf16x8_load(const __nv_bfloat16* ptr, float (&out)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void bf16x8_store(__nv_bfloat16* ptr, const float (&v)[8]) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&b0);
    raw.y = *reinterpret_cast<const uint32_t*>(&b1);
    raw.z = *reinterpret_cast<const uint32_t*>(&b2);
    raw.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(ptr) = raw;
}

// Single-pass 384-thread (12-warp) 128-bit vectorized stage for hidden_size == 3072 (8 BF16s per thread).
__device__ void wide_residual_write_dual_read_3072_stage(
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
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    float eps,
    bool skip_stream_store) {
    constexpr int kHidden = 3072;
    constexpr int kFastWarps = 12;
    __shared__ float smem1[kFastWarps];
    __shared__ float smem2[kFastWarps];

    const bool do_write = (update != nullptr);
    const bool do_extra = (extra_update != nullptr);
    const bool do_read1 = (read_logit1 != nullptr && norm_w1 != nullptr && out1 != nullptr);
    const bool do_read2 = (read_logit2 != nullptr && norm_w2 != nullptr && out2 != nullptr);

    float w_fac[kStreams], r_fac[kStreams], f1[kStreams], f2[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        w_fac[s] = do_write ? (2.0f * sigmoid_f(write_logit[s])) : 0.0f;
        r_fac[s] = do_write ? fmaf(-max_forget, sigmoid_f(-retention_logit[s]), 1.0f) : 1.0f;
        f1[s] = do_read1 ? bf16_round(sigmoid_f(read_logit1[s])) : 0.0f;
        f2[s] = do_read2 ? bf16_round(sigmoid_f(read_logit2[s])) : 0.0f;
    }

    const int d = tid * 8;
    __nv_bfloat16* row_s = streams + static_cast<size_t>(tok) * (kStreams * kHidden);

    float u[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (do_write) {
        bf16x8_load(update + static_cast<size_t>(tok) * kHidden + d, u);
        if (do_extra) {
            float eu[8];
            bf16x8_load(extra_update + static_cast<size_t>(tok) * kHidden + d, eu);
#pragma unroll
            for (int i = 0; i < 8; ++i) u[i] += eu[i];
        }
    }

    float m1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        __nv_bfloat16* ptr = row_s + static_cast<size_t>(s) * kHidden + d;
        float xv[8];
        bf16x8_load(ptr, xv);
        if (do_write) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xv[i] = bf16_round(fmaf(u[i], w_fac[s], xv[i] * r_fac[s]));
            }
            if (!skip_stream_store) {
                bf16x8_store(ptr, xv);
            }
        }
        if (do_read1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) m1[i] = fmaf(f1[s], xv[i], m1[i]);
        }
        if (do_read2) {
#pragma unroll
            for (int i = 0; i < 8; ++i) m2[i] = fmaf(f2[s], xv[i], m2[i]);
        }
    }

    float ss1 = 0.0f, ss2 = 0.0f;
    if (do_read1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m1[i] = bf16_round(m1[i]);
            ss1 = fmaf(m1[i], m1[i], ss1);
        }
    }
    if (do_read2) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            m2[i] = bf16_round(m2[i]);
            ss2 = fmaf(m2[i], m2[i], ss2);
        }
    }

    float tot1 = 0.0f, tot2 = 0.0f;
    if (do_read1 || do_read2) {
        ss1 = warp_reduce_sum(ss1);
        ss2 = warp_reduce_sum(ss2);
        const int lane = tid & 31;
        const int warp = tid >> 5;
        if (lane == 0) {
            smem1[warp] = ss1;
            smem2[warp] = ss2;
        }
        __syncthreads();
        const float t1 = (lane < kFastWarps) ? smem1[lane] : 0.0f;
        const float t2 = (lane < kFastWarps) ? smem2[lane] : 0.0f;
        tot1 = warp_reduce_sum(t1);
        tot2 = warp_reduce_sum(t2);
    }

    if (do_read1) {
        const float inv_rms1 = rsqrtf(tot1 * (1.0f / static_cast<float>(kHidden)) + eps);
        const float4 nw_lo = *reinterpret_cast<const float4*>(norm_w1 + d);
        const float4 nw_hi = *reinterpret_cast<const float4*>(norm_w1 + d + 4);
        float y1[8] = {
            m1[0] * inv_rms1 * nw_lo.x, m1[1] * inv_rms1 * nw_lo.y,
            m1[2] * inv_rms1 * nw_lo.z, m1[3] * inv_rms1 * nw_lo.w,
            m1[4] * inv_rms1 * nw_hi.x, m1[5] * inv_rms1 * nw_hi.y,
            m1[6] * inv_rms1 * nw_hi.z, m1[7] * inv_rms1 * nw_hi.w};
        bf16x8_store(out1 + static_cast<size_t>(tok) * kHidden + d, y1);
    }
    if (do_read2) {
        const float inv_rms2 = rsqrtf(tot2 * (1.0f / static_cast<float>(kHidden)) + eps);
        const float4 nw_lo = *reinterpret_cast<const float4*>(norm_w2 + d);
        const float4 nw_hi = *reinterpret_cast<const float4*>(norm_w2 + d + 4);
        float y2[8] = {
            m2[0] * inv_rms2 * nw_lo.x, m2[1] * inv_rms2 * nw_lo.y,
            m2[2] * inv_rms2 * nw_lo.z, m2[3] * inv_rms2 * nw_lo.w,
            m2[4] * inv_rms2 * nw_hi.x, m2[5] * inv_rms2 * nw_hi.y,
            m2[6] * inv_rms2 * nw_hi.z, m2[7] * inv_rms2 * nw_hi.w};
        bf16x8_store(out2 + static_cast<size_t>(tok) * kHidden + d, y2);
    }
}

__device__ __forceinline__ float subwarp4_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float4 bf16x4_u2_load(uint2 raw) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ uint2 f4_to_bf16x4_u2(float a, float b, float c, float d) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&lo);
    raw.y = *reinterpret_cast<const uint32_t*>(&hi);
    return raw;
}

// 384-thread (1 uint4 = 8 BF16s/thread) specialized stage for hidden_size == 3072 with fused 128x4 swizzled MXFP8 quant.
template <bool DO_WRITE, bool DO_EXTRA, bool DO_READ2, bool EMIT_BF16>
__device__ void wide_residual_384_quant_swz_stage(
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
    uint32_t* __restrict__ q1_u32,
    uint8_t* __restrict__ scale1_swz,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    uint32_t* __restrict__ q2_u32,
    uint8_t* __restrict__ scale2_swz,
    int num_tokens,
    float eps) {
    constexpr int kHidden = 3072;
    constexpr int kBlocks128 = kHidden / 128;  // 24
    constexpr int kWarps384 = 12;
    if (tok >= num_tokens) {
        if (tid < kBlocks128) {
            const size_t idx =
                (static_cast<size_t>(tok / 128) * kBlocks128 + tid) * 512u +
                static_cast<size_t>(tok % 32) * 16u +
                static_cast<size_t>((tok % 128) / 32) * 4u;
            *reinterpret_cast<uint32_t*>(scale1_swz + idx) = 0u;
            if constexpr (DO_READ2) {
                if (scale2_swz != nullptr) {
                    *reinterpret_cast<uint32_t*>(scale2_swz + idx) = 0u;
                }
            }
        }
        return;
    }

    __shared__ float sm1[kWarps384];
    __shared__ float sm2[kWarps384];
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float wf[kStreams], rf[kStreams], f1[kStreams], f2[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        wf[s] = DO_WRITE ? (2.0f * sigmoid_f(write_logit[s])) : 0.0f;
        rf[s] = DO_WRITE ? fmaf(-max_forget, sigmoid_f(-retention_logit[s]), 1.0f) : 1.0f;
        f1[s] = bf16_round(sigmoid_f(read_logit1[s]));
        f2[s] = DO_READ2 ? bf16_round(sigmoid_f(read_logit2[s])) : 0.0f;
    }

    const int d = tid * 8;
    __nv_bfloat16* row_s = streams + static_cast<size_t>(tok) * (kStreams * kHidden);
    float4 u0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 u1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (DO_WRITE) {
        const uint4 u_raw = *reinterpret_cast<const uint4*>(update + static_cast<size_t>(tok) * kHidden + d);
        u0 = bf16x4_u2_load({u_raw.x, u_raw.y});
        u1 = bf16x4_u2_load({u_raw.z, u_raw.w});
        if constexpr (DO_EXTRA) {
            const uint4 eu_raw = *reinterpret_cast<const uint4*>(extra_update + static_cast<size_t>(tok) * kHidden + d);
            const float4 eu0 = bf16x4_u2_load({eu_raw.x, eu_raw.y});
            const float4 eu1 = bf16x4_u2_load({eu_raw.z, eu_raw.w});
            u0.x += eu0.x; u0.y += eu0.y; u0.z += eu0.z; u0.w += eu0.w;
            u1.x += eu1.x; u1.y += eu1.y; u1.z += eu1.z; u1.w += eu1.w;
        }
    }

    float4 m10 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m11 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m20 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m21 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        __nv_bfloat16* ptr = row_s + static_cast<size_t>(s) * kHidden + d;
        const uint4 x_raw = *reinterpret_cast<const uint4*>(ptr);
        float4 x0 = bf16x4_u2_load({x_raw.x, x_raw.y});
        float4 x1 = bf16x4_u2_load({x_raw.z, x_raw.w});
        if constexpr (DO_WRITE) {
            x0.x = bf16_round(fmaf(u0.x, wf[s], x0.x * rf[s]));
            x0.y = bf16_round(fmaf(u0.y, wf[s], x0.y * rf[s]));
            x0.z = bf16_round(fmaf(u0.z, wf[s], x0.z * rf[s]));
            x0.w = bf16_round(fmaf(u0.w, wf[s], x0.w * rf[s]));
            x1.x = bf16_round(fmaf(u1.x, wf[s], x1.x * rf[s]));
            x1.y = bf16_round(fmaf(u1.y, wf[s], x1.y * rf[s]));
            x1.z = bf16_round(fmaf(u1.z, wf[s], x1.z * rf[s]));
            x1.w = bf16_round(fmaf(u1.w, wf[s], x1.w * rf[s]));
            const uint2 o0 = f4_to_bf16x4_u2(x0.x, x0.y, x0.z, x0.w);
            const uint2 o1 = f4_to_bf16x4_u2(x1.x, x1.y, x1.z, x1.w);
            *reinterpret_cast<uint4*>(ptr) = make_uint4(o0.x, o0.y, o1.x, o1.y);
        }
        m10.x = fmaf(f1[s], x0.x, m10.x);
        m10.y = fmaf(f1[s], x0.y, m10.y);
        m10.z = fmaf(f1[s], x0.z, m10.z);
        m10.w = fmaf(f1[s], x0.w, m10.w);
        m11.x = fmaf(f1[s], x1.x, m11.x);
        m11.y = fmaf(f1[s], x1.y, m11.y);
        m11.z = fmaf(f1[s], x1.z, m11.z);
        m11.w = fmaf(f1[s], x1.w, m11.w);
        if constexpr (DO_READ2) {
            m20.x = fmaf(f2[s], x0.x, m20.x);
            m20.y = fmaf(f2[s], x0.y, m20.y);
            m20.z = fmaf(f2[s], x0.z, m20.z);
            m20.w = fmaf(f2[s], x0.w, m20.w);
            m21.x = fmaf(f2[s], x1.x, m21.x);
            m21.y = fmaf(f2[s], x1.y, m21.y);
            m21.z = fmaf(f2[s], x1.z, m21.z);
            m21.w = fmaf(f2[s], x1.w, m21.w);
        }
    }

    m10.x = bf16_round(m10.x); m10.y = bf16_round(m10.y); m10.z = bf16_round(m10.z); m10.w = bf16_round(m10.w);
    m11.x = bf16_round(m11.x); m11.y = bf16_round(m11.y); m11.z = bf16_round(m11.z); m11.w = bf16_round(m11.w);
    float ss1 = fmaf(m10.x, m10.x, fmaf(m10.y, m10.y, fmaf(m10.z, m10.z, fmaf(m10.w, m10.w,
                fmaf(m11.x, m11.x, fmaf(m11.y, m11.y, fmaf(m11.z, m11.z, m11.w * m11.w)))))));
    ss1 = warp_reduce_sum(ss1);
    float ss2 = 0.0f;
    if constexpr (DO_READ2) {
        m20.x = bf16_round(m20.x); m20.y = bf16_round(m20.y); m20.z = bf16_round(m20.z); m20.w = bf16_round(m20.w);
        m21.x = bf16_round(m21.x); m21.y = bf16_round(m21.y); m21.z = bf16_round(m21.z); m21.w = bf16_round(m21.w);
        ss2 = fmaf(m20.x, m20.x, fmaf(m20.y, m20.y, fmaf(m20.z, m20.z, fmaf(m20.w, m20.w,
              fmaf(m21.x, m21.x, fmaf(m21.y, m21.y, fmaf(m21.z, m21.z, m21.w * m21.w)))))));
        ss2 = warp_reduce_sum(ss2);
    }
    if (lane == 0) {
        sm1[warp] = ss1;
        if constexpr (DO_READ2) sm2[warp] = ss2;
    }
    __syncthreads();
    const float tot1 = warp_reduce_sum((lane < kWarps384) ? sm1[lane] : 0.0f);
    const float inv1 = rsqrtf(tot1 * (1.0f / static_cast<float>(kHidden)) + eps);

    const float4 nw10 = __ldg(reinterpret_cast<const float4*>(norm_w1 + d));
    const float4 nw11 = __ldg(reinterpret_cast<const float4*>(norm_w1 + d + 4));
    const uint2 y0_u2 = f4_to_bf16x4_u2(m10.x * inv1 * nw10.x, m10.y * inv1 * nw10.y,
                                        m10.z * inv1 * nw10.z, m10.w * inv1 * nw10.w);
    const uint2 y1_u2 = f4_to_bf16x4_u2(m11.x * inv1 * nw11.x, m11.y * inv1 * nw11.y,
                                        m11.z * inv1 * nw11.z, m11.w * inv1 * nw11.w);
    if constexpr (EMIT_BF16) {
        *reinterpret_cast<uint4*>(out1 + static_cast<size_t>(tok) * kHidden + d) =
            make_uint4(y0_u2.x, y0_u2.y, y1_u2.x, y1_u2.y);
    }

    const float4 y0 = bf16x4_u2_load(y0_u2);
    const float4 y1 = bf16x4_u2_load(y1_u2);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                       fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    amax = subwarp4_reduce_max(amax);
    uint8_t e8 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8, inv_s);
    const uint32_t q0 = f32x4_to_e4m3x4(y0.x * inv_s, y0.y * inv_s, y0.z * inv_s, y0.w * inv_s);
    const uint32_t q1 = f32x4_to_e4m3x4(y1.x * inv_s, y1.y * inv_s, y1.z * inv_s, y1.w * inv_s);
    *reinterpret_cast<uint2*>(q1_u32 + static_cast<size_t>(tok) * (kHidden / 4) + tid * 2) = make_uint2(q0, q1);

    const int half_base = lane & 16;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), half_base + 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), half_base + 4);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), half_base + 8);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), half_base + 12);
    if ((lane & 15) == 0) {
        const int b = tid >> 4;
        const size_t idx =
            (static_cast<size_t>(tok / 128) * kBlocks128 + b) * 512u +
            static_cast<size_t>(tok % 32) * 16u +
            static_cast<size_t>((tok % 128) / 32) * 4u;
        *reinterpret_cast<uint32_t*>(scale1_swz + idx) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }

    if constexpr (DO_READ2) {
        const float tot2 = warp_reduce_sum((lane < kWarps384) ? sm2[lane] : 0.0f);
        const float inv2 = rsqrtf(tot2 * (1.0f / static_cast<float>(kHidden)) + eps);
        const float4 nw20 = __ldg(reinterpret_cast<const float4*>(norm_w2 + d));
        const float4 nw21 = __ldg(reinterpret_cast<const float4*>(norm_w2 + d + 4));
        const uint2 z0 = f4_to_bf16x4_u2(m20.x * inv2 * nw20.x, m20.y * inv2 * nw20.y,
                                         m20.z * inv2 * nw20.z, m20.w * inv2 * nw20.w);
        const uint2 z1 = f4_to_bf16x4_u2(m21.x * inv2 * nw21.x, m21.y * inv2 * nw21.y,
                                         m21.z * inv2 * nw21.z, m21.w * inv2 * nw21.w);
        *reinterpret_cast<uint4*>(out2 + static_cast<size_t>(tok) * kHidden + d) =
            make_uint4(z0.x, z0.y, z1.x, z1.y);
        if (q2_u32 != nullptr && scale2_swz != nullptr) {
            const float4 w0 = bf16x4_u2_load(z0);
            const float4 w1 = bf16x4_u2_load(z1);
            float amax2 = fmaxf(fmaxf(fmaxf(fabsf(w0.x), fabsf(w0.y)), fmaxf(fabsf(w0.z), fabsf(w0.w))),
                                fmaxf(fmaxf(fabsf(w1.x), fabsf(w1.y)), fmaxf(fabsf(w1.z), fabsf(w1.w))));
            amax2 = subwarp4_reduce_max(amax2);
            uint8_t e8_2 = 0;
            float inv_s2 = 0.0f;
            ue8m0_from_amax(amax2, e8_2, inv_s2);
            const uint32_t q20 = f32x4_to_e4m3x4(w0.x * inv_s2, w0.y * inv_s2, w0.z * inv_s2, w0.w * inv_s2);
            const uint32_t q21 = f32x4_to_e4m3x4(w1.x * inv_s2, w1.y * inv_s2, w1.z * inv_s2, w1.w * inv_s2);
            *reinterpret_cast<uint2*>(q2_u32 + static_cast<size_t>(tok) * (kHidden / 4) + tid * 2) = make_uint2(q20, q21);
            const uint32_t r0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8_2), half_base + 0);
            const uint32_t r1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8_2), half_base + 4);
            const uint32_t r2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8_2), half_base + 8);
            const uint32_t r3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8_2), half_base + 12);
            if ((lane & 15) == 0) {
                const int b = tid >> 4;
                const size_t idx =
                    (static_cast<size_t>(tok / 128) * kBlocks128 + b) * 512u +
                    static_cast<size_t>(tok % 32) * 16u +
                    static_cast<size_t>((tok % 128) / 32) * 4u;
                *reinterpret_cast<uint32_t*>(scale2_swz + idx) = r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
            }
        }
    }
}

template <bool DO_WRITE, bool DO_EXTRA, bool DO_READ2, bool EMIT_BF16>
__global__ __launch_bounds__(384, 2) void wide_residual_384_quant_swz_kernel(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    uint32_t* __restrict__ q1_u32,
    uint8_t* __restrict__ scale1_swz,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    uint32_t* __restrict__ q2_u32,
    uint8_t* __restrict__ scale2_swz,
    int num_tokens,
    float eps) {
    wide_residual_384_quant_swz_stage<DO_WRITE, DO_EXTRA, DO_READ2, EMIT_BF16>(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit1, norm_w1, out1, q1_u32, scale1_swz, read_logit2, norm_w2, out2,
        q2_u32, scale2_swz, num_tokens, eps);
}
}  // namespace

extern "C" __global__ __launch_bounds__(384) void wide_residual_write_dual_read_3072_kernel(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit1,
    const float* __restrict__ norm_w1,
    __nv_bfloat16* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const float* __restrict__ norm_w2,
    __nv_bfloat16* __restrict__ out2,
    float eps,
    bool skip_stream_store) {
    wide_residual_write_dual_read_3072_stage(
        blockIdx.x, threadIdx.x, streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, eps, skip_stream_store);
}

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
    float eps,
    bool skip_stream_store) {
    wide_residual_write_dual_read_stage(
        blockIdx.x, threadIdx.x, streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit1, norm_w1, out1, q1_fp8, scale1_ue8m0, read_logit2, norm_w2, out2, hidden_size, eps,
        skip_stream_store);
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
    cudaStream_t stream,
    bool skip_stream_store) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    if (hidden_size == 3072 && q1_fp8 == nullptr && scale1_ue8m0 == nullptr) {
        wide_residual_write_dual_read_3072_kernel<<<num_tokens, 384, 0, stream>>>(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, read_logit2, norm_w2, out2, eps, skip_stream_store);
        return;
    }
    wide_residual_write_dual_read_kernel<<<num_tokens, kBlockThreads, 0, stream>>>(
        streams, update, extra_update, write_logit, retention_logit, max_forget,
        read_logit1, norm_w1, out1, q1_fp8, scale1_ue8m0, read_logit2, norm_w2, out2, hidden_size, eps,
        skip_stream_store);
}

void launch_wide_residual_write_dual_read_swz(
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
    uint8_t* scale1_swz,
    const float* read_logit2,
    const float* norm_w2,
    __nv_bfloat16* out2,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream,
    uint8_t* q2_fp8,
    uint8_t* scale2_swz) {
    if (num_tokens <= 0 || hidden_size != 3072 || q1_fp8 == nullptr || scale1_swz == nullptr) {
        launch_wide_residual_write_dual_read(
            streams, update, extra_update, write_logit, retention_logit, max_forget,
            read_logit1, norm_w1, out1, nullptr, nullptr, read_logit2, norm_w2, out2,
            num_tokens, hidden_size, eps, stream);
        return;
    }
    const int m_pad = ((num_tokens + 127) / 128) * 128;
    const bool dw = (update != nullptr);
    const bool de = dw && (extra_update != nullptr);
    const bool dr2 = (read_logit2 != nullptr && norm_w2 != nullptr && out2 != nullptr);
    const bool eb = (out1 != nullptr);
    uint32_t* q1_u32 = reinterpret_cast<uint32_t*>(q1_fp8);
    uint32_t* q2_u32 = reinterpret_cast<uint32_t*>(q2_fp8);
    auto dispatch = [&](auto tw, auto te, auto tr2, auto teb) {
        wide_residual_384_quant_swz_kernel<decltype(tw)::value, decltype(te)::value, decltype(tr2)::value, decltype(teb)::value>
            <<<m_pad, 384, 0, stream>>>(
                streams, update, extra_update, write_logit, retention_logit, max_forget,
                read_logit1, norm_w1, out1, q1_u32, scale1_swz, read_logit2, norm_w2, out2,
                q2_u32, scale2_swz, num_tokens, eps);
    };
    if (!dw) {
        if (dr2) {
            if (eb) dispatch(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
            else dispatch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            if (eb) dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
            else dispatch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        }
    } else if (!de) {
        if (dr2) {
            if (eb) dispatch(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
            else dispatch(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            if (eb) dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
            else dispatch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (dr2) {
            if (eb) dispatch(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
            else dispatch(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (eb) dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{});
            else dispatch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        }
    }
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
    if (hidden_size == 3072) {
        wide_residual_write_dual_read_3072_kernel<<<num_tokens, 384, 0, stream>>>(
            const_cast<__nv_bfloat16*>(streams), nullptr, nullptr, nullptr, nullptr, 0.0f,
            read_logit, norm_w, out, nullptr, nullptr, nullptr, eps, false);
        return;
    }
    wide_residual_write_dual_read_kernel<<<num_tokens, kBlockThreads, 0, stream>>>(
        const_cast<__nv_bfloat16*>(streams), nullptr, nullptr, nullptr, nullptr, 0.0f,
        read_logit, norm_w, out, nullptr, nullptr, nullptr, nullptr, nullptr, hidden_size, eps, false);
}


}  // namespace basalt::models::nemochonk
