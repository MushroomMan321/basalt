// src/models/nemochonk/kernels/mxfp8_linear.cu - Multi-token weight-reusing block_mxfp8 (type 46) GEMV,
// dynamic 1x32 MXFP8 activation quantizer, and prefill BF16 dequantizer for sm_120a / sm_121a.
#include "models/nemochonk/kernels/mxfp8_linear.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kMxfp8BlockBytes = 132;  // 4 UE8M0 scale bytes + 128 E4M3 code bytes per 128 values
constexpr int kWarpsPerBlock = 8;
constexpr int kBlockThreads = kWarpsPerBlock * 32;  // 256
constexpr int kGemvWarps = 4;
constexpr int kGemvThreads = kGemvWarps * 32;       // 128 (higher CTA count across 188 SMs)
constexpr int kMaxTileT = 4;                        // read weight matrix ONCE across up to 4 tokens (MTP verify / c=4)!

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

__device__ __forceinline__ float4 e4m3x4_to_f4(uint32_t packed) {
    __nv_fp8x4_e4m3 q;
    q.__x = packed;
    return static_cast<float4>(q);
}

__device__ __forceinline__ uint32_t e4m3x2_scaled_to_bf16x2_u32(uint16_t packed, float sc) {
    __nv_fp8x2_e4m3 q;
    q.__x = packed;
    const float2 f = static_cast<float2>(q);
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void mma_bf16_m16n8k16_f32(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    const uint32_t u = static_cast<uint32_t>(e);
    return (u == 0xFFu) ? 0.0f : ((u == 0u) ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23));
}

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

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    const __nv_fp8_e4m3 q(x);
    return static_cast<uint8_t>(q.__x);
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

__device__ __forceinline__ float subwarp8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float4 bf16x4_to_f4(uint2 raw) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// Stage 1: Dynamic 1x32 MXFP8 activation quantization (1 warp per 32-element group).
__device__ void quant_act_mxfp8_1x32_stage(
    int tok,
    int grp_block,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ x_fp8,
    uint8_t* __restrict__ x_scale,
    int K) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_groups = K / 32;
    const int g = grp_block * kWarpsPerBlock + warp;
    if (g >= n_groups) return;

    const int col = g * 32 + lane;
    const float v = __bfloat162float(x_bf16[static_cast<size_t>(tok) * K + col]);
    const float amax = warp_reduce_max(fabsf(v));
    uint8_t e8m0 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8m0, inv_s);
    x_fp8[static_cast<size_t>(tok) * K + col] = f32_to_e4m3(v * inv_s);
    if (lane == 0) {
        x_scale[static_cast<size_t>(tok) * n_groups + g] = e8m0;
    }
}

// Stage 2: Multi-token weight-reusing block_mxfp8 GEMV (1..4 tokens processed per weight read!).
// Reads each 132B weight block ONCE via 128B-coalesced __ldcs, and accumulates up to 4 tokens in registers.
template <int TILE_T>
__device__ void mxfp8_linear_gemv_tiled_stage(
    int tok_base,
    int row_block,
    int tid,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K) {
    extern __shared__ uint32_t smem_raw[];
    const int n_u32 = K / 4;
    const int n_groups = K / 32;
    const int valid_t = min(TILE_T, num_tokens - tok_base);

    uint32_t* sx_u32 = smem_raw;
    float* sxs = reinterpret_cast<float*>(smem_raw + static_cast<size_t>(TILE_T) * n_u32);

    for (int t = 0; t < valid_t; ++t) {
        const uint32_t* x_row_u32 = reinterpret_cast<const uint32_t*>(x_fp8 + static_cast<size_t>(tok_base + t) * K);
        const uint8_t* xs_row = x_scale + static_cast<size_t>(tok_base + t) * n_groups;
        uint32_t* dst_x = sx_u32 + static_cast<size_t>(t) * n_u32;
        float* dst_s = sxs + static_cast<size_t>(t) * n_groups;
        for (int i = tid; i < n_u32; i += kGemvThreads) dst_x[i] = x_row_u32[i];
        for (int g = tid; g < n_groups; g += kGemvThreads) dst_s[g] = ue8m0_to_f32(xs_row[g]);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * kGemvWarps + warp;
    if (row >= N) return;

    const int n_blocks = K / 128;
    const int sb = lane >> 3;
    const uint8_t* w_row = w_mxfp8 + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * kMxfp8BlockBytes;

    float acc[TILE_T];
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * kMxfp8BlockBytes;
        const float sw = ue8m0_to_f32(__ldcs(blk + sb));
        const float4 wf = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(blk + 4) + lane));

#pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < valid_t) {
                const float sc = sw * sxs[static_cast<size_t>(t) * n_groups + b * 4 + sb];
                const float4 xf = e4m3x4_to_f4(sx_u32[static_cast<size_t>(t) * n_u32 + b * 32 + lane]);
                const float p = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, fmaf(wf.z, xf.z, wf.w * xf.w)));
                acc[t] = fmaf(p, sc, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                y_bf16[static_cast<size_t>(tok_base + t) * N + row] = __float2bfloat16(sum);
            }
        }
    }
}

// Stage 3: Vectorized dequantize block_mxfp8 [N, (K/128)*132] -> BF16 [N, K] (1 warp per 128-element block).
__device__ void mxfp8_dequant_to_bf16_stage(
    int row,
    int blk_group,
    int tid,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ w_bf16,
    int K) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = K / 128;
    const int b = blk_group * kWarpsPerBlock + warp;
    if (b >= n_blocks) return;

    const int sb = lane >> 3;
    const uint8_t* blk = w_mxfp8 + (static_cast<size_t>(row) * n_blocks + b) * kMxfp8BlockBytes;
    const uint32_t sw4 = *reinterpret_cast<const uint32_t*>(blk);
    const float sw = ue8m0_to_f32(static_cast<uint8_t>((sw4 >> (sb * 8)) & 0xFFu));
    const float4 wf = e4m3x4_to_f4(*reinterpret_cast<const uint32_t*>(blk + 4 + lane * 4));
    const __nv_bfloat162 lo = __floats2bfloat162_rn(wf.x * sw, wf.y * sw);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(wf.z * sw, wf.w * sw);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&lo);
    out.y = *reinterpret_cast<const uint32_t*>(&hi);
    *reinterpret_cast<uint2*>(w_bf16 + static_cast<size_t>(row) * K + b * 128 + lane * 4) = out;
}

// Stage 4: Pack BF16 [N, K] -> block_mxfp8 [N, (K/128)*132] (1 warp per 128-element block = 4 x 32 sub-blocks).
__device__ void bf16_to_mxfp8_pack_stage(
    int row,
    int blk_group,
    int tid,
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_mxfp8,
    int K) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = K / 128;
    const int b = blk_group * kWarpsPerBlock + warp;
    if (b >= n_blocks) return;

    const uint2 raw = *reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(row) * K + b * 128 + lane * 4);
    const float4 v = bf16x4_to_f4(raw);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = subwarp8_reduce_max(amax);

    uint8_t e8m0 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8m0, inv_s);

    const uint32_t q4 = f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
    uint8_t* dst = w_mxfp8 + (static_cast<size_t>(row) * n_blocks + b) * kMxfp8BlockBytes;
    *reinterpret_cast<uint32_t*>(dst + 4 + lane * 4) = q4;

    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(dst) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

__device__ __forceinline__ uint32_t ld_u32_stream(const void* ptr) {
    return __ldcs(static_cast<const uint32_t*>(ptr));
}

// Stage 5: Fused 1x32 dynamic MXFP8 act quant + 2-block-unrolled coalesced block_mxfp8 GEMV (+ optional clamped_relu2).
template <int TILE_T, int WARPS>
__device__ void mxfp8_linear_fused_bf16_stage(
    int tok_base,
    int row_block,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    extern __shared__ uint32_t smem_raw[];
    const int n_blocks = K / 128;
    const int n_u32 = K / 4;
    const int n_groups = K / 32;
    const int valid_t = min(TILE_T, num_tokens - tok_base);

    uint32_t* sx_u32 = smem_raw;
    float* sxs = reinterpret_cast<float*>(smem_raw + static_cast<size_t>(TILE_T) * n_u32);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sb = lane >> 3;

    // Fused 1x32 dynamic MXFP8 activation quantization directly into SMEM (zero separate kernel launch!).
    for (int t = 0; t < valid_t; ++t) {
        const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(tok_base + t) * K;
        uint32_t* dst_x = sx_u32 + static_cast<size_t>(t) * n_u32;
        float* dst_s = sxs + static_cast<size_t>(t) * n_groups;
        for (int b = warp; b < n_blocks; b += WARPS) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x_row + b * 128 + lane * 4);
            const float4 v = bf16x4_to_f4(raw);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = subwarp8_reduce_max(amax);
            uint8_t e8m0 = 0;
            float inv_s = 0.0f;
            ue8m0_from_amax(amax, e8m0, inv_s);
            dst_x[b * 32 + lane] = f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
            if ((lane & 7) == 0) {
                dst_s[b * 4 + sb] = ue8m0_to_f32(e8m0);
            }
        }
    }
    __syncthreads();

    const int row = row_block * WARPS + warp;
    if (row >= N) return;

    const uint8_t* w_row = w_mxfp8 + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * kMxfp8BlockBytes;

    float acc[TILE_T];
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    int b = 0;
    for (; b + 1 < n_blocks; b += 2) {
        const uint8_t* blk0 = w_row + static_cast<size_t>(b) * kMxfp8BlockBytes;
        const uint8_t* blk1 = blk0 + kMxfp8BlockBytes;

        // Issue two blocks of streaming weight loads back-to-back to saturate GDDR7 MLP.
        const uint32_t sw4_0 = ld_u32_stream(blk0);
        const uint32_t qw_0 = ld_u32_stream(reinterpret_cast<const uint32_t*>(blk0 + 4) + lane);
        const uint32_t sw4_1 = ld_u32_stream(blk1);
        const uint32_t qw_1 = ld_u32_stream(reinterpret_cast<const uint32_t*>(blk1 + 4) + lane);

        const float sw0 = ue8m0_to_f32(static_cast<uint8_t>((sw4_0 >> (sb * 8)) & 0xFFu));
        const float4 wf0 = e4m3x4_to_f4(qw_0);
        const float sw1 = ue8m0_to_f32(static_cast<uint8_t>((sw4_1 >> (sb * 8)) & 0xFFu));
        const float4 wf1 = e4m3x4_to_f4(qw_1);

#pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < valid_t) {
                const size_t xoff = static_cast<size_t>(t) * n_u32;
                const size_t soff = static_cast<size_t>(t) * n_groups;
                const float sc0 = sw0 * sxs[soff + b * 4 + sb];
                const float4 xf0 = e4m3x4_to_f4(sx_u32[xoff + b * 32 + lane]);
                const float p0 = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf0.z, xf0.z, wf0.w * xf0.w)));
                acc[t] = fmaf(p0, sc0, acc[t]);

                const float sc1 = sw1 * sxs[soff + (b + 1) * 4 + sb];
                const float4 xf1 = e4m3x4_to_f4(sx_u32[xoff + (b + 1) * 32 + lane]);
                const float p1 = fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, fmaf(wf1.z, xf1.z, wf1.w * xf1.w)));
                acc[t] = fmaf(p1, sc1, acc[t]);
            }
        }
    }
    if (b < n_blocks) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * kMxfp8BlockBytes;
        const uint32_t sw4 = __ldcs(reinterpret_cast<const uint32_t*>(blk));
        const float sw = ue8m0_to_f32(static_cast<uint8_t>((sw4 >> (sb * 8)) & 0xFFu));
        const float4 wf = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(blk + 4) + lane));
#pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < valid_t) {
                const float sc = sw * sxs[static_cast<size_t>(t) * n_groups + b * 4 + sb];
                const float4 xf = e4m3x4_to_f4(sx_u32[static_cast<size_t>(t) * n_u32 + b * 32 + lane]);
                const float p = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, fmaf(wf.z, xf.z, wf.w * xf.w)));
                acc[t] = fmaf(p, sc, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                if (clamp_scale > 0.0f) {
                    const float c = clamp_scale * tanhf(sum * inv_clamp);
                    const float r = fmaxf(0.0f, c);
                    sum = r * r;
                }
                y_bf16[static_cast<size_t>(tok_base + t) * N + row] = __float2bfloat16(sum);
            }
        }
    }
}

// Pack BF16 [N, K] -> planar MXFP8 (`codes[N, K]` 32B-aligned + `scales[N, K/32]`).
__device__ void bf16_to_mxfp8_planar_pack_stage(
    int row,
    int blk_group,
    int tid,
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_codes,
    uint32_t* __restrict__ w_scales_u32,
    int K) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = K / 128;
    const int b = blk_group * kWarpsPerBlock + warp;
    if (b >= n_blocks) return;

    const uint2 raw = *reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(row) * K + b * 128 + lane * 4);
    const float4 v = bf16x4_to_f4(raw);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = subwarp8_reduce_max(amax);

    uint8_t e8m0 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8m0, inv_s);

    const uint32_t q4 = f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
    *reinterpret_cast<uint32_t*>(w_codes + static_cast<size_t>(row) * K + b * 128 + lane * 4) = q4;

    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 24);
    if (lane == 0) {
        w_scales_u32[static_cast<size_t>(row) * n_blocks + b] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Repack interleaved block_mxfp8 [N, (K/128)*132] -> planar MXFP8 (`codes[N, K]` + `scales[N, K/32]`).
__device__ void mxfp8_repack_planar_stage(
    int row,
    int blk_group,
    int tid,
    const uint8_t* __restrict__ w_block,
    uint8_t* __restrict__ w_codes,
    uint32_t* __restrict__ w_scales_u32,
    int K) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = K / 128;
    const int b = blk_group * kWarpsPerBlock + warp;
    if (b >= n_blocks) return;

    const uint8_t* src = w_block + (static_cast<size_t>(row) * n_blocks + b) * kMxfp8BlockBytes;
    *reinterpret_cast<uint32_t*>(w_codes + static_cast<size_t>(row) * K + b * 128 + lane * 4) =
        *reinterpret_cast<const uint32_t*>(src + 4 + lane * 4);
    if (lane == 0) {
        w_scales_u32[static_cast<size_t>(row) * n_blocks + b] = *reinterpret_cast<const uint32_t*>(src);
    }
}

// Coalesced streaming dequantize planar MXFP8 -> BF16 (1 thread = 8 codes -> 16B coalesced uint4 store).
__device__ void mxfp8_planar_dequant_v8ef_stage(
    int64_t idx,
    int64_t total_vec8,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ w_bf16) {
    if (idx >= total_vec8) return;
    const uint2 c = __ldcs(reinterpret_cast<const uint2*>(w_codes) + idx);
    const float sc = ue8m0_to_f32(__ldg(w_scales + (idx >> 2)));
    const float4 f0 = e4m3x4_to_f4(c.x);
    const float4 f1 = e4m3x4_to_f4(c.y);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z * sc, f0.w * sc);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z * sc, f1.w * sc);
    uint4 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    out.z = *reinterpret_cast<const uint32_t*>(&b2);
    out.w = *reinterpret_cast<const uint32_t*>(&b3);
    reinterpret_cast<uint4*>(w_bf16)[idx] = out;
}

struct u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_v8_u32_ef(const void* ptr) {
    u32x8 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
          "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7])
        : "l"(ptr));
#else
    const uint4* p4 = static_cast<const uint4*>(ptr);
    const uint4 lo = __ldcs(p4);
    const uint4 hi = __ldcs(p4 + 1);
    out.v[0] = lo.x; out.v[1] = lo.y; out.v[2] = lo.z; out.v[3] = lo.w;
    out.v[4] = hi.x; out.v[5] = hi.y; out.v[6] = hi.z; out.v[7] = hi.w;
#endif
    return out;
}

// Single-launch fused 1x32 dynamic MXFP8 act quant + 256-bit planar MXFP8 GEMV for T = 1.
// Issues initial streaming weight loads before activation quantization and __syncthreads() to hide DRAM latency.
template <int WARPS>
__device__ void mxfp8_planar_fused_t1_stage(
    int row_block,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    extern __shared__ uint32_t smem_raw[];
    const int n_blocks = K / 128;
    const int n_u32 = K / 4;
    const int n_groups = K / 32;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sb = lane >> 3;
    const int row = row_block * WARPS + warp;

    const u32x8* w_row_v8 = (row < N) ? reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(row) * K) : nullptr;
    const uint8_t* ws_row = (row < N) ? (w_scales + static_cast<size_t>(row) * n_groups) : nullptr;

    // Fast path for K == 3072 (n_groups == 96 = 3 warp-wide streaming loads): preload all 3 chunks before x quant.
    if constexpr (WARPS == 8) {
        if (K == 3072) {
            u32x8 w0{}, w1{}, w2{};
            uint8_t s0 = 0, s1 = 0, s2 = 0;
            if (row < N) {
                w0 = ld_v8_u32_ef(w_row_v8 + lane);
                s0 = __ldcs(ws_row + lane);
                w1 = ld_v8_u32_ef(w_row_v8 + lane + 32);
                s1 = __ldcs(ws_row + lane + 32);
                w2 = ld_v8_u32_ef(w_row_v8 + lane + 64);
                s2 = __ldcs(ws_row + lane + 64);
            }
            uint32_t* sx_u32 = smem_raw;
            float* sxs = reinterpret_cast<float*>(smem_raw + 768);
            for (int b = warp; b < 24; b += 8) {
                const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + b * 128 + lane * 4);
                const float4 v = bf16x4_to_f4(raw);
                const float amax = subwarp8_reduce_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                uint8_t e8m0 = 0;
                float inv_s = 0.0f;
                ue8m0_from_amax(amax, e8m0, inv_s);
                sx_u32[b * 32 + lane] = f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
                if ((lane & 7) == 0) sxs[b * 4 + sb] = ue8m0_to_f32(e8m0);
            }
            __syncthreads();
            if (row >= N) return;

            const u32x8* sx_v8 = reinterpret_cast<const u32x8*>(sx_u32);
            float acc = 0.0f;
            auto mac_chunk = [&](const u32x8& wv, uint8_t ws, int g) {
                const float sc = ue8m0_to_f32(ws) * sxs[g];
                const u32x8 xv = sx_v8[g];
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 wf = e4m3x4_to_f4(wv.v[j]);
                    const float4 xf = e4m3x4_to_f4(xv.v[j]);
                    p = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, fmaf(wf.z, xf.z, fmaf(wf.w, xf.w, p))));
                }
                acc = fmaf(p, sc, acc);
            };
            mac_chunk(w0, s0, lane);
            mac_chunk(w1, s1, lane + 32);
            mac_chunk(w2, s2, lane + 64);

            float sum = warp_reduce_sum(acc);
            if (lane == 0) {
                if (clamp_scale > 0.0f) {
                    const float c = clamp_scale * tanhf(sum * inv_clamp);
                    const float r = fmaxf(0.0f, c);
                    sum = r * r;
                }
                y_bf16[row] = __float2bfloat16(sum);
            }
            return;
        }
    }

    u32x8 wv_next{};
    uint8_t ws_next = 0;
    if (row < N && lane < n_groups) {
        wv_next = ld_v8_u32_ef(w_row_v8 + lane);
        ws_next = __ldcs(ws_row + lane);
    }

    uint32_t* sx_u32 = smem_raw;
    float* sxs = reinterpret_cast<float*>(smem_raw + n_u32);

    for (int b = warp; b < n_blocks; b += WARPS) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + b * 128 + lane * 4);
        const float4 v = bf16x4_to_f4(raw);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = subwarp8_reduce_max(amax);
        uint8_t e8m0 = 0;
        float inv_s = 0.0f;
        ue8m0_from_amax(amax, e8m0, inv_s);
        sx_u32[b * 32 + lane] = f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
        if ((lane & 7) == 0) {
            sxs[b * 4 + sb] = ue8m0_to_f32(e8m0);
        }
    }
    __syncthreads();
    if (row >= N) return;

    const u32x8* sx_v8 = reinterpret_cast<const u32x8*>(sx_u32);
    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const u32x8 wv = wv_next;
        const float sw = ue8m0_to_f32(ws_next);
        if (g + 32 < n_groups) {
            wv_next = ld_v8_u32_ef(w_row_v8 + g + 32);
            ws_next = __ldcs(ws_row + g + 32);
        }
        const float sc = sw * sxs[g];
        const u32x8 xv = sx_v8[g];
        float p = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float4 wf = e4m3x4_to_f4(wv.v[j]);
            const float4 xf = e4m3x4_to_f4(xv.v[j]);
            p = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, fmaf(wf.z, xf.z, fmaf(wf.w, xf.w, p))));
        }
        acc = fmaf(p, sc, acc);
    }

    float sum = warp_reduce_sum(acc);
    if (lane == 0) {
        if (clamp_scale > 0.0f) {
            const float c = clamp_scale * tanhf(sum * inv_clamp);
            const float r = fmaxf(0.0f, c);
            sum = r * r;
        }
        y_bf16[row] = __float2bfloat16(sum);
    }
}

// Single-launch fused 1x32 dynamic MXFP8 act quant + 256-bit planar MXFP8 GEMV for T = 2..4 projections.
// Overlaps the first streaming weight fetch with activation quantization and software-pipelines subsequent chunks.
template <int TILE_T, int WARPS>
__device__ void mxfp8_planar_fused_t4_stage(
    int row_block,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    extern __shared__ uint32_t smem_raw[];
    const int n_blocks = K / 128;
    const int n_u32 = K / 4;
    const int n_groups = K / 32;
    const int valid_t = min(TILE_T, num_tokens);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sb = lane >> 3;
    const int row = row_block * WARPS + warp;

    const u32x8* w_row_v8 = (row < N) ? reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(row) * K) : nullptr;
    const uint8_t* ws_row = (row < N) ? (w_scales + static_cast<size_t>(row) * n_groups) : nullptr;
    u32x8 wv_next{};
    uint8_t ws_next = 0;
    if (row < N && lane < n_groups) {
        wv_next = ld_v8_u32_ef(w_row_v8 + lane);
        ws_next = __ldcs(ws_row + lane);
    }

    uint32_t* sx_u32 = smem_raw;
    float* sxs = reinterpret_cast<float*>(smem_raw + static_cast<size_t>(TILE_T) * n_u32);

    for (int t = 0; t < valid_t; ++t) {
        const __nv_bfloat16* x_row = x_bf16 + static_cast<size_t>(t) * K;
        for (int b = warp; b < n_blocks; b += WARPS) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x_row + b * 128 + lane * 4);
            const float4 v = bf16x4_to_f4(raw);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = subwarp8_reduce_max(amax);
            uint8_t e8m0 = 0;
            float inv_s = 0.0f;
            ue8m0_from_amax(amax, e8m0, inv_s);
            sx_u32[static_cast<size_t>(t) * n_u32 + b * 32 + lane] =
                f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
            if ((lane & 7) == 0) {
                sxs[static_cast<size_t>(t) * n_groups + b * 4 + sb] = ue8m0_to_f32(e8m0);
            }
        }
    }
    __syncthreads();
    if (row >= N) return;

    const u32x8* sx_v8 = reinterpret_cast<const u32x8*>(sx_u32);

    float acc[TILE_T];
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const u32x8 wv = wv_next;
        const float sw = ue8m0_to_f32(ws_next);
        if (g + 32 < n_groups) {
            wv_next = ld_v8_u32_ef(w_row_v8 + g + 32);
            ws_next = __ldcs(ws_row + g + 32);
        }
        float4 wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = e4m3x4_to_f4(wv.v[j]);
#pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < valid_t) {
                const float sc = sw * sxs[static_cast<size_t>(t) * n_groups + g];
                const u32x8 xv = sx_v8[static_cast<size_t>(t) * n_groups + g];
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float4 xf = e4m3x4_to_f4(xv.v[j]);
                    p = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, fmaf(wf[j].z, xf.z, fmaf(wf[j].w, xf.w, p))));
                }
                acc[t] = fmaf(p, sc, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                if (clamp_scale > 0.0f) {
                    const float c = clamp_scale * tanhf(sum * inv_clamp);
                    const float r = fmaxf(0.0f, c);
                    sum = r * r;
                }
                y_bf16[static_cast<size_t>(t) * N + row] = __float2bfloat16(sum);
            }
        }
    }
}

// Exact-activation (W8A16) 256-bit planar MXFP8 GEMV (zero activation quantization error).
// Issues initial streaming weight loads before SMEM activation load and software-pipelines across K.
template <int TILE_T, int WARPS, bool OUT_F32>
__device__ void mxfp8_planar_w8a16_stage(
    int tok_base,
    int row_block,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    void* __restrict__ y_out,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    extern __shared__ uint4 sx_u4[];
    const int n_u4 = K / 8;
    const int n_groups = K / 32;
    const int valid_t = min(TILE_T, num_tokens - tok_base);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * WARPS + warp;
    const u32x8* w_row_v8 = (row < N) ? reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(row) * K) : nullptr;
    const uint8_t* ws_row = (row < N) ? (w_scales + static_cast<size_t>(row) * n_groups) : nullptr;

    // Fast path for T == 1 and K == 3072: preload all 3 streaming chunks into registers before SMEM fill.
    if constexpr (TILE_T == 1) {
        if (K == 3072) {
            u32x8 w0{}, w1{}, w2{};
            uint8_t s0 = 0, s1 = 0, s2 = 0;
            if (row < N) {
                w0 = ld_v8_u32_ef(w_row_v8 + lane);
                s0 = __ldcs(ws_row + lane);
                w1 = ld_v8_u32_ef(w_row_v8 + lane + 32);
                s1 = __ldcs(ws_row + lane + 32);
                w2 = ld_v8_u32_ef(w_row_v8 + lane + 64);
                s2 = __ldcs(ws_row + lane + 64);
            }
            const uint4* x_row = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok_base) * K);
            for (int i = tid; i < 384; i += WARPS * 32) {
                sx_u4[i] = x_row[i];
            }
            __syncthreads();
            if (row >= N) return;

            float acc = 0.0f;
            auto mac_chunk = [&](const u32x8& wv, uint8_t ws, int g) {
                const float sw = ue8m0_to_f32(ws);
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 wf0 = e4m3x4_to_f4(wv.v[2 * j]);
                    const float4 wf1 = e4m3x4_to_f4(wv.v[2 * j + 1]);
                    const uint4 xq = sx_u4[g * 4 + j];
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.w));
                    p = fmaf(wf0.x, x0.x, fmaf(wf0.y, x0.y, fmaf(wf0.z, x1.x, fmaf(wf0.w, x1.y, p))));
                    p = fmaf(wf1.x, x2.x, fmaf(wf1.y, x2.y, fmaf(wf1.z, x3.x, fmaf(wf1.w, x3.y, p))));
                }
                acc = fmaf(p, sw, acc);
            };
            mac_chunk(w0, s0, lane);
            mac_chunk(w1, s1, lane + 32);
            mac_chunk(w2, s2, lane + 64);

            float sum = warp_reduce_sum(acc);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    static_cast<float*>(y_out)[static_cast<size_t>(tok_base) * N + row] = sum;
                } else {
                    if (clamp_scale > 0.0f) {
                        const float c = clamp_scale * tanhf(sum * inv_clamp);
                        const float r = fmaxf(0.0f, c);
                        sum = r * r;
                    }
                    static_cast<__nv_bfloat16*>(y_out)[static_cast<size_t>(tok_base) * N + row] = __float2bfloat16(sum);
                }
            }
            return;
        }
    }

    u32x8 wv_next{};
    uint8_t ws_next = 0;
    if (row < N && lane < n_groups) {
        wv_next = ld_v8_u32_ef(w_row_v8 + lane);
        ws_next = __ldcs(ws_row + lane);
    }

    for (int t = 0; t < valid_t; ++t) {
        const uint4* x_row = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok_base + t) * K);
        uint4* dst = sx_u4 + static_cast<size_t>(t) * n_u4;
        for (int i = tid; i < n_u4; i += WARPS * 32) {
            dst[i] = x_row[i];
        }
    }
    __syncthreads();
    if (row >= N) return;

    float acc[TILE_T];
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        const u32x8 wv = wv_next;
        const float sw = ue8m0_to_f32(ws_next);
        if (g + 32 < n_groups) {
            wv_next = ld_v8_u32_ef(w_row_v8 + g + 32);
            ws_next = __ldcs(ws_row + g + 32);
        }
        float4 wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = e4m3x4_to_f4(wv.v[j]);

#pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < valid_t) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 xq = sx_u4[static_cast<size_t>(t) * n_u4 + g * 4 + j];
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.w));
                    p = fmaf(wf[2 * j].x, x0.x, fmaf(wf[2 * j].y, x0.y, fmaf(wf[2 * j].z, x1.x, fmaf(wf[2 * j].w, x1.y, p))));
                    p = fmaf(wf[2 * j + 1].x, x2.x, fmaf(wf[2 * j + 1].y, x2.y, fmaf(wf[2 * j + 1].z, x3.x, fmaf(wf[2 * j + 1].w, x3.y, p))));
                }
                acc[t] = fmaf(p, sw, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    static_cast<float*>(y_out)[static_cast<size_t>(tok_base + t) * N + row] = sum;
                } else {
                    if (clamp_scale > 0.0f) {
                        const float c = clamp_scale * tanhf(sum * inv_clamp);
                        const float r = fmaxf(0.0f, c);
                        sum = r * r;
                    }
                    static_cast<__nv_bfloat16*>(y_out)[static_cast<size_t>(tok_base + t) * N + row] = __float2bfloat16(sum);
                }
            }
        }
    }
}

// Single-pass 4-warp exact-activation (W8A16) planar MXFP8 -> FP32 Tensor Core MMA for T = 5..64 tokens.
// Each warp independently processes 16 output rows (64 rows/CTA) using per-warp SMEM and warp-only sync.
template <int NTILES>
__device__ void mxfp8_planar_w8a16_mma_f32_stage(
    int block_row4,
    int tok_block,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    float* __restrict__ y_f32,
    int num_tokens,
    int N,
    int K) {
    constexpr int kTileT = NTILES * 8;
    __shared__ __align__(32) uint32_t sw[4][16][36];
    __shared__ uint32_t s_ws[4][16];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = (block_row4 * 4 + warp) * 16;
    const int tok_base = tok_block * kTileT;
    if (r0 >= N) return;
    const int valid_t = min(kTileT, num_tokens - tok_base);
    const int valid_rows = min(16, N - r0);
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int rsub = lane >> 2;
    const int lsub = lane & 3;
    const int k_u32 = K / 2;
    const int n_chunks = K / 128;
    const uint32_t* x_base = reinterpret_cast<const uint32_t*>(x_bf16);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    u32x8 pf0{}, pf1{};
    uint32_t pfs = 0u;
    auto prefetch_chunk = [&](int c) {
        const size_t col_b = static_cast<size_t>(c) * 128u;
        if (valid_rows == 16) {
            pf0 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(r0 + rsub) * K + col_b) + lsub);
            pf1 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(r0 + 8 + rsub) * K + col_b) + lsub);
            if (lane < 16) pfs = __ldcs(w_scales_u32 + static_cast<size_t>(r0 + lane) * n_chunks + c);
        } else {
            if (rsub < valid_rows) {
                pf0 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(r0 + rsub) * K + col_b) + lsub);
            }
            if (8 + rsub < valid_rows) {
                pf1 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(r0 + 8 + rsub) * K + col_b) + lsub);
            }
            if (lane < valid_rows) pfs = __ldcs(w_scales_u32 + static_cast<size_t>(r0 + lane) * n_chunks + c);
        }
    };
    auto commit_chunk = [&]() {
        if (valid_rows == 16) {
            reinterpret_cast<u32x8*>(sw[warp][rsub])[lsub] = pf0;
            reinterpret_cast<u32x8*>(sw[warp][8 + rsub])[lsub] = pf1;
            if (lane < 16) s_ws[warp][lane] = pfs;
        } else {
            if (rsub < valid_rows) reinterpret_cast<u32x8*>(sw[warp][rsub])[lsub] = pf0;
            if (8 + rsub < valid_rows) reinterpret_cast<u32x8*>(sw[warp][8 + rsub])[lsub] = pf1;
            if (lane < valid_rows) s_ws[warp][lane] = pfs;
        }
    };

    prefetch_chunk(0);
    commit_chunk();
    __syncwarp();

    for (int c = 0; c < n_chunks; ++c) {
        if (c + 1 < n_chunks) prefetch_chunk(c + 1);
        const size_t col_u32 = static_cast<size_t>(c) * 64u;
        const uint16_t* rl16 = reinterpret_cast<const uint16_t*>(sw[warp][group]);
        const uint16_t* rh16 = reinterpret_cast<const uint16_t*>(sw[warp][group + 8]);
        const uint32_t ws_lo = s_ws[warp][group];
        const uint32_t ws_hi = s_ws[warp][group + 8];

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float sc_lo = ue8m0_to_f32(static_cast<uint8_t>((ws_lo >> (g * 8)) & 0xFFu));
            const float sc_hi = ue8m0_to_f32(static_cast<uint8_t>((ws_hi >> (g * 8)) & 0xFFu));
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ks = g * 2 + sub;
                const uint32_t af[4] = {
                    e4m3x2_scaled_to_bf16x2_u32(rl16[ks * 8 + tig], sc_lo),
                    e4m3x2_scaled_to_bf16x2_u32(rh16[ks * 8 + tig], sc_hi),
                    e4m3x2_scaled_to_bf16x2_u32(rl16[ks * 8 + 4 + tig], sc_lo),
                    e4m3x2_scaled_to_bf16x2_u32(rh16[ks * 8 + 4 + tig], sc_hi)
                };
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + group;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tk < valid_t) {
                        const uint32_t* xp = x_base + static_cast<size_t>(tok_base + tk) * k_u32 + col_u32 + ks * 8;
                        b0 = __ldg(xp + tig);
                        b1 = __ldg(xp + 4 + tig);
                    }
                    mma_bf16_m16n8k16_f32(acc[nt], af, b0, b1);
                }
            }
        }
        __syncwarp();
        if (c + 1 < n_chunks) {
            commit_chunk();
            __syncwarp();
        }
    }

    auto st = [&](int row, int tl, float v) {
        if (row < N && tl < valid_t) {
            y_f32[static_cast<size_t>(tok_base + tl) * N + row] = v;
        }
    };
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        st(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
        st(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
        st(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
        st(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
    }
}

// Wide-burst multi-warp exact-activation (W8A16) planar MXFP8 -> FP32 Tensor Core MMA for T = 5..8.
// Each warp owns 16 output rows independently (zero CTA barriers) and streams 1024B contiguous row bursts
// via 256-bit v8.u32 L1::no_allocate.L2::evict_first loads before BF16 m16n8k16 accumulation.
template <int WARPS, int CHUNK_B>
__device__ void mxfp8_planar_w8a16_mma_f32_wideburst_stage(
    int block_x,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    float* __restrict__ y_f32,
    int num_tokens,
    int N,
    int K) {
    constexpr int kChunkU32 = CHUNK_B * 32;
    constexpr int kStride = kChunkU32 + 8;
    __shared__ __align__(32) uint32_t sw[WARPS][16][kStride];
    __shared__ uint32_t s_ws[WARPS][16][CHUNK_B];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = (block_x * WARPS + warp) * 16;
    if (r0 >= N) return;
    const int valid_rows = min(16, N - r0);
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int k_u32 = K / 2;
    const int n_blocks = K / 128;
    const int n_chunks = n_blocks / CHUNK_B;
    const uint32_t* x_base = reinterpret_cast<const uint32_t*>(x_bf16);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int c = 0; c < n_chunks; ++c) {
        const size_t col_b = static_cast<size_t>(c) * static_cast<size_t>(CHUNK_B) * 128u;
        for (int rr = 0; rr < valid_rows; ++rr) {
            reinterpret_cast<u32x8*>(sw[warp][rr])[lane] =
                ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(r0 + rr) * K + col_b) + lane);
        }
        if (lane < 16) {
            if (lane < valid_rows) {
                const uint32_t* sp = w_scales_u32 + static_cast<size_t>(r0 + lane) * n_blocks + c * CHUNK_B;
                const u32x8 sv = ld_v8_u32_ef(sp);
#pragma unroll
                for (int b = 0; b < CHUNK_B; ++b) s_ws[warp][lane][b] = sv.v[b];
            } else {
#pragma unroll
                for (int b = 0; b < CHUNK_B; ++b) s_ws[warp][lane][b] = 0u;
            }
        }
        __syncwarp();

        for (int bc = 0; bc < CHUNK_B; ++bc) {
            const size_t col_u32 = static_cast<size_t>(c * CHUNK_B + bc) * 64u;
            const uint16_t* rl16 = reinterpret_cast<const uint16_t*>(sw[warp][group] + bc * 32);
            const uint16_t* rh16 = reinterpret_cast<const uint16_t*>(sw[warp][group + 8] + bc * 32);
            const uint32_t ws_lo = s_ws[warp][group][bc];
            const uint32_t ws_hi = s_ws[warp][group + 8][bc];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float sc_lo = ue8m0_to_f32(static_cast<uint8_t>((ws_lo >> (g * 8)) & 0xFFu));
                const float sc_hi = ue8m0_to_f32(static_cast<uint8_t>((ws_hi >> (g * 8)) & 0xFFu));
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ks = g * 2 + sub;
                    const uint32_t af[4] = {
                        e4m3x2_scaled_to_bf16x2_u32(rl16[ks * 8 + tig], sc_lo),
                        e4m3x2_scaled_to_bf16x2_u32(rh16[ks * 8 + tig], sc_hi),
                        e4m3x2_scaled_to_bf16x2_u32(rl16[ks * 8 + 4 + tig], sc_lo),
                        e4m3x2_scaled_to_bf16x2_u32(rh16[ks * 8 + 4 + tig], sc_hi)
                    };
                    uint32_t b0 = 0u, b1 = 0u;
                    if (group < num_tokens) {
                        const uint32_t* xp = x_base + static_cast<size_t>(group) * k_u32 + col_u32 + ks * 8;
                        b0 = __ldg(xp + tig);
                        b1 = __ldg(xp + 4 + tig);
                    }
                    mma_bf16_m16n8k16_f32(acc, af, b0, b1);
                }
            }
        }
        __syncwarp();
    }

    auto st = [&](int row, int tl, float v) {
        if (row < N && tl < num_tokens) {
            y_f32[static_cast<size_t>(tl) * N + row] = v;
        }
    };
    st(r0 + group,     tig * 2,     acc[0]);
    st(r0 + group,     tig * 2 + 1, acc[1]);
    st(r0 + group + 8, tig * 2,     acc[2]);
    st(r0 + group + 8, tig * 2 + 1, acc[3]);
}

// Dynamic 1x32 MXFP8 activation quantization directly into E4M3 codes + 128x4 swizzled UE8M0 scales.
__device__ void mxfp8_quant_act_swizzled_stage(
    int blk_idx,
    int lane,
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t* __restrict__ x_u32,
    uint8_t* __restrict__ xs_swz,
    int M,
    int M_pad,
    int K) {
    const int n_blocks = K / 128;
    const int t = blk_idx / n_blocks;
    if (t >= M_pad) return;
    const int b = blk_idx - t * n_blocks;
    const size_t idx =
        (static_cast<size_t>(t / 128) * n_blocks + b) * 512u +
        static_cast<size_t>(t % 32) * 16u +
        static_cast<size_t>((t % 128) / 32) * 4u;
    if (t >= M) {
        if (lane == 0) *reinterpret_cast<uint32_t*>(xs_swz + idx) = 0u;
        return;
    }

    const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(t) * K + b * 128 + lane * 4);
    const float4 v = bf16x4_to_f4(raw);
    const float amax = subwarp8_reduce_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    uint8_t e8 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8, inv_s);
    x_u32[static_cast<size_t>(t) * (K / 4) + b * 32 + lane] =
        f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);

    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(xs_swz + idx) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Fused clamped-ReLU^2 + dynamic 1x32 MXFP8 quantization into E4M3 codes + 128x4 swizzled UE8M0 scales.
__device__ void mxfp8_clamped_relu2_quant_swizzled_stage(
    int blk_idx,
    int lane,
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t* __restrict__ x_u32,
    uint8_t* __restrict__ xs_swz,
    int M,
    int M_pad,
    int K,
    float clamp_scale,
    float inv_clamp) {
    const int n_blocks = K / 128;
    const int t = blk_idx / n_blocks;
    if (t >= M_pad) return;
    const int b = blk_idx - t * n_blocks;
    const size_t idx =
        (static_cast<size_t>(t / 128) * n_blocks + b) * 512u +
        static_cast<size_t>(t % 32) * 16u +
        static_cast<size_t>((t % 128) / 32) * 4u;
    if (t >= M) {
        if (lane == 0) *reinterpret_cast<uint32_t*>(xs_swz + idx) = 0u;
        return;
    }

    auto act = [&](float x) -> float {
        if (x <= 0.0f) return 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        float t;
        asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp));
        const float c = clamp_scale * t;
#else
        const float c = clamp_scale * tanhf(x * inv_clamp);
#endif
        return __bfloat162float(__float2bfloat16(c * c));
    };

    const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(t) * K + b * 128 + lane * 4);
    float4 v = bf16x4_to_f4(raw);
    v.x = act(v.x);
    v.y = act(v.y);
    v.z = act(v.z);
    v.w = act(v.w);
    const float amax = subwarp8_reduce_max(fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    uint8_t e8 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8, inv_s);
    x_u32[static_cast<size_t>(t) * (K / 4) + b * 32 + lane] =
        f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);

    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(xs_swz + idx) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Swizzle planar UE8M0 scales [rows, K/32] into 128x4 block-scaled layout (1 thread = 4 scale bytes = 1 u32).
__device__ void mxfp8_swizzle_scales_stage(
    int r,
    int b,
    const uint32_t* __restrict__ src_u32,
    uint8_t* __restrict__ dst_swz,
    int rows,
    int rows_pad,
    int n_blocks) {
    if (r >= rows_pad || b >= n_blocks) return;
    const uint32_t val = (r < rows) ? __ldg(src_u32 + static_cast<size_t>(r) * n_blocks + b) : 0u;
    const size_t idx =
        (static_cast<size_t>(r / 128) * n_blocks + b) * 512u +
        static_cast<size_t>(r % 32) * 16u +
        static_cast<size_t>((r % 128) / 32) * 4u;
    *reinterpret_cast<uint32_t*>(dst_swz + idx) = val;
}

}  // namespace

extern "C" __global__ __launch_bounds__(kBlockThreads) void quant_act_mxfp8_1x32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint8_t* __restrict__ x_fp8,
    uint8_t* __restrict__ x_scale,
    int K) {
    quant_act_mxfp8_1x32_stage(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, x_fp8, x_scale, K);
}

extern "C" __global__ __launch_bounds__(kGemvThreads) void mxfp8_linear_gemv_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K) {
    mxfp8_linear_gemv_tiled_stage<1>(blockIdx.y, blockIdx.x, threadIdx.x, x_fp8, x_scale, w_mxfp8, y_bf16, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(kGemvThreads) void mxfp8_linear_gemv_t4_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K) {
    mxfp8_linear_gemv_tiled_stage<kMaxTileT>(
        blockIdx.y * kMaxTileT, blockIdx.x, threadIdx.x, x_fp8, x_scale, w_mxfp8, y_bf16, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(kBlockThreads) void mxfp8_dequant_to_bf16_kernel(
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ w_bf16,
    int K) {
    mxfp8_dequant_to_bf16_stage(blockIdx.y, blockIdx.x, threadIdx.x, w_mxfp8, w_bf16, K);
}

extern "C" __global__ __launch_bounds__(kBlockThreads) void bf16_to_mxfp8_pack_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_mxfp8,
    int K) {
    bf16_to_mxfp8_pack_stage(blockIdx.y, blockIdx.x, threadIdx.x, w_bf16, w_mxfp8, K);
}

extern "C" __global__ __launch_bounds__(64) void mxfp8_linear_fused_t1_w2_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    mxfp8_linear_fused_bf16_stage<1, 2>(
        blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_mxfp8, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128) void mxfp8_linear_fused_t1_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    mxfp8_linear_fused_bf16_stage<1, 4>(
        blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_mxfp8, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128) void mxfp8_linear_fused_t4_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    mxfp8_linear_fused_bf16_stage<kMaxTileT, 4>(
        blockIdx.y * kMaxTileT, blockIdx.x, threadIdx.x, x_bf16, w_mxfp8, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

void launch_quant_act_mxfp8_1x32(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_fp8,
    uint8_t* x_scale,
    int num_tokens,
    int K,
    cudaStream_t stream) {
    if (num_tokens <= 0 || K <= 0) return;
    const int n_groups = K / 32;
    const dim3 grid((n_groups + kWarpsPerBlock - 1) / kWarpsPerBlock, num_tokens);
    quant_act_mxfp8_1x32_kernel<<<grid, kBlockThreads, 0, stream>>>(x_bf16, x_fp8, x_scale, K);
}

void launch_mxfp8_linear_gemv(
    const uint8_t* x_fp8,
    const uint8_t* x_scale,
    const uint8_t* w_mxfp8,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0) return;
    const size_t per_tok_smem = static_cast<size_t>(K) + static_cast<size_t>(K / 32) * sizeof(float);
    if (num_tokens >= 2 && per_tok_smem * kMaxTileT <= 40960u) {
        const dim3 grid((N + kGemvWarps - 1) / kGemvWarps, (num_tokens + kMaxTileT - 1) / kMaxTileT);
        mxfp8_linear_gemv_t4_kernel<<<grid, kGemvThreads, per_tok_smem * kMaxTileT, stream>>>(
            x_fp8, x_scale, w_mxfp8, y_bf16, num_tokens, N, K);
    } else {
        const dim3 grid((N + kGemvWarps - 1) / kGemvWarps, num_tokens);
        mxfp8_linear_gemv_kernel<<<grid, kGemvThreads, per_tok_smem, stream>>>(
            x_fp8, x_scale, w_mxfp8, y_bf16, num_tokens, N, K);
    }
}

void launch_mxfp8_dequant_to_bf16(
    const uint8_t* w_mxfp8,
    __nv_bfloat16* w_bf16,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_blocks = K / 128;
    const dim3 grid((n_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock, N);
    mxfp8_dequant_to_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(w_mxfp8, w_bf16, K);
}

extern "C" __global__ __launch_bounds__(kBlockThreads) void bf16_to_mxfp8_planar_pack_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_codes,
    uint32_t* __restrict__ w_scales_u32,
    int K) {
    bf16_to_mxfp8_planar_pack_stage(blockIdx.x, blockIdx.y, threadIdx.x, w_bf16, w_codes, w_scales_u32, K);
}

extern "C" __global__ __launch_bounds__(kBlockThreads) void mxfp8_repack_planar_kernel(
    const uint8_t* __restrict__ w_block,
    uint8_t* __restrict__ w_codes,
    uint32_t* __restrict__ w_scales_u32,
    int K) {
    mxfp8_repack_planar_stage(blockIdx.y, blockIdx.x, threadIdx.x, w_block, w_codes, w_scales_u32, K);
}

extern "C" __global__ __launch_bounds__(kBlockThreads) void mxfp8_planar_dequant_v8ef_kernel(
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ w_bf16,
    int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    mxfp8_planar_dequant_v8ef_stage(idx, total, w_codes, w_scales, w_bf16);
}

extern "C" __global__ __launch_bounds__(128) void mxfp8_planar_fused_t1_v8_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    mxfp8_planar_fused_t1_stage<4>(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales, y_bf16, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_planar_fused_t1_v8_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    mxfp8_planar_fused_t1_stage<8>(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales, y_bf16, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_planar_fused_t4_v8_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    mxfp8_planar_fused_t4_stage<4, 8>(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128) void mxfp8_planar_w8a16_f32_t1_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    mxfp8_planar_w8a16_stage<1, 4, true>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales, y_f32, num_tokens, N, K, 0.0f, 0.0f);
}

extern "C" __global__ __launch_bounds__(128) void mxfp8_planar_w8a16_f32_t4_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    mxfp8_planar_w8a16_stage<4, 4, true>(
        static_cast<int>(blockIdx.y) * 4, static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales, y_f32, num_tokens, N, K, 0.0f, 0.0f);
}

extern "C" __global__ __launch_bounds__(64, 2) void mxfp8_planar_w8a16_mma_f32_n8_2w_c8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    mxfp8_planar_w8a16_mma_f32_wideburst_stage<2, 8>(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales_u32, y_f32, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void mxfp8_planar_w8a16_mma_f32_n8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    mxfp8_planar_w8a16_mma_f32_stage<1>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales_u32, y_f32, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void mxfp8_planar_w8a16_mma_f32_n16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    mxfp8_planar_w8a16_mma_f32_stage<2>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales_u32, y_f32, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(128, 4) void mxfp8_planar_w8a16_mma_f32_n32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    mxfp8_planar_w8a16_mma_f32_stage<4>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales_u32, y_f32, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void mxfp8_planar_w8a16_mma_f32_n64_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint32_t* __restrict__ w_scales_u32,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    mxfp8_planar_w8a16_mma_f32_stage<8>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales_u32, y_f32, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_planar_w8a16_bf16_t1_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    mxfp8_planar_w8a16_stage<1, 8, false>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_planar_w8a16_bf16_t4_w8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    mxfp8_planar_w8a16_stage<4, 8, false>(
        static_cast<int>(blockIdx.y) * 4, static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_bf16, w_codes, w_scales, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

void launch_bf16_to_mxfp8_planar_pack(
    const __nv_bfloat16* w_bf16,
    uint8_t* w_planar,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_blocks = K / 128;
    const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>((n_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock));
    uint32_t* w_scales_u32 = reinterpret_cast<uint32_t*>(w_planar + static_cast<size_t>(N) * K);
    bf16_to_mxfp8_planar_pack_kernel<<<grid, kBlockThreads, 0, stream>>>(w_bf16, w_planar, w_scales_u32, K);
}

void launch_mxfp8_repack_planar(
    const uint8_t* w_block,
    uint8_t* w_planar,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_blocks = K / 128;
    const dim3 grid((n_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock, N);
    uint32_t* w_scales_u32 = reinterpret_cast<uint32_t*>(w_planar + static_cast<size_t>(N) * K);
    mxfp8_repack_planar_kernel<<<grid, kBlockThreads, 0, stream>>>(w_block, w_planar, w_scales_u32, K);
}

extern "C" __global__ __launch_bounds__(128) void mxfp8_quant_act_swizzled_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t* __restrict__ x_u32,
    uint8_t* __restrict__ xs_swz,
    int M,
    int M_pad,
    int K) {
    const int blk_idx = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    mxfp8_quant_act_swizzled_stage(blk_idx, static_cast<int>(threadIdx.x) & 31, x_bf16, x_u32, xs_swz, M, M_pad, K);
}

extern "C" __global__ __launch_bounds__(128) void mxfp8_clamped_relu2_quant_swizzled_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t* __restrict__ x_u32,
    uint8_t* __restrict__ xs_swz,
    int M,
    int M_pad,
    int K,
    float clamp_scale,
    float inv_clamp) {
    const int blk_idx = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    mxfp8_clamped_relu2_quant_swizzled_stage(
        blk_idx, static_cast<int>(threadIdx.x) & 31, x_bf16, x_u32, xs_swz, M, M_pad, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_swizzle_scales_kernel(
    const uint32_t* __restrict__ src_u32,
    uint8_t* __restrict__ dst_swz,
    int rows,
    int rows_pad,
    int n_blocks) {
    const int b = static_cast<int>(blockIdx.x) * 16 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y) * 16 + static_cast<int>(threadIdx.y);
    mxfp8_swizzle_scales_stage(r, b, src_u32, dst_swz, rows, rows_pad, n_blocks);
}

void launch_mxfp8_planar_dequant_to_bf16(
    const uint8_t* w_planar,
    __nv_bfloat16* w_bf16,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int64_t total_vec8 = static_cast<int64_t>(N) * static_cast<int64_t>(K / 8);
    const int grid = static_cast<int>((total_vec8 + kBlockThreads - 1) / kBlockThreads);
    const uint8_t* w_scales = w_planar + static_cast<size_t>(N) * K;
    mxfp8_planar_dequant_v8ef_kernel<<<grid, kBlockThreads, 0, stream>>>(w_planar, w_scales, w_bf16, total_vec8);
}

void launch_mxfp8_quant_act_swizzled(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_fp8,
    uint8_t* x_scales_swizzled,
    int M,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0 || (K % 128) != 0) return;
    const int m_pad = ((M + 127) / 128) * 128;
    const int n_blocks = K / 128;
    const int total_warps = m_pad * n_blocks;
    const int grid = (total_warps + 3) / 4;
    mxfp8_quant_act_swizzled_kernel<<<grid, 128, 0, stream>>>(
        x_bf16, reinterpret_cast<uint32_t*>(x_fp8), x_scales_swizzled, M, m_pad, K);
}

void launch_mxfp8_clamped_relu2_quant_swizzled(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_fp8,
    uint8_t* x_scales_swizzled,
    int M,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0 || (K % 128) != 0) return;
    const int m_pad = ((M + 127) / 128) * 128;
    const int n_blocks = K / 128;
    const int total_warps = m_pad * n_blocks;
    const int grid = (total_warps + 3) / 4;
    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;
    mxfp8_clamped_relu2_quant_swizzled_kernel<<<grid, 128, 0, stream>>>(
        x_bf16, reinterpret_cast<uint32_t*>(x_fp8), x_scales_swizzled, M, m_pad, K, clamp_relu2_scale, inv_clamp);
}

void launch_mxfp8_swizzle_scales(
    const uint8_t* scales_planar,
    uint8_t* scales_swizzled,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 128) != 0) return;
    const int n_pad = ((N + 127) / 128) * 128;
    const int n_blocks = K / 128;
    const dim3 block(16, 16);
    const dim3 grid((n_blocks + 15) / 16, (n_pad + 15) / 16);
    mxfp8_swizzle_scales_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint32_t*>(scales_planar), scales_swizzled, N, n_pad, n_blocks);
}

void launch_mxfp8_planar_fused_t1_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0 || (K % 128) != 0) return;
    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;
    const size_t smem = static_cast<size_t>(K) + static_cast<size_t>(K / 32) * sizeof(float);
    const uint8_t* w_scales = w_planar + static_cast<size_t>(N) * K;
    if (N >= 3072 || K == 3072) {
        const dim3 grid(static_cast<unsigned>((N + 7) / 8));
        mxfp8_planar_fused_t1_v8_w8_kernel<<<grid, 256, smem, stream>>>(
            x_bf16, w_planar, w_scales, y_bf16, N, K, clamp_relu2_scale, inv_clamp);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 3) / 4));
        mxfp8_planar_fused_t1_v8_w4_kernel<<<grid, 128, smem, stream>>>(
            x_bf16, w_planar, w_scales, y_bf16, N, K, clamp_relu2_scale, inv_clamp);
    }
}

// Fused FP32 RMSNorm (BF16-rounded) + exact-activation W8A16 256-bit planar MXFP8 GEMV for K = 768, T = 1..4.
// Preloads the entire 24-group weight row via a single v8.u32 streaming load before RMSNorm to hide DRAM latency.
template <int TILE_T, int TOP_K = 0>
__device__ void mxfp8_planar_fused_rmsnorm_k768_stage(
    int row_block,
    int tid,
    const float* __restrict__ x_f32,
    const float* __restrict__ norm_w,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    float eps) {
    constexpr int kK = 768;
    constexpr int kGroups = 24;
    constexpr int kU4 = 96;
    __shared__ float s_red[TILE_T][8];
    __shared__ __align__(16) __nv_bfloat16 s_norm[TILE_T][kK];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * 8 + warp;
    const int valid_t = min(TILE_T, num_tokens);

    u32x8 wv{};
    uint8_t ws = 0;
    if (row < N && lane < kGroups) {
        const u32x8* w_row_v8 = reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(row) * kK);
        wv = ld_v8_u32_ef(w_row_v8 + lane);
        ws = __ldcs(w_scales + static_cast<size_t>(row) * kGroups + lane);
    }

    float v0[TILE_T], v1[TILE_T], v2[TILE_T];
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            if constexpr (TOP_K > 0) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                const float* pbase = x_f32 + static_cast<size_t>(t * TOP_K) * kK;
#pragma unroll
                for (int k = 0; k < TOP_K; ++k) {
                    const float* pr = pbase + static_cast<size_t>(k) * kK;
                    s0 += pr[tid];
                    s1 += pr[tid + 256];
                    s2 += pr[tid + 512];
                }
                v0[t] = __bfloat162float(__float2bfloat16(s0));
                v1[t] = __bfloat162float(__float2bfloat16(s1));
                v2[t] = __bfloat162float(__float2bfloat16(s2));
            } else {
                const float* xr = x_f32 + static_cast<size_t>(t) * kK;
                v0[t] = __bfloat162float(__float2bfloat16(xr[tid]));
                v1[t] = __bfloat162float(__float2bfloat16(xr[tid + 256]));
                v2[t] = __bfloat162float(__float2bfloat16(xr[tid + 512]));
            }
            const float ss = warp_reduce_sum(v0[t] * v0[t] + v1[t] * v1[t] + v2[t] * v2[t]);
            if (lane == 0) s_red[t][warp] = ss;
        }
    }
    __syncthreads();

    const float nw0 = __ldg(norm_w + tid);
    const float nw1 = __ldg(norm_w + tid + 256);
    const float nw2 = __ldg(norm_w + tid + 512);
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            float tot = (lane < 8) ? s_red[t][lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            const float inv = rsqrtf(tot * (1.0f / static_cast<float>(kK)) + eps);
            s_norm[t][tid] = __float2bfloat16(v0[t] * inv * nw0);
            s_norm[t][tid + 256] = __float2bfloat16(v1[t] * inv * nw1);
            s_norm[t][tid + 512] = __float2bfloat16(v2[t] * inv * nw2);
        }
    }
    __syncthreads();
    if (row >= N) return;

    float acc[TILE_T];
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    if (lane < kGroups) {
        const float sw = ue8m0_to_f32(ws);
        float4 wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = e4m3x4_to_f4(wv.v[j]);
#pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            if (t < valid_t) {
                const uint4* sx_u4 = reinterpret_cast<const uint4*>(s_norm[t]);
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 xq = sx_u4[lane * 4 + j];
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.z));
                    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.w));
                    p = fmaf(wf[2 * j].x, x0.x, fmaf(wf[2 * j].y, x0.y, fmaf(wf[2 * j].z, x1.x, fmaf(wf[2 * j].w, x1.y, p))));
                    p = fmaf(wf[2 * j + 1].x, x2.x, fmaf(wf[2 * j + 1].y, x2.y, fmaf(wf[2 * j + 1].z, x3.x, fmaf(wf[2 * j + 1].w, x3.y, p))));
                }
                acc[t] = p * sw;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) y_bf16[static_cast<size_t>(t) * N + row] = __float2bfloat16(sum);
        }
    }
    (void) kU4;
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_planar_fused_rmsnorm_t1_k768_kernel(
    const float* __restrict__ x_f32,
    const float* __restrict__ norm_w,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int N,
    float eps) {
    mxfp8_planar_fused_rmsnorm_k768_stage<1>(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_f32, norm_w, w_codes, w_scales, y_bf16, 1, N, eps);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_planar_fused_rmsnorm_t4_k768_kernel(
    const float* __restrict__ x_f32,
    const float* __restrict__ norm_w,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens,
    int N,
    float eps) {
    mxfp8_planar_fused_rmsnorm_k768_stage<4>(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_f32, norm_w, w_codes, w_scales, y_bf16, num_tokens, N, eps);
}

extern "C" __global__ __launch_bounds__(256) void mxfp8_planar_fused_rmsnorm_t1_det10_k768_kernel(
    const float* __restrict__ partial_pairs,
    const float* __restrict__ norm_w,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ w_scales,
    __nv_bfloat16* __restrict__ y_bf16,
    int N,
    float eps) {
    mxfp8_planar_fused_rmsnorm_k768_stage<1, 10>(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        partial_pairs, norm_w, w_codes, w_scales, y_bf16, 1, N, eps);
}

void launch_mxfp8_planar_fused_rmsnorm_bf16(
    const float* x_f32,
    const float* norm_w,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float eps,
    cudaStream_t stream,
    int partial_top_k) {
    if (num_tokens <= 0 || num_tokens > 4 || N <= 0 || K != 768) return;
    const uint8_t* w_scales = w_planar + static_cast<size_t>(N) * static_cast<size_t>(K);
    const dim3 grid(static_cast<unsigned>((N + 7) / 8));
    if (partial_top_k == 10 && num_tokens == 1) {
        mxfp8_planar_fused_rmsnorm_t1_det10_k768_kernel<<<grid, 256, 0, stream>>>(
            x_f32, norm_w, w_planar, w_scales, y_bf16, N, eps);
        return;
    }
    if (num_tokens == 1) {
        mxfp8_planar_fused_rmsnorm_t1_k768_kernel<<<grid, 256, 0, stream>>>(
            x_f32, norm_w, w_planar, w_scales, y_bf16, N, eps);
    } else {
        mxfp8_planar_fused_rmsnorm_t4_k768_kernel<<<grid, 256, 0, stream>>>(
            x_f32, norm_w, w_planar, w_scales, y_bf16, num_tokens, N, eps);
    }
}

void launch_mxfp8_planar_fused_t4_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream) {
    if (num_tokens <= 0 || num_tokens > 4 || N <= 0 || K <= 0 || (K % 128) != 0) return;
    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;
    const size_t smem = 4u * (static_cast<size_t>(K) + static_cast<size_t>(K / 32) * sizeof(float));
    const uint8_t* w_scales = w_planar + static_cast<size_t>(N) * K;
    const dim3 grid(static_cast<unsigned>((N + 7) / 8));
    mxfp8_planar_fused_t4_v8_w8_kernel<<<grid, 256, smem, stream>>>(
        x_bf16, w_planar, w_scales, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
}

void launch_mxfp8_planar_w8a16_f32(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    float* y_f32,
    int num_tokens,
    int N,
    int K,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return;
    const uint8_t* w_scales = w_planar + static_cast<size_t>(N) * K;
    const size_t per_tok_smem = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (num_tokens == 1) {
        const dim3 grid(static_cast<unsigned>((N + 3) / 4), 1u);
        mxfp8_planar_w8a16_f32_t1_w4_kernel<<<grid, 128, per_tok_smem, stream>>>(
            x_bf16, w_planar, w_scales, y_f32, 1, N, K);
    } else if (num_tokens <= 4) {
        const dim3 grid(static_cast<unsigned>((N + 3) / 4), 1u);
        mxfp8_planar_w8a16_f32_t4_w4_kernel<<<grid, 128, 4u * per_tok_smem, stream>>>(
            x_bf16, w_planar, w_scales, y_f32, num_tokens, N, K);
    } else if (num_tokens <= 8) {
        const uint32_t* ws_u32 = reinterpret_cast<const uint32_t*>(w_scales);
        if ((K % 1024) == 0 && ((reinterpret_cast<uintptr_t>(w_planar) & 31u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(w_scales) & 31u) == 0u)) {
            const dim3 grid(static_cast<unsigned>((N + 31) / 32), 1u);
            mxfp8_planar_w8a16_mma_f32_n8_2w_c8_kernel<<<grid, 64, 0, stream>>>(
                x_bf16, w_planar, ws_u32, y_f32, num_tokens, N, K);
        } else {
            const dim3 grid(static_cast<unsigned>((N + 63) / 64), 1u);
            mxfp8_planar_w8a16_mma_f32_n8_kernel<<<grid, 128, 0, stream>>>(
                x_bf16, w_planar, ws_u32, y_f32, num_tokens, N, K);
        }
    } else if (num_tokens <= 16) {
        const uint32_t* ws_u32 = reinterpret_cast<const uint32_t*>(w_scales);
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), 1u);
        mxfp8_planar_w8a16_mma_f32_n16_kernel<<<grid, 128, 0, stream>>>(
            x_bf16, w_planar, ws_u32, y_f32, num_tokens, N, K);
    } else if (num_tokens <= 32) {
        const uint32_t* ws_u32 = reinterpret_cast<const uint32_t*>(w_scales);
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), 1u);
        mxfp8_planar_w8a16_mma_f32_n32_kernel<<<grid, 128, 0, stream>>>(
            x_bf16, w_planar, ws_u32, y_f32, num_tokens, N, K);
    } else {
        const uint32_t* ws_u32 = reinterpret_cast<const uint32_t*>(w_scales);
        const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((num_tokens + 63) / 64));
        mxfp8_planar_w8a16_mma_f32_n64_kernel<<<grid, 128, 0, stream>>>(
            x_bf16, w_planar, ws_u32, y_f32, num_tokens, N, K);
    }
}

void launch_mxfp8_planar_w8a16_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return;
    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;
    const uint8_t* w_scales = w_planar + static_cast<size_t>(N) * K;
    const size_t per_tok_smem = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (num_tokens == 1) {
        const dim3 grid(static_cast<unsigned>((N + 7) / 8), 1u);
        mxfp8_planar_w8a16_bf16_t1_w8_kernel<<<grid, 256, per_tok_smem, stream>>>(
            x_bf16, w_planar, w_scales, y_bf16, 1, N, K, clamp_relu2_scale, inv_clamp);
    } else {
        const dim3 grid(static_cast<unsigned>((N + 7) / 8), static_cast<unsigned>((num_tokens + 3) / 4));
        mxfp8_planar_w8a16_bf16_t4_w8_kernel<<<grid, 256, 4u * per_tok_smem, stream>>>(
            x_bf16, w_planar, w_scales, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
    }
}

void launch_bf16_to_mxfp8_pack(
    const __nv_bfloat16* w_bf16,
    uint8_t* w_mxfp8,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_blocks = K / 128;
    const dim3 grid((n_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock, N);
    bf16_to_mxfp8_pack_kernel<<<grid, kBlockThreads, 0, stream>>>(w_bf16, w_mxfp8, K);
}

void launch_mxfp8_linear_fused_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_mxfp8,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0) return;
    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;
    const size_t per_tok_smem = static_cast<size_t>(K) + static_cast<size_t>(K / 32) * sizeof(float);
    if (num_tokens >= 2 && per_tok_smem * kMaxTileT <= 65536u) {
        if (per_tok_smem * kMaxTileT > 48000u) {
            static thread_local int max_smem_dev = -1;
            int dev = 0;
            cudaGetDevice(&dev);
            if (max_smem_dev != dev) {
                cudaFuncSetAttribute(mxfp8_linear_fused_t4_w4_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                max_smem_dev = dev;
            }
        }
        const dim3 grid((N + 3) / 4, (num_tokens + kMaxTileT - 1) / kMaxTileT);
        mxfp8_linear_fused_t4_w4_kernel<<<grid, 128, per_tok_smem * kMaxTileT, stream>>>(
            x_bf16, w_mxfp8, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
    } else if (N <= 1024) {
        const dim3 grid((N + 1) / 2, num_tokens);
        mxfp8_linear_fused_t1_w2_kernel<<<grid, 64, per_tok_smem, stream>>>(
            x_bf16, w_mxfp8, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
    } else {
        const dim3 grid((N + 3) / 4, num_tokens);
        mxfp8_linear_fused_t1_w4_kernel<<<grid, 128, per_tok_smem, stream>>>(
            x_bf16, w_mxfp8, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
    }
}

}  // namespace basalt::models::nemochonk
