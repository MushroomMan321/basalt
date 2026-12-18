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
// Each lane owns one 32-element sub-block per 1024-element stride for 100% coalesced 32B loads.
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

    uint32_t* sx_u32 = smem_raw;
    float* sxs = reinterpret_cast<float*>(smem_raw + n_u32);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sb = lane >> 3;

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

    const int row = row_block * WARPS + warp;
    if (row >= N) return;

    const u32x8* w_row_v8 = reinterpret_cast<const u32x8*>(w_codes + static_cast<size_t>(row) * K);
    const uint8_t* ws_row = w_scales + static_cast<size_t>(row) * n_groups;
    const u32x8* sx_v8 = reinterpret_cast<const u32x8*>(sx_u32);

    float acc = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const u32x8 wv = ld_v8_u32_ef(w_row_v8 + g);
        const float sw = ue8m0_to_f32(__ldcs(ws_row + g));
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
    bf16_to_mxfp8_planar_pack_stage(blockIdx.y, blockIdx.x, threadIdx.x, w_bf16, w_codes, w_scales_u32, K);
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

void launch_bf16_to_mxfp8_planar_pack(
    const __nv_bfloat16* w_bf16,
    uint8_t* w_planar,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int n_blocks = K / 128;
    const dim3 grid((n_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock, N);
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
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    mxfp8_planar_fused_t1_v8_w4_kernel<<<grid, 128, smem, stream>>>(
        x_bf16, w_planar, w_scales, y_bf16, N, K, clamp_relu2_scale, inv_clamp);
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
