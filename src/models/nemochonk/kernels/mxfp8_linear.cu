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

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return static_cast<float>(q);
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

// Stage 3: Dequantize block_mxfp8 [N, (K/128)*132] -> BF16 [N, K] (1 warp per 32-element sub-block).
__device__ void mxfp8_dequant_to_bf16_stage(
    int row,
    int sb_block,
    int tid,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ w_bf16,
    int K) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_sub = K / 32;
    const int g = sb_block * kWarpsPerBlock + warp;
    if (g >= n_sub) return;

    const int n_blocks = K / 128;
    const int b = g >> 2;
    const int sb = g & 3;
    const uint8_t* blk = w_mxfp8 + (static_cast<size_t>(row) * n_blocks + b) * kMxfp8BlockBytes;
    const float sw = ue8m0_to_f32(blk[sb]);
    const float wv = e4m3_to_f32(blk[4 + sb * 32 + lane]);
    w_bf16[static_cast<size_t>(row) * K + g * 32 + lane] = __float2bfloat16(wv * sw);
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
    // Use 4-token weight-reusing tile whenever T >= 2 and 4 tokens fit comfortably in 48 KB SMEM (K <= 8192).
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
    const int n_sub = K / 32;
    const dim3 grid((n_sub + kWarpsPerBlock - 1) / kWarpsPerBlock, N);
    mxfp8_dequant_to_bf16_kernel<<<grid, kBlockThreads, 0, stream>>>(w_mxfp8, w_bf16, K);
}

}  // namespace basalt::models::nemochonk
