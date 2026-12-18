// src/models/nemochonk/kernels/mxfp8_linear.cu - Native block_mxfp8 (type 46) dynamic act quant, decode GEMV,
// and prefill BF16 dequant kernels for sm_120a / sm_121a.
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

// Stage 2: Native block_mxfp8 GEMV (1 warp per output row, 8 warps/block).
// Each lane processes 1 element of each 32-value sub-block across all 4 sub-blocks of a 128-value block_mxfp8.
__device__ void mxfp8_linear_gemv_stage(
    int tok,
    int row_block,
    int tid,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int N,
    int K) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * kWarpsPerBlock + warp;
    if (row >= N) return;

    const int n_blocks = K / 128;
    const int n_groups = K / 32;
    const uint8_t* w_row = w_mxfp8 + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * kMxfp8BlockBytes;
    const uint8_t* x_row = x_fp8 + static_cast<size_t>(tok) * K;
    const uint8_t* xs_row = x_scale + static_cast<size_t>(tok) * n_groups;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = w_row + static_cast<size_t>(b) * kMxfp8BlockBytes;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const float sw = ue8m0_to_f32(blk[sb]);
            const float sx = ue8m0_to_f32(xs_row[b * 4 + sb]);
            const float wv = e4m3_to_f32(blk[4 + sb * 32 + lane]);
            const float xv = e4m3_to_f32(x_row[b * 128 + sb * 32 + lane]);
            acc = fmaf(wv * xv, sw * sx, acc);
        }
    }
    const float sum = warp_reduce_sum(acc);
    if (lane == 0) {
        y_bf16[static_cast<size_t>(tok) * N + row] = __float2bfloat16(sum);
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

extern "C" __global__ __launch_bounds__(kBlockThreads) void mxfp8_linear_gemv_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    int N,
    int K) {
    mxfp8_linear_gemv_stage(blockIdx.y, blockIdx.x, threadIdx.x, x_fp8, x_scale, w_mxfp8, y_bf16, N, K);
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
    const dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, num_tokens);
    mxfp8_linear_gemv_kernel<<<grid, kBlockThreads, 0, stream>>>(x_fp8, x_scale, w_mxfp8, y_bf16, N, K);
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
