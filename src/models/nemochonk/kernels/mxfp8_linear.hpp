// src/models/nemochonk/kernels/mxfp8_linear.hpp - Native block_mxfp8 (type 46: 132B/128 = 4 UE8M0 + 128 E4M3)
// decode GEMV (with 1x32 dynamic MXFP8 act quant) and prefill BF16 dequant helper for cuBLAS TensorCore GEMM.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemochonk {

/// Dynamic 1x32 UE8M0 MXFP8 activation quantizer matching ref-vllm wide_residual.py:85-99.
/// - `x_bf16`: [num_tokens, K] BF16 (K divisible by 32)
/// - `x_fp8`:  [num_tokens, K] uint8 (E4M3)
/// - `x_scale`: [num_tokens, K/32] uint8 (UE8M0)
void launch_quant_act_mxfp8_1x32(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_fp8,
    uint8_t* x_scale,
    int num_tokens,
    int K,
    cudaStream_t stream);

/// Native block_mxfp8 decode/small-window linear: Y[T, N] = X_mxfp8[T, K] @ W_mxfp8[N, K]^T -> BF16.
/// - `x_fp8`:   [T, K] E4M3 bytes; `x_scale`: [T, K/32] UE8M0 bytes
/// - `w_mxfp8`: [N, (K/128) * 132] Basalt block_mxfp8 bytes (type 46)
/// - `y_bf16`:  [T, N] BF16 output (K divisible by 128)
void launch_mxfp8_linear_gemv(
    const uint8_t* x_fp8,
    const uint8_t* x_scale,
    const uint8_t* w_mxfp8,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    cudaStream_t stream);

/// Dequantize a block_mxfp8 matrix [N, (K/128)*132] -> BF16 [N, K].
void launch_mxfp8_dequant_to_bf16(
    const uint8_t* w_mxfp8,
    __nv_bfloat16* w_bf16,
    int N,
    int K,
    cudaStream_t stream);

/// Pack a BF16 weight matrix [N, K] -> planar MXFP8 (`codes[N, K]` 32B-aligned followed by `scales[N, K/32]`).
void launch_bf16_to_mxfp8_planar_pack(
    const __nv_bfloat16* w_bf16,
    uint8_t* w_planar,
    int N,
    int K,
    cudaStream_t stream);

/// Repack interleaved Basalt block_mxfp8 [N, (K/128)*132] -> planar MXFP8 (`codes[N, K]` + `scales[N, K/32]`).
void launch_mxfp8_repack_planar(
    const uint8_t* w_block,
    uint8_t* w_planar,
    int N,
    int K,
    cudaStream_t stream);

/// Vectorized 256-bit dequantize planar MXFP8 (`codes[N, K]` + `scales[N, K/32]`) -> BF16 [N, K] for prefill GEMM.
void launch_mxfp8_planar_dequant_to_bf16(
    const uint8_t* w_planar,
    __nv_bfloat16* w_bf16,
    int N,
    int K,
    cudaStream_t stream);

/// Quantize BF16 activations [M, K] into E4M3 codes [M, K] and 128x4 swizzled UE8M0 scales for VEC32_UE8M0 cuBLASLt.
void launch_mxfp8_quant_act_swizzled(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_fp8,
    uint8_t* x_scales_swizzled,
    int M,
    int K,
    cudaStream_t stream);

/// Fused clamped-ReLU^2 + 128x4 swizzled MXFP8 activation quantization directly from BF16 pre-activation [M, K].
void launch_mxfp8_clamped_relu2_quant_swizzled(
    const __nv_bfloat16* x_bf16,
    uint8_t* x_fp8,
    uint8_t* x_scales_swizzled,
    int M,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream);

/// Swizzle planar UE8M0 weight scales [N, K/32] into 128x4 block-scaled layout for VEC32_UE8M0 cuBLASLt.
void launch_mxfp8_swizzle_scales(
    const uint8_t* scales_planar,
    uint8_t* scales_swizzled,
    int N,
    int K,
    cudaStream_t stream);

/// Single-launch fused 1x32 activation quantization + 256-bit planar MXFP8 GEMV for T = 1 decode.
void launch_mxfp8_planar_fused_t1_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream);

/// Single-launch fused 1x32 activation quantization + 256-bit planar MXFP8 GEMV for T = 2..4 wide projections.
void launch_mxfp8_planar_fused_t4_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream);

/// Single-launch fused FP32 RMSNorm (BF16-rounded) + exact-activation W8A16 256-bit planar MXFP8 GEMV for K = 768, T = 1..4.
/// When `partial_top_k == 10`, `x_f32` points to `[T * 10, 768]` disjoint W2 partials summed in canonical rank order.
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
    int partial_top_k = 0);

/// Exact-activation (W8A16) 256-bit planar MXFP8 -> FP32 linear for T = 1..32+ (e.g., packed output.weight lm_head):
/// uses 8-warp GEMV for T = 1..4 and single-pass BF16 Tensor Core MMA for T >= 5.
void launch_mxfp8_planar_w8a16_f32(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    float* y_f32,
    int num_tokens,
    int N,
    int K,
    cudaStream_t stream);

/// Exact-activation (W8A16) 256-bit planar MXFP8 -> BF16 GEMV for T = 1..4 (for packed BF16 trunk linears).
void launch_mxfp8_planar_w8a16_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream);

/// Native Blackwell (`sm_120a`/`sm_121a`) planar MXFP8 Tensor Core linear (`kind::mxf8f6f4.block_scale.m16n8k32`)
/// with PDL-overlapped 1x32 activation quantization, 256-bit `v8.u32 L1::no_allocate.L2::evict_first` row streaming,
/// ticketed GPU-scope Split-K for small-N, and optional Clamped-ReLU^2 epilogue for T = 1..16.
void launch_mxfp8_planar_mma_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_planar,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    uint32_t* act_u32_scratch,
    uint32_t* act_scale_scratch,
    float* splitk_scratch,
    int32_t* tickets_scratch,
    cudaStream_t stream);

/// Pack a BF16 weight matrix [N, K] -> Basalt block_mxfp8 [N, (K/128)*132] (1x32 UE8M0 + E4M3).
void launch_bf16_to_mxfp8_pack(
    const __nv_bfloat16* w_bf16,
    uint8_t* w_mxfp8,
    int N,
    int K,
    cudaStream_t stream);

/// Fused dynamic 1x32 MXFP8 activation quantization + multi-token weight-reusing block_mxfp8 GEMV:
///   Y[T, N] = quant_1x32(X_bf16[T, K]) @ W_mxfp8[N, K]^T -> BF16
/// Eliminates the separate quant_act kernel launch and uses 2-block-unrolled coalesced __ldcs loads.
/// When `clamp_relu2_scale > 0.0f`, fuses `relu(s * tanh(y / s))^2` directly into the BF16 epilogue.
void launch_mxfp8_linear_fused_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_mxfp8,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream);

/// Native Blackwell (`sm_120a`/`sm_121a`) block-scaled MXFP8 Tensor Core linear (`kind::mxf8f6f4.block_scale.m16n8k32`)
/// with PDL-overlapped 1x32 activation quantization, 128-bit `uint4` 4-block streaming (2-stage `cp.async.cg` for
/// small-N), ticketed Split-K (zero separate reduction launch), and optional Clamped-ReLU^2 epilogue for T = 1..16.
/// - `act_u32_scratch`:  at least `num_tokens * (K / 4)` uint32s (16B aligned)
/// - `act_scale_scratch`: at least `num_tokens * (K / 128)` uint32s (16B aligned)
/// - `splitk_scratch`:   at least `4 * num_tokens * N` floats
/// - `tickets_scratch`:  zero-initialized buffer of at least `2 * ((N + 15) / 16)` int32s (auto-reset to 0 per launch)
void launch_mxfp8_linear_mma_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_mxfp8,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    uint32_t* act_u32_scratch,
    uint32_t* act_scale_scratch,
    float* splitk_scratch,
    int32_t* tickets_scratch,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
