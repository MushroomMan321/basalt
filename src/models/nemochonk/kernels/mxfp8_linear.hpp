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

/// Dequantize a block_mxfp8 matrix [N, (K/128)*132] -> BF16 [N, K] for cuBLAS prefill GEMM (T > 8).
void launch_mxfp8_dequant_to_bf16(
    const uint8_t* w_mxfp8,
    __nv_bfloat16* w_bf16,
    int N,
    int K,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
