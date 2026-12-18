// src/models/nemochonk/kernels/wide_residual.hpp - 3-stream wide_residual write, dual read, RMSNorm, MXFP8 act quant.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemochonk {

/// Fused 3-stream wide_residual write (optional) + up to two read+RMSNorms (+ optional 1x32 UE8M0 MXFP8 quant).
/// - `streams`: [num_tokens, 3 * hidden_size] BF16 (updated in place when `update != nullptr`).
/// - `update`, `extra_update`: optional [num_tokens, hidden_size] BF16 updates summed before writing.
/// - `write_logit`, `retention_logit`: [3] FP32 (required when `update != nullptr`).
/// - `read_logit1`, `norm_w1`, `out1`: primary read (mixer or FFN input), BF16 [num_tokens, hidden_size].
/// - `q1_fp8`, `scale1_ue8m0`: optional MXFP8 dynamic quant output ([num_tokens, hidden_size] E4M3 + [num_tokens, hidden_size/32] UE8M0).
/// - `read_logit2`, `norm_w2`, `out2`: optional secondary read (`shortcut_moe_pos1` from pre-mixer streams).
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
    bool skip_stream_store = false);

/// Fused 3-stream wide_residual write + dual read + RMSNorm + direct 128x4 swizzled MXFP8 quant for cuBLASLt.
/// When `out1 == nullptr`, skips writing BF16 `out1` and emits only E4M3 `q1_fp8` and swizzled `scale1_swz`.
/// When `q2_fp8 != nullptr && scale2_swz != nullptr` with secondary read active, also emits swizzled MXFP8 for `out2`.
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
    uint8_t* q2_fp8 = nullptr,
    uint8_t* scale2_swz = nullptr);

/// Final 3-stream wide_residual readout + RMSNorm before lm_head.
void launch_wide_residual_readout(
    const __nv_bfloat16* streams,
    const float* read_logit,
    const float* norm_w,
    __nv_bfloat16* out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
