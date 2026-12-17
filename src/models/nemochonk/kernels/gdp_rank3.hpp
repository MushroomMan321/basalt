// src/models/nemochonk/kernels/gdp_rank3.hpp - Rank-3 Householder Gated Delta Product kernels.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemochonk {

/// Causal depthwise conv1d (k=4) + SiLU over concatenated [q_raw, k_raw, v_raw] (d_conv = 16896),
/// updating the rolling 3-token conv state (`[d_conv, 3]`) and optionally writing per-token rollback
/// snapshots (`conv_snapshots[t]` of shape `[d_conv, 3]`) for MTP depth=3 verification.
void launch_gdp_conv1d_silu(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    __nv_bfloat16* y_out,
    int num_tokens,
    int d_conv,
    cudaStream_t stream);

/// Rank-3 Householder Gated Delta Product recurrent update + fused Mamba-2 gated RMSNorm
/// (`norm_before_gate = false`, group_size = v_dim = 64).
/// - `qkv_silu`: [num_tokens, 24*128 + 24*3*128 + 24*3*64] BF16 (output of `gdp_conv1d_silu`).
/// - `z_gate`:   [num_tokens, 24*64] BF16 output gate.
/// - `decay_raw`: [num_tokens, 24] BF16; `beta_raw`: [num_tokens, 24*3] BF16.
/// - `a_log`, `dt_bias`: [24] FP32; `o_norm_w`: [24*64] FP32.
/// - `ssm_state`: [24, 64, 128] FP32 (updated in place).
/// - `ssm_snapshots`: optional [num_tokens, 24, 64, 128] FP32 for 4-slot MTP rollback.
/// - `out`: [num_tokens, 24*64] BF16 ready for `wo` output projection.
void launch_gdp_rank3_step(
    const __nv_bfloat16* qkv_silu,
    const __nv_bfloat16* z_gate,
    const __nv_bfloat16* decay_raw,
    const __nv_bfloat16* beta_raw,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* out,
    int num_tokens,
    int n_heads,
    float norm_eps,
    cudaStream_t stream);

/// Restore SSM + conv state from accepted slot `accept_idx` after MTP verify window rollback.
void launch_gdp_rollback(
    const float* ssm_snapshots,
    float* ssm_state,
    const __nv_bfloat16* conv_snapshots,
    __nv_bfloat16* conv_state,
    int accept_idx,
    int ssm_elems,
    int conv_elems,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
