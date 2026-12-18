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

/// Fast full-GPU GDP pipeline reading directly from strided `gdp_in_buf` (`[T, in_stride]`):
///  1. Causal depthwise conv1d + SiLU (reads directly at stride `in_stride`, zero `cudaMemcpy2DAsync`!)
///  2. Parallel per-(head, tok) L2-norm of q/k[0..2] + decay/beta gate prep (FP32)
///  3. Zero-sync warp-per-vrow rank-3 Householder state update (head-major contiguous for T > 4!)
///  4. Group RMSNorm over v_dim=64 -> BF16 `[T, n_heads * 64]`.
/// Scratch sizes:
///  - `qkv_silu`: `[T, d_conv]` BF16
///  - `vz_hm`: `[T, n_heads * 4 * 64]` BF16 (head-major [head, T, 4, 64] staging for T > 4; optional when T <= 4)
///  - `qk_norm_f32`: `[T, n_heads * 4 * 128]` FP32
///  - `gates_f32`: `[T, n_heads * 4]` FP32
///  - `gated_out_f32`: `[T, n_heads * 64]` FP32
void launch_gdp_rank3_fast(
    const __nv_bfloat16* gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* qkv_silu,
    __nv_bfloat16* vz_hm,
    float* qk_norm_f32,
    float* gates_f32,
    float* gated_out_f32,
    __nv_bfloat16* out,
    int num_tokens,
    int n_heads,
    int d_conv,
    float norm_eps,
    cudaStream_t stream);

struct GdpBatchSlot {
    float* ssm_state;
    float* ssm_snapshots;
    __nv_bfloat16* conv_state;
    __nv_bfloat16* conv_snapshots;
};

struct GdpBatchSlots {
    GdpBatchSlot s[4];
};

/// Batched multi-slot GDP decode/verify (1..4 equal-length slots, Ts <= 4) in 3 single grid-z launches (zero H2D).
void launch_gdp_rank3_fast_batch(
    const __nv_bfloat16* gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* conv_w,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    GdpBatchSlots slots,
    int n_slots,
    int tokens_per_slot,
    __nv_bfloat16* qkv_silu,
    float* qk_norm_f32,
    float* gates_f32,
    float* gated_out_f32,
    __nv_bfloat16* out,
    int n_heads,
    int d_conv,
    float norm_eps,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
