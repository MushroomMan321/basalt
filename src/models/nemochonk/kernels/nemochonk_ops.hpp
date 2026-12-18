// src/models/nemochonk/kernels/nemochonk_ops.hpp - Auxiliary NemoChonk GPU ops (embedding wide-tile,
// LayerNorm, RMSNorm, Megatron MTP concat-norm, BF16 KV MQA for MTP, Q8_0 draft head pack, FP32 argmax).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemochonk {

/// Gather token embeddings [num_tokens, hidden_size] from `emb_table` and tile 3x into `wide_streams` [num_tokens, 3*D].
void launch_embed_tile_wide(
    const int32_t* token_ids,
    const __nv_bfloat16* emb_table,
    __nv_bfloat16* wide_streams,
    int num_tokens,
    int hidden_size,
    int num_streams,
    cudaStream_t stream);

/// Full LayerNorm with bias (eps=1e-6) for DSA indexer `q_input_norm`.
void launch_layernorm_bf16(
    const __nv_bfloat16* x_in,
    const float* weight,
    const float* bias,
    __nv_bfloat16* y_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

/// Standard RMSNorm (eps=1e-5) for single-stream MTP (`mtp_layers.0`).
void launch_rmsnorm_bf16(
    const __nv_bfloat16* x_in,
    const float* weight,
    __nv_bfloat16* y_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

/// Fused Megatron MTP input prep: [RMSNorm(embed(token_ids); norm_e), RMSNorm(h_prev; norm_h)] -> [T, 2*D] BF16.
void launch_mtp_megatron_concat_norm(
    const int32_t* token_ids,
    const __nv_bfloat16* emb_table,
    const __nv_bfloat16* h_prev,
    const float* norm_e_w,
    const float* norm_h_w,
    __nv_bfloat16* out_2d,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream);

/// Elementwise BF16 add: out[i] = bf16(f32(a[i]) + f32(b[i])).
void launch_bf16_add(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int64_t count,
    cudaStream_t stream);

/// Convert BF16 vector [count] -> FP32 [count] (used to stage h_lat for CPU expert offload).
void launch_bf16_to_f32(
    const __nv_bfloat16* in,
    float* out,
    int64_t count,
    cudaStream_t stream);

/// Accumulate mapped CPU-computed expert rows (`h_rows_dev[row_idx, n_lat]`) weighted by `weights` into `y_lat_accum`.
void launch_cpu_rows_weighted_accum(
    const float* h_rows_dev,
    const int32_t* tok_idx,
    const int32_t* row_idx,
    const float* weights,
    float* y_lat_accum,
    int n_cpu_entries,
    int n_lat,
    cudaStream_t stream);

/// Quantize BF16 weight matrix [n_rows, n_cols] -> ggml block_q8_0 rows (34 B/32 elems) for `--draft-lm-head q80-screen`.
void launch_bf16_to_q8_0_rows(
    const __nv_bfloat16* w_bf16,
    uint8_t* w_q8_0,
    int64_t n_rows,
    int n_cols,
    cudaStream_t stream);

/// Write BF16 K and V ([num_tokens, 256]) into MTP's BF16 KV cache ([max_seq, 512] BF16) at `slot_mapping[t]`.
void launch_dsa_kv_write_bf16(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    __nv_bfloat16* kv_cache_bf16,
    int num_tokens,
    cudaStream_t stream);

/// Sparse NoPE MQA attention (`16Q/1KV, d=256, scale=1/16`) over MTP's BF16 KV cache.
/// When `split_scratch != nullptr` (sized `num_tokens * 16 * 8 * 258` floats), uses 8-way Split-K (128 CTAs/token).
void launch_dsa_sparse_mqa_attn_bf16(
    const __nv_bfloat16* q_mqa,
    const __nv_bfloat16* kv_cache_bf16,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch = nullptr);

/// Multi-session BF16 KV table for batched MTP.0 DSA (up to 4 concurrent sessions).
struct MtpKvBatchCaches {
    __nv_bfloat16* kv[4] = {};
    int32_t row_end[4] = {};
    int n_sessions = 1;
};

void launch_dsa_kv_write_bf16_batch(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    MtpKvBatchCaches caches,
    int num_tokens,
    cudaStream_t stream);

void launch_dsa_sparse_mqa_attn_bf16_batch(
    const __nv_bfloat16* q_mqa,
    MtpKvBatchCaches caches,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch = nullptr);

/// Blackwell CUDA Graph Conditional IF controller for B=1 MTP drafting: evaluates `prod_{i=0..step} conf[i] >= thresh`,
/// sets `h_next` (1 = continue drafting, 0 = skip remaining steps), and marks skipped steps `step+1..max_d-1` as `-1.0f`.
bool launch_mtp_draft_cond(
    float* conf,
    int step,
    int max_d,
    float thresh,
    unsigned long long h_next,
    cudaStream_t stream);

/// FP32 argmax over [num_tokens, vocab_size] logits -> `out_ids[num_tokens]`.
void launch_argmax_f32(
    const float* logits,
    int32_t* out_ids,
    int num_tokens,
    int vocab_size,
    cudaStream_t stream);

/// FP32 argmax + calibrated top-1 softmax probability over [num_tokens, vocab_size] logits.
void launch_argmax_softmax_f32(
    const float* logits,
    int32_t* out_ids,
    float* out_probs,
    int num_tokens,
    int vocab_size,
    cudaStream_t stream);

/// Vectorized 128-bit BF16 GEMV for small decode windows (`T = 1..4`):
///   Y_bf16[T, N] = X_bf16[T, K] @ W_bf16[N, K]^T   (FP32 accumulation, optional Clamped-ReLU^2 epilogue).
void launch_bf16_gemv_bf16(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_bf16,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream);

/// Vectorized 128-bit BF16->FP32 GEMV for `output.weight` and router (`T = 1..4`):
///   Y_f32[T, N] = X_bf16[T, K] @ W_bf16[N, K]^T   (FP32 accumulation).
void launch_bf16_gemv_f32(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_bf16,
    float* y_f32,
    int num_tokens,
    int N,
    int K,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
