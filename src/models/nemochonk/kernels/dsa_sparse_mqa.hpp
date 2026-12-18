// src/models/nemochonk/kernels/dsa_sparse_mqa.hpp - DSA FP8 Lightning Indexer + 132B K cache + 528B FP8 KV + d=256 NoPE MQA.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemochonk {

/// Quantize indexer Q ([num_tokens, 4, 128] BF16) to FP8 E4M3 + fold q_scale * weights_scale into w_eff ([num_tokens, 4]),
/// and LayerNorm(eps=1e-6) + FP8 UE8M0 quantize indexer K ([num_tokens, 128] BF16) into the 132B/token paged K cache
/// (`[128 B E4M3 | 4 B FP32 scale]`) at `slot_mapping[t]`.
void launch_dsa_indexer_prep_cache(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* k_idx,
    const __nv_bfloat16* w_idx,
    const float* k_norm_w,
    const float* k_norm_b,
    const int32_t* slot_mapping,
    uint8_t* q_idx_fp8,
    float* w_eff_out,
    uint8_t* idx_k_cache_132,
    int num_tokens,
    float k_norm_eps,
    float amax_floor,
    cudaStream_t stream);

/// Quantize MQA K and V ([num_tokens, 256] BF16) into the 528B/token paged FP8 KV cache
/// (`[256 B K_fp8 | 256 B V_fp8 | 4 x FP32 upward pow2 scales]`) at `slot_mapping[t]`.
void launch_dsa_kv_write_528(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    uint8_t* kv_cache_528,
    int num_tokens,
    cudaStream_t stream);

/// Compute 4-head FP8 ReLU indexer scores for each query token `t` against cached keys `0 .. seq_lens[t]-1`:
///   score(t, j) = s_k[j] * sum_{h=0..3} w_eff[t, h] * ReLU(q_fp8[t, h] . k_fp8[j])
void launch_dsa_indexer_score(
    const uint8_t* q_idx_fp8,
    const float* w_eff,
    const uint8_t* idx_k_cache_132,
    const int32_t* seq_lens,
    float* scores_out,
    int num_tokens,
    int max_seq_len,
    cudaStream_t stream);

/// Select top-K (`topk <= 2048`) positions per query token from `scores_in` (pads with -1 when `seq_lens[t] < topk`).
void launch_dsa_indexer_topk(
    const float* scores_in,
    const int32_t* seq_lens,
    int32_t* topk_indices,
    int num_tokens,
    int max_seq_len,
    int topk,
    cudaStream_t stream);

inline constexpr int kDsaSplitK = 8;
inline constexpr int kDsaSplitRowFloats = 258;  // 256 acc + m_max + l_sum

/// Sparse NoPE MQA attention (`16 Q heads / 1 KV head`, `head_dim = 256`, `scale = 1/16`)
/// reading exclusively from gathered `topk_indices` in the 528B FP8 KV cache.
/// When `split_scratch != nullptr` (sized `num_tokens * 16 * kDsaSplitK * kDsaSplitRowFloats` floats) and
/// `topk >= 256`, uses 8-way Split-K FlashDecoding across 128..2048 CTAs for full Blackwell SM saturation.
void launch_dsa_sparse_mqa_attn(
    const __nv_bfloat16* q_mqa,
    const uint8_t* kv_cache_528,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch = nullptr);

/// Multi-session DSA cache table (up to 4 concurrent sessions, passed by value) for single-launch batched DSA.
struct DsaBatchCaches {
    uint8_t* idx_k[4] = {};   // per-session 132B indexer K cache
    uint8_t* kv[4] = {};      // per-session 528B FP8 KV cache (or BF16 KV ptr for MTP)
    int32_t row_end[4] = {};  // cumulative token row end for session 0..3
    int n_sessions = 1;
};

void launch_dsa_indexer_prep_cache_batch(
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* k_idx,
    const __nv_bfloat16* w_idx,
    const float* k_norm_w,
    const float* k_norm_b,
    const int32_t* slot_mapping,
    uint8_t* q_idx_fp8,
    float* w_eff_out,
    DsaBatchCaches caches,
    int num_tokens,
    float k_norm_eps,
    float amax_floor,
    cudaStream_t stream);

void launch_dsa_kv_write_528_batch(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    DsaBatchCaches caches,
    int num_tokens,
    cudaStream_t stream);

void launch_dsa_indexer_score_batch(
    const uint8_t* q_idx_fp8,
    const float* w_eff,
    DsaBatchCaches caches,
    const int32_t* seq_lens,
    float* scores_out,
    int num_tokens,
    int max_seq_len,
    cudaStream_t stream);

void launch_dsa_sparse_mqa_attn_batch(
    const __nv_bfloat16* q_mqa,
    DsaBatchCaches caches,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch = nullptr);

}  // namespace basalt::models::nemochonk
