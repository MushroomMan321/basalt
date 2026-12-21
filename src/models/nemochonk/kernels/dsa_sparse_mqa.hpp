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

/// Quantize MQA K and V ([num_tokens, 256] BF16, row stride `kv_stride`) into the 528B/token paged FP8 KV cache
/// (`[256 B K_fp8 | 256 B V_fp8 | 4 x FP32 upward pow2 scales]`) at `slot_mapping[t]`.
void launch_dsa_kv_write_528(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    uint8_t* kv_cache_528,
    int num_tokens,
    cudaStream_t stream,
    int kv_stride = 256);

/// Fused DSA 528B FP8 KV cache write + Indexer Q FP8 quant + K LayerNorm/132B cache write in 1 launch (288 threads/tok).
void launch_dsa_kv_and_indexer_prep_528(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    int kv_stride,
    const __nv_bfloat16* q_idx,
    const __nv_bfloat16* k_idx,
    const __nv_bfloat16* w_idx,
    const float* k_norm_w,
    const float* k_norm_b,
    const int32_t* slot_mapping,
    uint8_t* kv_cache_528,
    uint8_t* q_idx_fp8,
    float* w_eff_out,
    uint8_t* idx_k_cache_132,
    int num_tokens,
    float k_norm_eps,
    float amax_floor,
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
    cudaStream_t stream,
    bool unify_t1 = false);

inline constexpr int kDsaTopkMaxTokens = 8;
inline constexpr size_t kDsaTopkScratchBytes =
    static_cast<size_t>(kDsaTopkMaxTokens) * (2048u + 8u + 8192u) * sizeof(uint32_t) + 256u;

/// Select top-K (`topk <= 2048`) positions per query token from `scores_in` (pads with -1 when `seq_lens[t] < topk`).
/// When `topk_scratch != nullptr` (zero-initialized buffer of `kDsaTopkScratchBytes`, auto-reset per launch),
/// `num_tokens <= 8`, and `max_seq_len > 16384`, uses a 2-pass parallel 48-CTA 11-bit radix top-K selector.
void launch_dsa_indexer_topk(
    const float* scores_in,
    const int32_t* seq_lens,
    int32_t* topk_indices,
    int num_tokens,
    int max_seq_len,
    int topk,
    cudaStream_t stream,
    void* topk_scratch = nullptr);

inline constexpr int kDsaSplitK = 8;
inline constexpr int kDsaSplitRowFloats = 258;  // 256 acc + m_max + l_sum

/// Sparse NoPE MQA attention (`16 Q heads / 1 KV head`, `head_dim = 256`, `scale = 1/16`)
/// reading exclusively from gathered `topk_indices` in the 528B FP8 KV cache.
/// When `split_scratch != nullptr` (sized `max(num_tokens * kDsaSplitK, 512) * 16 * kDsaSplitRowFloats` floats) and
/// `topk >= 256`, uses Q-head-shared Split-K FlashDecoding for `T <= 8` (reading each KV row once across all heads)
/// and 8-way Split-K for larger decode windows.
void launch_dsa_sparse_mqa_attn(
    const __nv_bfloat16* q_mqa,
    const uint8_t* kv_cache_528,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch = nullptr,
    int n_heads = 16,
    int q_stride = 0,
    bool compact_gpu = false);

/// Multi-session DSA cache table (up to 16 concurrent sessions, passed by value) for single-launch batched DSA.
struct DsaBatchCaches {
    uint8_t* idx_k[16] = {};   // per-session 132B indexer K cache
    uint8_t* kv[16] = {};      // per-session 528B FP8 KV cache (or BF16 KV ptr for MTP)
    int32_t row_end[16] = {};  // cumulative token row end for session 0..15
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
    cudaStream_t stream,
    int kv_stride = 256);

void launch_dsa_kv_and_indexer_prep_528_batch(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    int kv_stride,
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
    float* split_scratch = nullptr,
    int n_heads = 16,
    int q_stride = 0);

/// Split fused QKV `[T, q_dim + 2 * kv_dim]` (or KV `[T, 2 * kv_dim]` when `q_dim == 0`) into contiguous buffers.
void launch_dsa_split_qkv_bf16(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int num_tokens,
    int q_dim,
    int kv_dim,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
