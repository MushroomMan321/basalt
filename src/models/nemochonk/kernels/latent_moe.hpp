// src/models/nemochonk/kernels/latent_moe.hpp - Latent Shortcut MoE: NORMALIZED_SIGMOID + score-space bias router,
// non-gated 2-matrix MXFP4 (w1/w2) + Clamped-ReLU^2 (16*tanh(x/16)), and latent RMSNorm.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemochonk {

/// Score-space NORMALIZED_SIGMOID router:
///   p = sigmoid(logits), keys = p + router_biases, topk = TopK(keys, top_k),
///   weights[k] = routed_scale * p[topk[k]] / sum_j p[topk[j]]  (bias NOT added to weights).
void launch_latent_moe_router_topk(
    const float* logits,
    const float* router_biases,
    int32_t* topk_ids,
    float* topk_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float routed_scale,
    cudaStream_t stream);

/// Clamped Squared-ReLU activation: relu(clamp_scale * tanh(x / clamp_scale))^2.
/// `round_before_sq=true` matches moe.py:197-199; `false` matches mlp.py:33-35.
void launch_clamped_relu2(
    const __nv_bfloat16* x_in,
    __nv_bfloat16* y_out,
    int64_t num_elements,
    float clamp_scale,
    bool round_before_sq,
    cudaStream_t stream);

/// Non-gated MXFP4 expert W1 GEMV + fused Clamped-ReLU^2 (block_mxfp4, 17 B / 32 elems).
/// - `expert_blobs`: array of `n_active` device pointers to each active expert's `[w1 | w2]` blob.
/// - `tok_idx`: token index for each active (token, slot) pair [n_active].
/// - `h_lat`: [num_tokens, n_lat] BF16 latent down-projection output (`n_lat = 768`).
/// - `mid_out`: [n_active, n_ff] BF16 post-activation intermediate (`n_ff = 4096`).
void launch_mxfp4_nongated_w1_clamped_relu2(
    const uint8_t* const* expert_blobs,
    const int32_t* tok_idx,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_out,
    int n_active,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream);

/// Non-gated MXFP4 expert W2 GEMV + routed weight accumulation into FP32 `y_lat` (`[num_tokens, n_lat]`).
void launch_mxfp4_nongated_w2_accum(
    const uint8_t* const* expert_blobs,
    size_t w2_offset,
    const int32_t* tok_idx,
    const float* weights,
    const __nv_bfloat16* mid_in,
    float* y_lat_accum,
    int n_active,
    int n_lat,
    int n_ff,
    cudaStream_t stream);

/// Zero-sync 100%-VRAM-resident indexed W1+Clamped-ReLU^2: indexes `layer_expert_table[topk_ids[e]]` directly on GPU.
void launch_mxfp4_nongated_w1_indexed(
    const uint8_t* const* layer_expert_table,
    const int32_t* topk_ids,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_out,
    int num_tokens,
    int top_k,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream);

/// Zero-sync 100%-VRAM-resident indexed W2+accum: indexes `layer_expert_table[topk_ids[e]]` directly on GPU.
void launch_mxfp4_nongated_w2_indexed(
    const uint8_t* const* layer_expert_table,
    size_t w2_offset,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* mid_in,
    float* y_lat_accum,
    int num_tokens,
    int top_k,
    int n_lat,
    int n_ff,
    cudaStream_t stream);

/// Zero-atomicAdd deterministic variant of `launch_mxfp4_nongated_w2_indexed`: writes disjoint
/// `[num_tokens * top_k, n_lat]` FP32 partial rows (no `cudaMemsetAsync`, no FP32 `atomicAdd`).
void launch_mxfp4_nongated_w2_indexed_det(
    const uint8_t* const* layer_expert_table,
    size_t w2_offset,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* mid_in,
    float* partial_pairs,
    int num_tokens,
    int top_k,
    int n_lat,
    int n_ff,
    cudaStream_t stream);

/// Canonical ascending rank-order (`k = 0..top_k-1`) FP32 reduction `[num_tokens * top_k, n_lat] -> [num_tokens, n_lat]`.
void launch_mxfp4_reduce_pairs_det(
    const float* partial_pairs,
    float* y_lat_accum,
    int num_tokens,
    int top_k,
    int n_lat,
    cudaStream_t stream);

/// Fused canonical ascending rank-order FP32 reduction + Latent RMSNorm (`[T * top_k, 768] FP32 -> [T, 768] BF16`).
void launch_mxfp4_reduce_pairs_rmsnorm_det(
    const float* partial_pairs,
    const float* norm_w,
    __nv_bfloat16* y_normed,
    int num_tokens,
    int top_k,
    int n_lat,
    float eps,
    cudaStream_t stream);

/// Latent RMSNorm (`y_lat` [num_tokens, n_lat] FP32 -> BF16 normed for `routed_expert_up_proj`).
void launch_latent_rmsnorm(
    const float* y_lat_accum,
    const float* norm_w,
    __nv_bfloat16* y_normed,
    int num_tokens,
    int n_lat,
    float eps,
    cudaStream_t stream);

/// Fused Latent RMSNorm + direct 128x4 swizzled MXFP8 quant (`n_lat == 768`) for cuBLASLt `ffn_routed_up`.
void launch_latent_rmsnorm_quant_swz(
    const float* y_lat_accum,
    const float* norm_w,
    uint8_t* q_fp8,
    uint8_t* scale_swz,
    int num_tokens,
    int n_lat,
    float eps,
    cudaStream_t stream);

/// Grouped MoE tile sizes along the token/pair axis:
///  - Decode/verify (`T <= kMaxWindowTokens`): TILE_M = 16
///  - Prefill (`T > kMaxWindowTokens`): TILE_M = 64 for W2 and 1 weight-stationary pass per expert for W1
inline constexpr int kMoeDecodeTileM = 16;
inline constexpr int kMoePrefillTileM = 64;
inline constexpr int kMoeGroupTileM = kMoeDecodeTileM;

/// Upper bound on active `(expert, m_tile)` tiles for `num_tokens * top_k` pairs across `num_experts`.
inline int moe_group_max_tiles(int num_tokens, int top_k, int num_experts, int tile_m = kMoeDecodeTileM) {
    const int pairs = num_tokens * top_k;
    const int bound = num_experts + pairs / tile_m;
    return pairs < bound ? pairs : bound;
}

/// Zero-sync GPU expert grouper & tile planner (`num_experts <= 512`, CUDA-Graph safe).
/// When `exp_start` and `exp_cnt` are non-null, also records per-expert `[start, cnt)` spans (`[num_experts]`).
void launch_latent_moe_group_tiles(
    const int32_t* topk_ids,
    const float* topk_weights,
    int num_tokens,
    int top_k,
    int num_experts,
    int tile_m,
    int32_t* tile_eid,
    int32_t* tile_start,
    int32_t* tile_cnt,
    int32_t* d_n_tiles,
    int32_t* sorted_tok,
    int32_t* sorted_pair,
    float* sorted_w,
    cudaStream_t stream,
    int32_t* exp_start = nullptr,
    int32_t* exp_cnt = nullptr);

/// Grouped Blackwell Tensor Core (`mma.m16n8k16.f32.f16.f16.f32`) MXFP4 W1 + Clamped-ReLU^2.
void launch_mxfp4_grouped_w1_mma(
    const uint8_t* const* layer_expert_table,
    const int32_t* tile_eid,
    const int32_t* tile_start,
    const int32_t* tile_cnt,
    const int32_t* d_n_tiles,
    const int32_t* sorted_tok,
    const int32_t* sorted_pair,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_out,
    int max_tiles,
    int tile_m,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream);

/// Grouped Blackwell Tensor Core (`mma.m16n8k16.f32.f16.f16.f32`) MXFP4 W2 + weighted FP32 accum.
void launch_mxfp4_grouped_w2_mma(
    const uint8_t* const* layer_expert_table,
    size_t w2_offset,
    const int32_t* tile_eid,
    const int32_t* tile_start,
    const int32_t* tile_cnt,
    const int32_t* d_n_tiles,
    const int32_t* sorted_tok,
    const int32_t* sorted_pair,
    const float* sorted_w,
    const __nv_bfloat16* mid_in,
    float* y_lat_accum,
    int max_tiles,
    int tile_m,
    int n_lat,
    int n_ff,
    cudaStream_t stream);

/// Native Blackwell (`sm_120a`/`sm_121a`) grouped MXFP4xMXFP8 Tensor Core W1+W2 pair
/// (`kind::mxf8f6f4.block_scale.m16n8k32.e2m1.e4m3`) with 256-bit `v8.u32 L1::no_allocate.L2::evict_first`
/// streaming, fused Clamped-ReLU^2 + MXFP8 W1 epilogue, and software-pipelined prefill.
/// Reuses existing BF16 `mid_scratch` ([num_tokens * top_k * n_ff * 2] bytes) with zero extra VRAM.
void launch_mxfp4_grouped_native_pair(
    const uint8_t* const* layer_expert_table,
    size_t w2_offset,
    const int32_t* tile_eid,
    const int32_t* tile_start,
    const int32_t* tile_cnt,
    const int32_t* d_n_tiles,
    const int32_t* sorted_tok,
    const int32_t* sorted_pair,
    const float* sorted_w,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_scratch,
    float* y_lat_accum,
    int num_tokens,
    int top_k,
    int max_tiles,
    int tile_m,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream,
    const int32_t* exp_start = nullptr,
    const int32_t* exp_cnt = nullptr,
    int num_experts = 512,
    float* partial_pairs_scratch = nullptr,
    bool run_det_reduce = true);

}  // namespace basalt::models::nemochonk
