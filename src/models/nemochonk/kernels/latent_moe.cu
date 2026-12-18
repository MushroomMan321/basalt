// src/models/nemochonk/kernels/latent_moe.cu - Latent Shortcut MoE CUDA kernels for sm_120a / sm_121a.
//
// Implements:
//  1. NORMALIZED_SIGMOID router with score-space `router_biases` and `routed_scale = 3.16` (512 experts, top-10).
//  2. Clamped Squared-ReLU (`16 * tanh(x / 16)` -> relu -> square).
//  3. SMEM-cached, 2-blocks/step non-gated MXFP4 (`block_mxfp4`: 17B/32) W1+ClampedReLU2 & W2+accum
//     (both host-dispatched `expert_blobs` and zero-sync GPU-resident `*_indexed` fast paths).
//  4. Latent RMSNorm (`n_lat = 768`).
#include "models/nemochonk/kernels/latent_moe.hpp"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kRouterThreads = 256;
constexpr int kMaxExperts = 512;
constexpr int kMaxTopK = 16;
constexpr int kMxfp4BlockBytes = 17;  // 1 UE8M0 scale + 16 split-half nibble bytes per 32 values
constexpr int kMaxLatSmem = 1024;     // covers n_lat = 768
constexpr int kMaxFfSmem = 4096;      // covers n_ff = 4096

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Branchless pure-register E2M1 nibble decode -> float (zero local/const LUT memory traffic!).
__device__ __forceinline__ float e2m1_decode(uint32_t nib) {
    const uint32_t mag = nib & 7u;
    const float sign = (nib & 8u) ? -1.0f : 1.0f;
    // E2M1 magnitudes: 0->0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    const float val = (mag <= 4u) ? (0.5f * static_cast<float>(mag))
                    : ((mag == 5u) ? 3.0f : ((mag == 6u) ? 4.0f : 6.0f));
    return sign * val;
}

// Exact UE8M0 exponent byte -> FP32 scale `2^(e - 127)`.
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    const uint32_t u = static_cast<uint32_t>(e);
    const uint32_t bits = (u == 0u) ? 0x00400000u : (u << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float clamped_relu2_scalar(float x, float clamp_scale, float inv_clamp, bool round_bf16) {
    float c = clamp_scale * tanhf(x * inv_clamp);
    if (round_bf16) c = __bfloat162float(__float2bfloat16(c));
    const float r = fmaxf(0.0f, c);
    return r * r;
}

// Stage 1: NORMALIZED_SIGMOID + score-space bias Top-K router (1 block per token, 256 threads).
__device__ void latent_moe_router_topk_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_experts,
    int top_k,
    float routed_scale) {
    __shared__ float s_scores[kMaxExperts];
    __shared__ float s_keys[kMaxExperts];
    __shared__ float s_best_val[8];
    __shared__ int32_t s_best_idx[8];
    __shared__ int32_t s_chosen_id[kMaxTopK];
    __shared__ float s_chosen_score[kMaxTopK];

    const float* row = logits + static_cast<size_t>(tok) * num_experts;
    for (int e = tid; e < num_experts; e += kRouterThreads) {
        const float p = sigmoid_f(row[e]);
        const float b = (router_biases != nullptr) ? router_biases[e] : 0.0f;
        s_scores[e] = p;
        s_keys[e] = p + b;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = num_experts;
        for (int e = tid; e < num_experts; e += kRouterThreads) {
            const float kv = s_keys[e];
            if (kv > best_v || (kv == best_v && e < best_i)) {
                best_v = kv;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_best_val[warp] = best_v;
            s_best_idx[warp] = best_i;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = -INFINITY;
            int32_t gi = num_experts;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_best_val[w] > gv || (s_best_val[w] == gv && s_best_idx[w] < gi)) {
                    gv = s_best_val[w];
                    gi = s_best_idx[w];
                }
            }
            s_chosen_id[k] = gi;
            s_chosen_score[k] = (gi < num_experts) ? s_scores[gi] : 0.0f;
            if (gi < num_experts) s_keys[gi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_chosen_score[k];
        const float inv = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
        int32_t* ids_dst = topk_ids + static_cast<size_t>(tok) * top_k;
        float* w_dst = topk_weights + static_cast<size_t>(tok) * top_k;
        for (int k = 0; k < top_k; ++k) {
            ids_dst[k] = s_chosen_id[k];
            w_dst[k] = s_chosen_score[k] * inv;
        }
    }
}

// Stage 2: Clamped Squared-ReLU elementwise.
__device__ void clamped_relu2_stage(
    int64_t idx,
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ y_out,
    int64_t num_elements,
    float clamp_scale,
    float inv_clamp,
    bool round_before_sq) {
    if (idx >= num_elements) return;
    const float x = __bfloat162float(x_in[idx]);
    y_out[idx] = __float2bfloat16(clamped_relu2_scalar(x, clamp_scale, inv_clamp, round_before_sq));
}

// Ultra-fast coalesced 8-blocks/step (136 B = 34 x u32) warp dot product of one block_mxfp4 row against SMEM BF16 `sx`.
// Issues 100%-coalesced 128B __ldcs streaming transactions per warp, cutting global load instructions ~16x!
__device__ __forceinline__ float mxfp4_row_dot_smem_bf16_warp(
    const uint8_t* __restrict__ row_bytes,
    const __nv_bfloat16* __restrict__ sx,
    uint32_t* warp_w32,
    int n_blocks,
    int lane) {
    float acc = 0.0f;
    int b_base = 0;

    if ((reinterpret_cast<uintptr_t>(row_bytes) & 3u) == 0u) {
        const int sub_b = lane >> 2;        // 0..7 (8 blocks processed in parallel across 32 lanes)
        const int j0 = (lane & 3) * 4;      // 0, 4, 8, 12 inside qs[0..15]
        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(warp_w32);
        const uint8_t* my_blk = w_bytes + sub_b * kMxfp4BlockBytes;

        for (; b_base + 8 <= n_blocks; b_base += 8) {
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(row_bytes + static_cast<size_t>(b_base) * kMxfp4BlockBytes);
            warp_w32[lane] = __ldcs(src32 + lane);
            if (lane < 2) warp_w32[32 + lane] = __ldcs(src32 + 32 + lane);
            __syncwarp();

            const float d = ue8m0_to_f32(my_blk[0]);
            const __nv_bfloat16* x_lo_p = sx + (b_base + sub_b) * 32 + j0;
            const __nv_bfloat16* x_hi_p = x_lo_p + 16;

            float sub_acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t packed = my_blk[1 + j0 + k];
                const float w_lo = e2m1_decode(packed & 0xFu);
                const float w_hi = e2m1_decode((packed >> 4) & 0xFu);
                sub_acc = fmaf(w_lo, __bfloat162float(x_lo_p[k]), sub_acc);
                sub_acc = fmaf(w_hi, __bfloat162float(x_hi_p[k]), sub_acc);
            }
            acc = fmaf(sub_acc, d, acc);
            __syncwarp();
        }
    }

    // Remainder (< 8 blocks)
    const int b_half = lane >> 4;
    const int j = lane & 15;
    for (int b = b_base + b_half; b < n_blocks; b += 2) {
        const uint8_t* blk = row_bytes + static_cast<size_t>(b) * kMxfp4BlockBytes;
        const float d = ue8m0_to_f32(__ldcs(blk));
        const uint8_t packed = __ldcs(blk + 1 + j);
        const float w_lo = e2m1_decode(packed & 0xFu);
        const float w_hi = e2m1_decode((packed >> 4) & 0xFu);
        const float x_lo = __bfloat162float(sx[b * 32 + j]);
        const float x_hi = __bfloat162float(sx[b * 32 + 16 + j]);
        acc = fmaf(fmaf(w_lo, x_lo, w_hi * x_hi), d, acc);
    }
    return warp_reduce_sum(acc);
}

// Shared W1 body (used by both pointer-array and zero-sync indexed kernels).
__device__ __forceinline__ void mxfp4_w1_body(
    int active_idx,
    int row_block,
    int tid,
    const uint8_t* __restrict__ blob,
    const __nv_bfloat16* __restrict__ x_row,
    __nv_bfloat16* __restrict__ mid_out,
    int n_lat,
    int n_ff,
    float clamp_scale,
    float inv_clamp) {
    __shared__ __nv_bfloat16 sx[kMaxLatSmem];
    __shared__ uint32_t s_w32[8][34];
    for (int d = tid; d < n_lat; d += 256) {
        sx[d] = x_row[d];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * 8 + warp;
    if (row >= n_ff) return;

    const int n_blocks = n_lat / 32;
    const size_t row_stride = static_cast<size_t>(n_blocks) * kMxfp4BlockBytes;
    const uint8_t* w1_row = blob + static_cast<size_t>(row) * row_stride;

    const float dot = mxfp4_row_dot_smem_bf16_warp(w1_row, sx, s_w32[warp], n_blocks, lane);
    if (lane == 0) {
        const float act = clamped_relu2_scalar(dot, clamp_scale, inv_clamp, true);
        mid_out[static_cast<size_t>(active_idx) * n_ff + row] = __float2bfloat16(act);
    }
}

// Shared W2 body (4 warps = 128 threads -> 2x more CTAs across 188 SMs for n_lat=768!).
constexpr int kW2Warps = 4;
constexpr int kW2Threads = kW2Warps * 32;

__device__ __forceinline__ void mxfp4_w2_body(
    int active_idx,
    int row_block,
    int tid,
    const uint8_t* __restrict__ blob,
    size_t w2_offset,
    int tok,
    float weight,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int n_lat,
    int n_ff) {
    __shared__ __nv_bfloat16 smid[kMaxFfSmem];
    __shared__ uint32_t s_w32[kW2Warps][34];
    const __nv_bfloat16* mid = mid_in + static_cast<size_t>(active_idx) * n_ff;
    for (int d = tid; d < n_ff; d += kW2Threads) {
        smid[d] = mid[d];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * kW2Warps + warp;
    if (row >= n_lat) return;

    const int n_blocks = n_ff / 32;
    const size_t row_stride = static_cast<size_t>(n_blocks) * kMxfp4BlockBytes;
    const uint8_t* w2_row = blob + w2_offset + static_cast<size_t>(row) * row_stride;

    const float dot = mxfp4_row_dot_smem_bf16_warp(w2_row, smid, s_w32[warp], n_blocks, lane);
    if (lane == 0) {
        atomicAdd(&y_lat_accum[static_cast<size_t>(tok) * n_lat + row], dot * weight);
    }
}

// Stage 5: Latent RMSNorm (n_lat = 768, 1 block per token, 256 threads -> 3 elements/thread).
__device__ void latent_rmsnorm_stage(
    int tok,
    int tid,
    const float* __restrict__ y_lat_accum,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_normed,
    int n_lat,
    float eps) {
    __shared__ float s_sum[8];
    const float* src = y_lat_accum + static_cast<size_t>(tok) * n_lat;
    float ss = 0.0f;
    for (int d = tid; d < n_lat; d += 256) {
        const float x = __bfloat162float(__float2bfloat16(src[d]));
        ss = fmaf(x, x, ss);
    }
    const float wsum = warp_reduce_sum(ss);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_sum[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(n_lat) + eps);
    __nv_bfloat16* dst = y_normed + static_cast<size_t>(tok) * n_lat;
    for (int d = tid; d < n_lat; d += 256) {
        const float x = __bfloat162float(__float2bfloat16(src[d]));
        dst[d] = __float2bfloat16(x * inv_rms * norm_w[d]);
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kRouterThreads) void latent_moe_router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_experts,
    int top_k,
    float routed_scale) {
    latent_moe_router_topk_stage(
        blockIdx.x, threadIdx.x, logits, router_biases, topk_ids, topk_weights, num_experts, top_k, routed_scale);
}

extern "C" __global__ __launch_bounds__(256) void clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ y_out,
    int64_t num_elements,
    float clamp_scale,
    float inv_clamp,
    bool round_before_sq) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    clamped_relu2_stage(idx, x_in, y_out, num_elements, clamp_scale, inv_clamp, round_before_sq);
}

extern "C" __global__ __launch_bounds__(256) void mxfp4_nongated_w1_clamped_relu2_kernel(
    const uint8_t* const* __restrict__ expert_blobs,
    const int32_t* __restrict__ tok_idx,
    const __nv_bfloat16* __restrict__ h_lat,
    __nv_bfloat16* __restrict__ mid_out,
    int n_lat,
    int n_ff,
    float clamp_scale,
    float inv_clamp) {
    const int active_idx = blockIdx.y;
    const __nv_bfloat16* x_row = h_lat + static_cast<size_t>(tok_idx[active_idx]) * n_lat;
    mxfp4_w1_body(active_idx, blockIdx.x, threadIdx.x, expert_blobs[active_idx], x_row, mid_out,
                  n_lat, n_ff, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(kW2Threads) void mxfp4_nongated_w2_accum_kernel(
    const uint8_t* const* __restrict__ expert_blobs,
    size_t w2_offset,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int n_lat,
    int n_ff) {
    const int active_idx = blockIdx.y;
    mxfp4_w2_body(active_idx, blockIdx.x, threadIdx.x, expert_blobs[active_idx], w2_offset,
                  tok_idx[active_idx], weights[active_idx], mid_in, y_lat_accum, n_lat, n_ff);
}

extern "C" __global__ __launch_bounds__(256) void mxfp4_nongated_w1_indexed_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ h_lat,
    __nv_bfloat16* __restrict__ mid_out,
    int top_k,
    int n_lat,
    int n_ff,
    float clamp_scale,
    float inv_clamp) {
    const int active_idx = blockIdx.y;
    const int tok = active_idx / top_k;
    const int32_t eid = topk_ids[active_idx];
    const __nv_bfloat16* x_row = h_lat + static_cast<size_t>(tok) * n_lat;
    mxfp4_w1_body(active_idx, blockIdx.x, threadIdx.x, layer_expert_table[eid], x_row, mid_out,
                  n_lat, n_ff, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(kW2Threads) void mxfp4_nongated_w2_indexed_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    size_t w2_offset,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int top_k,
    int n_lat,
    int n_ff) {
    const int active_idx = blockIdx.y;
    const int tok = active_idx / top_k;
    const int32_t eid = topk_ids[active_idx];
    mxfp4_w2_body(active_idx, blockIdx.x, threadIdx.x, layer_expert_table[eid], w2_offset,
                  tok, topk_weights[active_idx], mid_in, y_lat_accum, n_lat, n_ff);
}

extern "C" __global__ __launch_bounds__(256) void latent_rmsnorm_kernel(
    const float* __restrict__ y_lat_accum,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_normed,
    int n_lat,
    float eps) {
    latent_rmsnorm_stage(blockIdx.x, threadIdx.x, y_lat_accum, norm_w, y_normed, n_lat, eps);
}

void launch_latent_moe_router_topk(
    const float* logits,
    const float* router_biases,
    int32_t* topk_ids,
    float* topk_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float routed_scale,
    cudaStream_t stream) {
    if (num_tokens <= 0 || num_experts <= 0 || top_k <= 0) return;
    latent_moe_router_topk_kernel<<<num_tokens, kRouterThreads, 0, stream>>>(
        logits, router_biases, topk_ids, topk_weights, num_experts, top_k, routed_scale);
}

void launch_clamped_relu2(
    const __nv_bfloat16* x_in,
    __nv_bfloat16* y_out,
    int64_t num_elements,
    float clamp_scale,
    bool round_before_sq,
    cudaStream_t stream) {
    if (num_elements <= 0) return;
    const int grid = static_cast<int>((num_elements + 255) / 256);
    clamped_relu2_kernel<<<grid, 256, 0, stream>>>(
        x_in, y_out, num_elements, clamp_scale, 1.0f / clamp_scale, round_before_sq);
}

void launch_mxfp4_nongated_w1_clamped_relu2(
    const uint8_t* const* expert_blobs,
    const int32_t* tok_idx,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_out,
    int n_active,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream) {
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_ff + 7) / 8, n_active);
    mxfp4_nongated_w1_clamped_relu2_kernel<<<grid, 256, 0, stream>>>(
        expert_blobs, tok_idx, h_lat, mid_out, n_lat, n_ff, clamp_scale, 1.0f / clamp_scale);
}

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
    cudaStream_t stream) {
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_lat + kW2Warps - 1) / kW2Warps, n_active);
    mxfp4_nongated_w2_accum_kernel<<<grid, kW2Threads, 0, stream>>>(
        expert_blobs, w2_offset, tok_idx, weights, mid_in, y_lat_accum, n_lat, n_ff);
}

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
    cudaStream_t stream) {
    const int n_active = num_tokens * top_k;
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_ff + 7) / 8, n_active);
    mxfp4_nongated_w1_indexed_kernel<<<grid, 256, 0, stream>>>(
        layer_expert_table, topk_ids, h_lat, mid_out, top_k, n_lat, n_ff, clamp_scale, 1.0f / clamp_scale);
}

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
    cudaStream_t stream) {
    const int n_active = num_tokens * top_k;
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_lat + kW2Warps - 1) / kW2Warps, n_active);
    mxfp4_nongated_w2_indexed_kernel<<<grid, kW2Threads, 0, stream>>>(
        layer_expert_table, w2_offset, topk_ids, topk_weights, mid_in, y_lat_accum, top_k, n_lat, n_ff);
}

void launch_latent_rmsnorm(
    const float* y_lat_accum,
    const float* norm_w,
    __nv_bfloat16* y_normed,
    int num_tokens,
    int n_lat,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || n_lat <= 0) return;
    latent_rmsnorm_kernel<<<num_tokens, 256, 0, stream>>>(y_lat_accum, norm_w, y_normed, n_lat, eps);
}

}  // namespace basalt::models::nemochonk
