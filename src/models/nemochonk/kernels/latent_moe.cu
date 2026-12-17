// src/models/nemochonk/kernels/latent_moe.cu - Latent Shortcut MoE CUDA kernels for sm_120a / sm_121a.
//
// Implements:
//  1. NORMALIZED_SIGMOID router with score-space `router_biases` and `routed_scale = 3.16` (512 experts, top-10).
//  2. Clamped Squared-ReLU (`16 * tanh(x / 16)` -> relu -> square).
//  3. Non-gated 2-matrix MXFP4 (`block_mxfp4`: 17B/32 = 1 UE8M0 + 16 split-half nibbles) W1+ClampedReLU2 & W2+accum.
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

// Fast exact E2M1 nibble decode -> float (matches ggml kvalues_mxfp4 * 0.5).
__device__ __forceinline__ float e2m1_decode(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 0xFu];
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
        // Warp argmax reduction (tie-break by smallest expert index)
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

// Warp-cooperative dot product of one Basalt block_mxfp4 row (n_blocks * 17B) against BF16 input vector x[n_blocks*32].
// Each lane processes elements (lane & 15) and ((lane & 15) + 16) across blocks spaced by 2 (since 32 lanes = 2 blocks?
// Even simpler: 32 lanes each handle 1 element per 32-value block -> 16 low-nibble lanes + 16 high-nibble lanes!).
__device__ __forceinline__ float mxfp4_row_dot_warp(
    const uint8_t* __restrict__ row_bytes,
    const __nv_bfloat16* __restrict__ x,
    int n_blocks,
    int lane) {
    const int is_hi = lane >> 4;   // 0 for lanes 0..15, 1 for lanes 16..31
    const int j = lane & 15;       // byte index inside qs[0..15]
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_bytes + static_cast<size_t>(b) * kMxfp4BlockBytes;
        const float d = ue8m0_to_f32(blk[0]);
        const uint8_t packed = blk[1 + j];
        const uint32_t nib = is_hi ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
        const float w = e2m1_decode(nib) * d;
        const float xv = __bfloat162float(x[b * 32 + lane]);
        acc = fmaf(w, xv, acc);
    }
    return warp_reduce_sum(acc);
}

// Stage 3: W1 GEMV + fused Clamped-ReLU^2. Block = 256 threads (8 warps -> 8 output rows per block).
__device__ void mxfp4_nongated_w1_stage(
    int active_idx,
    int row_block,
    int tid,
    const uint8_t* const* __restrict__ expert_blobs,
    const int32_t* __restrict__ tok_idx,
    const __nv_bfloat16* __restrict__ h_lat,
    __nv_bfloat16* __restrict__ mid_out,
    int n_lat,
    int n_ff,
    float clamp_scale,
    float inv_clamp) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * 8 + warp;
    if (row >= n_ff) return;

    const int n_blocks = n_lat / 32;
    const size_t row_stride = static_cast<size_t>(n_blocks) * kMxfp4BlockBytes;
    const uint8_t* w1_row = expert_blobs[active_idx] + static_cast<size_t>(row) * row_stride;
    const __nv_bfloat16* x = h_lat + static_cast<size_t>(tok_idx[active_idx]) * n_lat;

    const float dot = mxfp4_row_dot_warp(w1_row, x, n_blocks, lane);
    if (lane == 0) {
        const float act = clamped_relu2_scalar(dot, clamp_scale, inv_clamp, true);
        mid_out[static_cast<size_t>(active_idx) * n_ff + row] = __float2bfloat16(act);
    }
}

// Stage 4: W2 GEMV + routed weight atomic accumulation into y_lat_accum. Block = 256 threads (8 warps -> 8 rows).
__device__ void mxfp4_nongated_w2_accum_stage(
    int active_idx,
    int row_block,
    int tid,
    const uint8_t* const* __restrict__ expert_blobs,
    size_t w2_offset,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int n_lat,
    int n_ff) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * 8 + warp;
    if (row >= n_lat) return;

    const int n_blocks = n_ff / 32;
    const size_t row_stride = static_cast<size_t>(n_blocks) * kMxfp4BlockBytes;
    const uint8_t* w2_row = expert_blobs[active_idx] + w2_offset + static_cast<size_t>(row) * row_stride;
    const __nv_bfloat16* mid = mid_in + static_cast<size_t>(active_idx) * n_ff;

    const float dot = mxfp4_row_dot_warp(w2_row, mid, n_blocks, lane);
    if (lane == 0) {
        const int tok = tok_idx[active_idx];
        atomicAdd(&y_lat_accum[static_cast<size_t>(tok) * n_lat + row], dot * weights[active_idx]);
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
    float tot = (tid < 8) ? s_sum[tid] : 0.0f;
    if (warp == 0) {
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
    mxfp4_nongated_w1_stage(
        blockIdx.y, blockIdx.x, threadIdx.x, expert_blobs, tok_idx, h_lat, mid_out, n_lat, n_ff, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(256) void mxfp4_nongated_w2_accum_kernel(
    const uint8_t* const* __restrict__ expert_blobs,
    size_t w2_offset,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int n_lat,
    int n_ff) {
    mxfp4_nongated_w2_accum_stage(
        blockIdx.y, blockIdx.x, threadIdx.x, expert_blobs, w2_offset, tok_idx, weights, mid_in, y_lat_accum, n_lat, n_ff);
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
    const dim3 grid((n_lat + 7) / 8, n_active);
    mxfp4_nongated_w2_accum_kernel<<<grid, 256, 0, stream>>>(
        expert_blobs, w2_offset, tok_idx, weights, mid_in, y_lat_accum, n_lat, n_ff);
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
