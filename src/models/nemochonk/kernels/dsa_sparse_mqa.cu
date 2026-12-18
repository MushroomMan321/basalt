// src/models/nemochonk/kernels/dsa_sparse_mqa.cu - DSA FP8 Lightning Indexer + 132B K cache + 528B FP8 KV + d=256 NoPE MQA.
#include "models/nemochonk/kernels/dsa_sparse_mqa.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxCacheBytes = 132;
constexpr int kMqaHeads = 16;
constexpr int kMqaDim = 256;
constexpr int kKvCacheBytes = 528;
constexpr float kIdxWeightsScale = 0.04419417382415922f;  // 128^-0.5 * 4^-0.5 = 1 / (16 * sqrt(2))
constexpr float kMqaScale = 0.0625f;                      // 256^-0.5

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

// Upward power-of-2 FP32 scale matching indexer.py:_ue8m0_scale_from_amax and sparse_mqa_fp8_cache.py:55-60.
__device__ __forceinline__ void pow2_fp8_scale(float amax, float amax_floor, float& scale_out, float& inv_scale_out) {
    const float a = fmaxf(amax, amax_floor);
    const float raw = a * (1.0f / 448.0f);
    const uint32_t bits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
    scale_out = __uint_as_float(bits);
    inv_scale_out = (scale_out == 0.0f) ? 0.0f : (1.0f / scale_out);
}

__device__ __forceinline__ uint8_t f32_to_e4m3_clamped(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    const __nv_fp8_e4m3 q(x);
    return static_cast<uint8_t>(q.__x);
}

__device__ __forceinline__ float e4m3_u8_to_f32(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return static_cast<float>(q);
}

// Stage 1: Indexer Q FP8 quant + weight scaling + K LayerNorm(eps=1e-6) + 132B K cache write.
// 1 block per token, 160 threads (5 warps): warps 0..3 handle Q heads 0..3 (32 threads x 4 elems = 128),
// warp 4 handles K LayerNorm + 132B cache write (32 threads x 4 elems = 128).
__device__ void dsa_indexer_prep_cache_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ q_idx_fp8,
    float* __restrict__ w_eff_out,
    uint8_t* __restrict__ idx_k_cache_132,
    float k_norm_eps,
    float amax_floor) {
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (warp < kIdxHeads) {
        const __nv_bfloat16* qh = q_idx + (static_cast<size_t>(tok) * kIdxHeads + warp) * kIdxDim;
        float v[4];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __bfloat162float(qh[lane + i * 32]);
            amax = fmaxf(amax, fabsf(v[i]));
        }
        amax = warp_reduce_max(amax);
        float sc = 0.0f, inv_sc = 0.0f;
        pow2_fp8_scale(amax, amax_floor, sc, inv_sc);

        uint8_t* dst = q_idx_fp8 + (static_cast<size_t>(tok) * kIdxHeads + warp) * kIdxDim;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dst[lane + i * 32] = f32_to_e4m3_clamped(v[i] * inv_sc);
        }
        if (lane == 0) {
            const float w = __bfloat162float(w_idx[static_cast<size_t>(tok) * kIdxHeads + warp]);
            w_eff_out[static_cast<size_t>(tok) * kIdxHeads + warp] = w * sc * kIdxWeightsScale;
        }
    } else if (warp == kIdxHeads) {
        const int32_t slot = slot_mapping[tok];
        if (slot < 0) return;
        const __nv_bfloat16* ks = k_idx + static_cast<size_t>(tok) * kIdxDim;
        float v[4];
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __bfloat162float(ks[lane + i * 32]);
            sum += v[i];
        }
        const float mean = warp_reduce_sum(sum) * (1.0f / static_cast<float>(kIdxDim));
        float var_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float diff = v[i] - mean;
            v[i] = diff;
            var_sum = fmaf(diff, diff, var_sum);
        }
        const float inv_std = rsqrtf(warp_reduce_sum(var_sum) * (1.0f / static_cast<float>(kIdxDim)) + k_norm_eps);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane + i * 32;
            const float normed = __bfloat162float(__float2bfloat16(v[i] * inv_std * k_norm_w[d] + k_norm_b[d]));
            v[i] = normed;
            amax = fmaxf(amax, fabsf(normed));
        }
        amax = warp_reduce_max(amax);
        float sc = 0.0f, inv_sc = 0.0f;
        pow2_fp8_scale(amax, amax_floor, sc, inv_sc);

        uint8_t* row = idx_k_cache_132 + static_cast<size_t>(slot) * kIdxCacheBytes;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            row[lane + i * 32] = f32_to_e4m3_clamped(v[i] * inv_sc);
        }
        if (lane == 0) {
            *reinterpret_cast<float*>(row + kIdxDim) = sc;
        }
    }
}

// Stage 2: 528B FP8 MQA KV cache writer (1 block per token, 128 threads = 4 warps = 2 groups K + 2 groups V).
__device__ void dsa_kv_write_528_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ kv_cache_528) {
    const int32_t slot = slot_mapping[tok];
    if (slot < 0) return;

    const int warp = tid >> 5;  // 0: K[0..127], 1: K[128..255], 2: V[0..127], 3: V[128..255]
    const int lane = tid & 31;
    const int part = warp >> 1;
    const int grp = warp & 1;

    const __nv_bfloat16* src = ((part == 0) ? k_mqa : v_mqa) + static_cast<size_t>(tok) * kMqaDim + grp * 128;
    float v[4];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __bfloat162float(src[lane + i * 32]);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = warp_reduce_max(amax);
    float sc = 0.0f, inv_sc = 0.0f;
    pow2_fp8_scale(amax, 0.0f, sc, inv_sc);

    uint8_t* row = kv_cache_528 + static_cast<size_t>(slot) * kKvCacheBytes;
    uint8_t* dst = row + part * kMqaDim + grp * 128;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[lane + i * 32] = f32_to_e4m3_clamped(v[i] * inv_sc);
    }
    if (lane == 0) {
        float* scales = reinterpret_cast<float*>(row + 2 * kMqaDim);
        scales[warp] = sc;
    }
}

// Stage 3: 4-head ReLU indexer scoring. Grid = (ceil(max_seq_len / 4), num_tokens), Block = 128 (4 warps, 1 warp/key).
__device__ void dsa_indexer_score_stage(
    int tok,
    int key_block,
    int tid,
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache_132,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int max_seq_len) {
    __shared__ float sq[kIdxHeads][kIdxDim];
    __shared__ float sw[kIdxHeads];

    // Load 4x128 Q FP8 once per block into shared float array (2 KB SMEM).
    const uint8_t* q_base = q_idx_fp8 + static_cast<size_t>(tok) * (kIdxHeads * kIdxDim);
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        sq[h][tid] = e4m3_u8_to_f32(q_base[h * kIdxDim + tid]);
    }
    if (tid < kIdxHeads) {
        sw[tid] = w_eff[static_cast<size_t>(tok) * kIdxHeads + tid];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j = key_block * 4 + warp;
    if (j >= max_seq_len) return;

    const int seq_len = seq_lens[tok];
    if (j >= seq_len) {
        if (lane == 0) scores_out[static_cast<size_t>(tok) * max_seq_len + j] = -INFINITY;
        return;
    }

    const uint8_t* k_row = idx_k_cache_132 + static_cast<size_t>(j) * kIdxCacheBytes;
    float k_reg[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        k_reg[i] = e4m3_u8_to_f32(k_row[lane + i * 32]);
    }

    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(sq[h][lane + i * 32], k_reg[i], dot);
        }
        dot = warp_reduce_sum(dot);
        if (dot > 0.0f) {
            total = fmaf(sw[h], dot, total);
        }
    }
    if (lane == 0) {
        const float k_scale = *reinterpret_cast<const float*>(k_row + kIdxDim);
        scores_out[static_cast<size_t>(tok) * max_seq_len + j] = total * k_scale;
    }
}

// Stage 4: Top-K index selection per query token (1 block per token, 256 threads).
// Fast path when seq_len <= topk: direct causal iota [0..seq_len-1] + -1 pad.
// General path (seq_len > topk): histogram threshold pass over IEEE-754 ordered float bits -> exact top-K indices.
__device__ void dsa_indexer_topk_stage(
    int tok,
    int tid,
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ topk_indices,
    int max_seq_len,
    int topk) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_prefix_val;

    const int seq_len = seq_lens[tok];
    int32_t* dst = topk_indices + static_cast<size_t>(tok) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < topk; i += 256) {
            dst[i] = (i < seq_len) ? i : -1;
        }
        return;
    }

    const float* row = scores_in + static_cast<size_t>(tok) * max_seq_len;

    // Radix select (4 passes of 8-bit buckets from MSB to LSB) on monotonic uint32 float key.
    auto to_ordered = [](float x) -> uint32_t {
        if (x == 0.0f) x = 0.0f;  // normalize -0.0f to +0.0f
        const uint32_t u = __float_as_uint(x);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    if (tid == 0) s_prefix_val = 0u;
    uint32_t remaining = static_cast<uint32_t>(topk);
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix_mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const uint32_t target_prefix = s_prefix_val;
        for (int j = tid; j < seq_len; j += 256) {
            const uint32_t key = to_ordered(row[j]);
            if ((key & prefix_mask) == target_prefix) {
                const uint32_t b = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[b], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = s_hist[b];
                if (acc + c >= remaining) {
                    chosen = static_cast<uint32_t>(b);
                    remaining -= acc;
                    break;
                }
                acc += c;
            }
            s_prefix_val = target_prefix | (chosen << shift);
            s_count = remaining;
        }
        __syncthreads();
        remaining = s_count;
    }

    const uint32_t threshold = s_prefix_val;
    if (tid == 0) s_count = 0u;
    __syncthreads();

    // Pass 1: emit all strictly greater than threshold
    for (int j = tid; j < seq_len; j += 256) {
        if (to_ordered(row[j]) > threshold) {
            const uint32_t pos = atomicAdd(&s_count, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
    __syncthreads();

    // Pass 2: fill ties equal to threshold up to exact topk
    for (int j = tid; j < seq_len; j += 256) {
        if (to_ordered(row[j]) == threshold) {
            const uint32_t pos = atomicAdd(&s_count, 1u);
            if (pos < static_cast<uint32_t>(topk)) dst[pos] = j;
        }
    }
}

// Stage 5: FlashDecoding Sparse NoPE MQA attention (d=256, 16Q/1KV, 528B FP8 KV cache).
// 1 block per (tok, head), 512 threads (16 warps): each warp processes independent KV slots using
// 128B-coalesced uint32_t + hardware __nv_fp8x4_e4m3 loads with ZERO __syncthreads() inside the KV loop,
// followed by a single SMEM online-softmax merge across the 16 warps.
constexpr int kAttnWarps = 16;
constexpr int kAttnThreads = kAttnWarps * 32;  // 512

__device__ __forceinline__ float4 e4m3x4_to_f4(uint32_t packed) {
    __nv_fp8x4_e4m3 q;
    q.__x = packed;
    return static_cast<float4>(q);
}

__device__ void dsa_sparse_mqa_attn_stage(
    int tok,
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk) {
    __shared__ float s_m[kAttnWarps];
    __shared__ float s_l[kAttnWarps];
    __shared__ float s_acc[kAttnWarps][kMqaDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * 4;        // [0..127] (group 0)
    const int c1 = 128 + lane * 4;  // [128..255] (group 1)

    const __nv_bfloat16* q_row = q_mqa + (static_cast<size_t>(tok) * kMqaHeads + head) * kMqaDim;
    float q0 = __bfloat162float(q_row[c0 + 0]) * kMqaScale;
    float q1 = __bfloat162float(q_row[c0 + 1]) * kMqaScale;
    float q2 = __bfloat162float(q_row[c0 + 2]) * kMqaScale;
    float q3 = __bfloat162float(q_row[c0 + 3]) * kMqaScale;
    float q4 = __bfloat162float(q_row[c1 + 0]) * kMqaScale;
    float q5 = __bfloat162float(q_row[c1 + 1]) * kMqaScale;
    float q6 = __bfloat162float(q_row[c1 + 2]) * kMqaScale;
    float q7 = __bfloat162float(q_row[c1 + 3]) * kMqaScale;

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    for (int i = warp; i < topk; i += kAttnWarps) {
        const int32_t slot = sel[i];
        if (slot < 0) break;

        const uint8_t* row = kv_cache_528 + static_cast<size_t>(slot) * kKvCacheBytes;
        const float* scales = reinterpret_cast<const float*>(row + 2 * kMqaDim);
        const float sk0 = __ldg(scales + 0);
        const float sk1 = __ldg(scales + 1);
        const float sv0 = __ldg(scales + 2);
        const float sv1 = __ldg(scales + 3);

        const float4 kf0 = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(row + c0)));
        const float4 kf1 = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(row + c1)));
        const float4 vf0 = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(row + kMqaDim + c0)));
        const float4 vf1 = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(row + kMqaDim + c1)));

        float dot = (q0 * kf0.x + q1 * kf0.y + q2 * kf0.z + q3 * kf0.w) * sk0 +
                    (q4 * kf1.x + q5 * kf1.y + q6 * kf1.z + q7 * kf1.w) * sk1;
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
        const float bv0 = beta * sv0;
        const float bv1 = beta * sv1;

        a0 = fmaf(a0, alpha, bv0 * vf0.x);
        a1 = fmaf(a1, alpha, bv0 * vf0.y);
        a2 = fmaf(a2, alpha, bv0 * vf0.z);
        a3 = fmaf(a3, alpha, bv0 * vf0.w);
        a4 = fmaf(a4, alpha, bv1 * vf1.x);
        a5 = fmaf(a5, alpha, bv1 * vf1.y);
        a6 = fmaf(a6, alpha, bv1 * vf1.z);
        a7 = fmaf(a7, alpha, bv1 * vf1.w);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    s_acc[warp][c0 + 0] = a0;
    s_acc[warp][c0 + 1] = a1;
    s_acc[warp][c0 + 2] = a2;
    s_acc[warp][c0 + 3] = a3;
    s_acc[warp][c1 + 0] = a4;
    s_acc[warp][c1 + 1] = a5;
    s_acc[warp][c1 + 2] = a6;
    s_acc[warp][c1 + 3] = a7;
    __syncthreads();

    if (tid < kMqaDim) {
        float gm = -INFINITY;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            gm = fmaxf(gm, s_m[w]);
        }
        float gl = 0.0f;
        float ga = 0.0f;
#pragma unroll
        for (int w = 0; w < kAttnWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = expf(s_m[w] - gm);
                gl = fmaf(s_l[w], fac, gl);
                ga = fmaf(s_acc[w][tid], fac, ga);
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        out[(static_cast<size_t>(tok) * kMqaHeads + head) * kMqaDim + tid] = __float2bfloat16(ga * inv_l);
    }
}

// Stage 5b: 8-way Split-K FlashDecoding (8 warps = 256 threads per split CTA; 128 CTAs at T=1, 512 at T=4).
constexpr int kSplitWarps = 8;
constexpr int kSplitThreads = kSplitWarps * 32;

__device__ void dsa_sparse_mqa_splitk_stage(
    int tok,
    int head,
    int split,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk) {
    __shared__ float s_m[kSplitWarps];
    __shared__ float s_l[kSplitWarps];
    __shared__ float s_acc[kSplitWarps][kMqaDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * 4;
    const int c1 = 128 + lane * 4;

    const __nv_bfloat16* q_ptr = q_mqa + (static_cast<size_t>(tok) * kMqaHeads + head) * kMqaDim;
    const float q0 = __bfloat162float(q_ptr[c0 + 0]) * kMqaScale;
    const float q1 = __bfloat162float(q_ptr[c0 + 1]) * kMqaScale;
    const float q2 = __bfloat162float(q_ptr[c0 + 2]) * kMqaScale;
    const float q3 = __bfloat162float(q_ptr[c0 + 3]) * kMqaScale;
    const float q4 = __bfloat162float(q_ptr[c1 + 0]) * kMqaScale;
    const float q5 = __bfloat162float(q_ptr[c1 + 1]) * kMqaScale;
    const float q6 = __bfloat162float(q_ptr[c1 + 2]) * kMqaScale;
    const float q7 = __bfloat162float(q_ptr[c1 + 3]) * kMqaScale;

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    const int stride = kDsaSplitK * kSplitWarps;
    for (int i = split * kSplitWarps + warp; i < topk; i += stride) {
        const int32_t slot = sel[i];
        if (slot < 0) break;

        const uint8_t* row = kv_cache_528 + static_cast<size_t>(slot) * kKvCacheBytes;
        const float* scales = reinterpret_cast<const float*>(row + 2 * kMqaDim);
        const float sk0 = __ldg(scales + 0);
        const float sk1 = __ldg(scales + 1);
        const float sv0 = __ldg(scales + 2);
        const float sv1 = __ldg(scales + 3);

        const float4 kf0 = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(row + c0)));
        const float4 kf1 = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(row + c1)));
        const float4 vf0 = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(row + kMqaDim + c0)));
        const float4 vf1 = e4m3x4_to_f4(__ldcs(reinterpret_cast<const uint32_t*>(row + kMqaDim + c1)));

        const float dot = (q0 * kf0.x + q1 * kf0.y + q2 * kf0.z + q3 * kf0.w) * sk0 +
                          (q4 * kf1.x + q5 * kf1.y + q6 * kf1.z + q7 * kf1.w) * sk1;
        const float score = warp_reduce_sum(dot);

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
        const float bv0 = beta * sv0;
        const float bv1 = beta * sv1;

        a0 = fmaf(a0, alpha, bv0 * vf0.x);
        a1 = fmaf(a1, alpha, bv0 * vf0.y);
        a2 = fmaf(a2, alpha, bv0 * vf0.z);
        a3 = fmaf(a3, alpha, bv0 * vf0.w);
        a4 = fmaf(a4, alpha, bv1 * vf1.x);
        a5 = fmaf(a5, alpha, bv1 * vf1.y);
        a6 = fmaf(a6, alpha, bv1 * vf1.z);
        a7 = fmaf(a7, alpha, bv1 * vf1.w);
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    s_acc[warp][c0 + 0] = a0;
    s_acc[warp][c0 + 1] = a1;
    s_acc[warp][c0 + 2] = a2;
    s_acc[warp][c0 + 3] = a3;
    s_acc[warp][c1 + 0] = a4;
    s_acc[warp][c1 + 1] = a5;
    s_acc[warp][c1 + 2] = a6;
    s_acc[warp][c1 + 3] = a7;
    __syncthreads();

    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < kSplitWarps; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f;
    float ga = 0.0f;
#pragma unroll
    for (int w = 0; w < kSplitWarps; ++w) {
        if (s_l[w] > 0.0f) {
            const float fac = expf(s_m[w] - gm);
            gl = fmaf(s_l[w], fac, gl);
            ga = fmaf(s_acc[w][tid], fac, ga);
        }
    }
    float* dst = split_buf + ((static_cast<size_t>(tok) * kMqaHeads + head) * kDsaSplitK + split) * kDsaSplitRowFloats;
    dst[tid] = ga;
    if (tid == 0) {
        dst[kMqaDim] = gm;
        dst[kMqaDim + 1] = gl;
    }
}

__device__ void dsa_sparse_mqa_reduce_stage(
    int tok,
    int head,
    int tid,
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out) {
    const float* base = split_buf + (static_cast<size_t>(tok) * kMqaHeads + head) * kDsaSplitK * kDsaSplitRowFloats;
    float gm = -INFINITY;
#pragma unroll
    for (int s = 0; s < kDsaSplitK; ++s) {
        gm = fmaxf(gm, base[s * kDsaSplitRowFloats + kMqaDim]);
    }
    float gl = 0.0f;
    float ga = 0.0f;
#pragma unroll
    for (int s = 0; s < kDsaSplitK; ++s) {
        const float* row = base + s * kDsaSplitRowFloats;
        const float sl = row[kMqaDim + 1];
        if (sl > 0.0f) {
            const float fac = expf(row[kMqaDim] - gm);
            gl = fmaf(sl, fac, gl);
            ga = fmaf(row[tid], fac, ga);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out[(static_cast<size_t>(tok) * kMqaHeads + head) * kMqaDim + tid] = __float2bfloat16(ga * inv_l);
}

}  // namespace

extern "C" __global__ __launch_bounds__(160) void dsa_indexer_prep_cache_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ q_idx_fp8,
    float* __restrict__ w_eff_out,
    uint8_t* __restrict__ idx_k_cache_132,
    float k_norm_eps,
    float amax_floor) {
    dsa_indexer_prep_cache_stage(
        blockIdx.x, threadIdx.x, q_idx, k_idx, w_idx, k_norm_w, k_norm_b,
        slot_mapping, q_idx_fp8, w_eff_out, idx_k_cache_132, k_norm_eps, amax_floor);
}

extern "C" __global__ __launch_bounds__(128) void dsa_kv_write_528_kernel(
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ kv_cache_528) {
    dsa_kv_write_528_stage(blockIdx.x, threadIdx.x, k_mqa, v_mqa, slot_mapping, kv_cache_528);
}

extern "C" __global__ __launch_bounds__(128) void dsa_indexer_score_kernel(
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache_132,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int max_seq_len) {
    dsa_indexer_score_stage(
        blockIdx.y, blockIdx.x, threadIdx.x, q_idx_fp8, w_eff, idx_k_cache_132, seq_lens, scores_out, max_seq_len);
}

extern "C" __global__ __launch_bounds__(256) void dsa_indexer_topk_kernel(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ topk_indices,
    int max_seq_len,
    int topk) {
    dsa_indexer_topk_stage(blockIdx.x, threadIdx.x, scores_in, seq_lens, topk_indices, max_seq_len, topk);
}

extern "C" __global__ __launch_bounds__(kAttnThreads) void dsa_sparse_mqa_attn_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk) {
    dsa_sparse_mqa_attn_stage(blockIdx.y, blockIdx.x, threadIdx.x, q_mqa, kv_cache_528, topk_indices, out, topk);
}

extern "C" __global__ __launch_bounds__(kSplitThreads) void dsa_sparse_mqa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk) {
    dsa_sparse_mqa_splitk_stage(blockIdx.z, blockIdx.x, blockIdx.y, threadIdx.x, q_mqa, kv_cache_528, topk_indices, split_buf, topk);
}

extern "C" __global__ __launch_bounds__(256) void dsa_sparse_mqa_reduce_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out) {
    dsa_sparse_mqa_reduce_stage(blockIdx.y, blockIdx.x, threadIdx.x, split_buf, out);
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    dsa_indexer_prep_cache_kernel<<<num_tokens, 160, 0, stream>>>(
        q_idx, k_idx, w_idx, k_norm_w, k_norm_b, slot_mapping,
        q_idx_fp8, w_eff_out, idx_k_cache_132, k_norm_eps, amax_floor);
}

void launch_dsa_kv_write_528(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    uint8_t* kv_cache_528,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    dsa_kv_write_528_kernel<<<num_tokens, 128, 0, stream>>>(k_mqa, v_mqa, slot_mapping, kv_cache_528);
}

void launch_dsa_indexer_score(
    const uint8_t* q_idx_fp8,
    const float* w_eff,
    const uint8_t* idx_k_cache_132,
    const int32_t* seq_lens,
    float* scores_out,
    int num_tokens,
    int max_seq_len,
    cudaStream_t stream) {
    if (num_tokens <= 0 || max_seq_len <= 0) return;
    const dim3 grid((max_seq_len + 3) / 4, num_tokens);
    dsa_indexer_score_kernel<<<grid, 128, 0, stream>>>(
        q_idx_fp8, w_eff, idx_k_cache_132, seq_lens, scores_out, max_seq_len);
}

void launch_dsa_indexer_topk(
    const float* scores_in,
    const int32_t* seq_lens,
    int32_t* topk_indices,
    int num_tokens,
    int max_seq_len,
    int topk,
    cudaStream_t stream) {
    if (num_tokens <= 0 || topk <= 0) return;
    dsa_indexer_topk_kernel<<<num_tokens, 256, 0, stream>>>(scores_in, seq_lens, topk_indices, max_seq_len, topk);
}

void launch_dsa_sparse_mqa_attn(
    const __nv_bfloat16* q_mqa,
    const uint8_t* kv_cache_528,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch) {
    if (num_tokens <= 0 || topk <= 0) return;
    if (split_scratch != nullptr && topk >= 256) {
        const dim3 grid_split(kMqaHeads, kDsaSplitK, num_tokens);
        dsa_sparse_mqa_splitk_kernel<<<grid_split, kSplitThreads, 0, stream>>>(
            q_mqa, kv_cache_528, topk_indices, split_scratch, topk);
        const dim3 grid_red(kMqaHeads, num_tokens);
        dsa_sparse_mqa_reduce_kernel<<<grid_red, 256, 0, stream>>>(split_scratch, out);
        return;
    }
    const dim3 grid(kMqaHeads, num_tokens);
    dsa_sparse_mqa_attn_kernel<<<grid, kAttnThreads, 0, stream>>>(q_mqa, kv_cache_528, topk_indices, out, topk);
}

}  // namespace basalt::models::nemochonk
