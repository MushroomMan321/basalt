// src/models/nemochonk/kernels/nemochonk_ops.cu - Auxiliary NemoChonk GPU ops (sm_120a / sm_121a, 0 spills).
#include "models/nemochonk/kernels/nemochonk_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMqaHeads = 16;
constexpr int kMqaDim = 256;
constexpr float kMqaScale = 0.0625f;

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

__device__ __forceinline__ float block_reduce_sum(float v, float* smem, int tid) {
    v = warp_reduce_sum(v);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ void embed_tile_wide_stage(
    int tok,
    int tid,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    __nv_bfloat16* __restrict__ wide_streams,
    int hidden_size,
    int num_streams) {
    const int32_t id = token_ids[tok];
    const __nv_bfloat16* src = emb_table + static_cast<size_t>(id) * hidden_size;
    __nv_bfloat16* dst = wide_streams + static_cast<size_t>(tok) * (num_streams * hidden_size);
    for (int d = tid; d < hidden_size; d += kThreads) {
        const __nv_bfloat16 v = src[d];
        for (int s = 0; s < num_streams; ++s) {
            dst[static_cast<size_t>(s) * hidden_size + d] = v;
        }
    }
}

__device__ void layernorm_bf16_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_out,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const __nv_bfloat16* src = x_in + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst = y_out + static_cast<size_t>(tok) * hidden_size;

    float sum = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        sum += __bfloat162float(src[d]);
    }
    const float mean = block_reduce_sum(sum, smem, tid) / static_cast<float>(hidden_size);

    float var_sum = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float diff = __bfloat162float(src[d]) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(block_reduce_sum(var_sum, smem, tid) / static_cast<float>(hidden_size) + eps);

    for (int d = tid; d < hidden_size; d += kThreads) {
        const float v = (__bfloat162float(src[d]) - mean) * inv_std * weight[d] + bias[d];
        dst[d] = __float2bfloat16(v);
    }
}

__device__ void rmsnorm_bf16_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ y_out,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const __nv_bfloat16* src = x_in + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst = y_out + static_cast<size_t>(tok) * hidden_size;

    float ss = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem, tid) / static_cast<float>(hidden_size) + eps);
    for (int d = tid; d < hidden_size; d += kThreads) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv_rms * weight[d]);
    }
}

__device__ void mtp_megatron_concat_norm_stage(
    int tok,
    int tid,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    const __nv_bfloat16* __restrict__ h_prev,
    const float* __restrict__ norm_e_w,
    const float* __restrict__ norm_h_w,
    __nv_bfloat16* __restrict__ out_2d,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const __nv_bfloat16* esrc = emb_table + static_cast<size_t>(token_ids[tok]) * hidden_size;
    const __nv_bfloat16* hsrc = h_prev + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst = out_2d + static_cast<size_t>(tok) * (2 * hidden_size);

    float ss_e = 0.0f;
    float ss_h = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float ev = __bfloat162float(esrc[d]);
        const float hv = __bfloat162float(hsrc[d]);
        ss_e = fmaf(ev, ev, ss_e);
        ss_h = fmaf(hv, hv, ss_h);
    }
    const float inv_e = rsqrtf(block_reduce_sum(ss_e, smem, tid) / static_cast<float>(hidden_size) + eps);
    const float inv_h = rsqrtf(block_reduce_sum(ss_h, smem, tid) / static_cast<float>(hidden_size) + eps);
    for (int d = tid; d < hidden_size; d += kThreads) {
        dst[d] = __float2bfloat16(__bfloat162float(esrc[d]) * inv_e * norm_e_w[d]);
        dst[hidden_size + d] = __float2bfloat16(__bfloat162float(hsrc[d]) * inv_h * norm_h_w[d]);
    }
}

__device__ void bf16_to_q8_0_rows_stage(
    int64_t row,
    int blk_group,
    int tid,
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_q8_0,
    int n_cols) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_cols / 32;
    const int b = blk_group * kWarps + warp;
    if (b >= nb) return;

    const float v = __bfloat162float(w_bf16[row * n_cols + b * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));

    uint8_t* dst = w_q8_0 + (row * nb + b) * 34;
    if (lane == 0) {
        const __half dh = __float2half(d);
        *reinterpret_cast<uint16_t*>(dst) = *reinterpret_cast<const uint16_t*>(&dh);
    }
    dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
}

constexpr int kMtpAttnWarps = 16;
constexpr int kMtpAttnThreads = kMtpAttnWarps * 32;  // 512
constexpr int kMtpSplitK = 8;
constexpr int kMtpSplitWarps = 8;
constexpr int kMtpSplitThreads = kMtpSplitWarps * 32;  // 256
constexpr int kMtpSplitRowFloats = kMqaDim + 2;

__device__ void dsa_sparse_mqa_attn_bf16_splitk_stage(
    int tok,
    int head,
    int split,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk) {
    __shared__ float s_m[kMtpSplitWarps];
    __shared__ float s_l[kMtpSplitWarps];
    __shared__ float s_acc[kMtpSplitWarps][kMqaDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = lane * 8;  // 32 lanes x 8 BF16 (uint4) = 256!

    const __nv_bfloat16* q_row = q_mqa + (static_cast<size_t>(tok) * kMqaHeads + head) * kMqaDim;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_row + c);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.y));
    const float2 q45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.z));
    const float2 q67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.w));
    const float q0 = q01.x * kMqaScale, q1 = q01.y * kMqaScale;
    const float q2 = q23.x * kMqaScale, q3 = q23.y * kMqaScale;
    const float q4 = q45.x * kMqaScale, q5 = q45.y * kMqaScale;
    const float q6 = q67.x * kMqaScale, q7 = q67.y * kMqaScale;

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    const int stride = kMtpSplitK * kMtpSplitWarps;
    for (int i = split * kMtpSplitWarps + warp; i < topk; i += stride) {
        const int32_t slot = sel[i];
        if (slot < 0) break;
        const __nv_bfloat16* row = kv_cache_bf16 + static_cast<size_t>(slot) * (2 * kMqaDim);
        const uint4 k_raw = __ldcs(reinterpret_cast<const uint4*>(row + c));
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.y));
        const float2 k45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.z));
        const float2 k67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.w));

        float dot = q0 * k01.x + q1 * k01.y;
        dot = fmaf(q2, k23.x, fmaf(q3, k23.y, dot));
        dot = fmaf(q4, k45.x, fmaf(q5, k45.y, dot));
        dot = fmaf(q6, k67.x, fmaf(q7, k67.y, dot));
        const float score = warp_reduce_sum(dot);

        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
            const uint4 v_raw = __ldcs(reinterpret_cast<const uint4*>(row + kMqaDim + c));
            const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
            const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
            const float2 v45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.z));
            const float2 v67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.w));
            a0 = fmaf(a0, alpha, v01.x); a1 = fmaf(a1, alpha, v01.y);
            a2 = fmaf(a2, alpha, v23.x); a3 = fmaf(a3, alpha, v23.y);
            a4 = fmaf(a4, alpha, v45.x); a5 = fmaf(a5, alpha, v45.y);
            a6 = fmaf(a6, alpha, v67.x); a7 = fmaf(a7, alpha, v67.y);
            l_sum = fmaf(l_sum, alpha, 1.0f);
            m_max = score;
        } else if (score > m_max - 18.0f) {
            const float beta = __expf(score - m_max);
            const uint4 v_raw = __ldcs(reinterpret_cast<const uint4*>(row + kMqaDim + c));
            const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
            const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
            const float2 v45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.z));
            const float2 v67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.w));
            a0 = fmaf(beta, v01.x, a0); a1 = fmaf(beta, v01.y, a1);
            a2 = fmaf(beta, v23.x, a2); a3 = fmaf(beta, v23.y, a3);
            a4 = fmaf(beta, v45.x, a4); a5 = fmaf(beta, v45.y, a5);
            a6 = fmaf(beta, v67.x, a6); a7 = fmaf(beta, v67.y, a7);
            l_sum += beta;
        }
    }

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    s_acc[warp][c + 0] = a0; s_acc[warp][c + 1] = a1;
    s_acc[warp][c + 2] = a2; s_acc[warp][c + 3] = a3;
    s_acc[warp][c + 4] = a4; s_acc[warp][c + 5] = a5;
    s_acc[warp][c + 6] = a6; s_acc[warp][c + 7] = a7;
    __syncthreads();

    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < kMtpSplitWarps; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f;
    float ga = 0.0f;
#pragma unroll
    for (int w = 0; w < kMtpSplitWarps; ++w) {
        if (s_l[w] > 0.0f) {
            const float fac = __expf(s_m[w] - gm);
            gl = fmaf(s_l[w], fac, gl);
            ga = fmaf(s_acc[w][tid], fac, ga);
        }
    }
    float* dst = split_buf + ((static_cast<size_t>(tok) * kMqaHeads + head) * kMtpSplitK + split) * kMtpSplitRowFloats;
    dst[tid] = ga;
    if (tid == 0) {
        dst[kMqaDim] = gm;
        dst[kMqaDim + 1] = gl;
    }
}

__device__ void dsa_sparse_mqa_attn_bf16_reduce_stage(
    int tok,
    int head,
    int tid,
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out) {
    const float* base = split_buf + (static_cast<size_t>(tok) * kMqaHeads + head) * kMtpSplitK * kMtpSplitRowFloats;
    float gm = -INFINITY;
#pragma unroll
    for (int s = 0; s < kMtpSplitK; ++s) gm = fmaxf(gm, base[s * kMtpSplitRowFloats + kMqaDim]);
    float gl = 0.0f;
    float ga = 0.0f;
#pragma unroll
    for (int s = 0; s < kMtpSplitK; ++s) {
        const float* row = base + s * kMtpSplitRowFloats;
        const float sl = row[kMqaDim + 1];
        if (sl > 0.0f) {
            const float fac = __expf(row[kMqaDim] - gm);
            gl = fmaf(sl, fac, gl);
            ga = fmaf(row[tid], fac, ga);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out[(static_cast<size_t>(tok) * kMqaHeads + head) * kMqaDim + tid] = __float2bfloat16(ga * inv_l);
}

__device__ void dsa_sparse_mqa_attn_bf16_stage(
    int tok,
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk) {
    __shared__ float s_m[kMtpAttnWarps];
    __shared__ float s_l[kMtpAttnWarps];
    __shared__ float s_acc[kMtpAttnWarps][kMqaDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* q_row = q_mqa + (static_cast<size_t>(tok) * kMqaHeads + head) * kMqaDim;

    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = __bfloat162float(q_row[lane + i * 32]) * kMqaScale;
    }

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float av[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int idx = warp; idx < topk; idx += kMtpAttnWarps) {
        const int32_t slot = sel[idx];
        if (slot < 0) break;
        const __nv_bfloat16* row = kv_cache_bf16 + static_cast<size_t>(slot) * (2 * kMqaDim);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qv[i], __bfloat162float(__ldcs(row + lane + i * 32)), dot);
        }
        const float score = warp_reduce_sum(dot);
        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                av[i] = fmaf(av[i], alpha, __bfloat162float(__ldcs(row + kMqaDim + lane + i * 32)));
            }
            l_sum = fmaf(l_sum, alpha, 1.0f);
            m_max = score;
        } else if (score > m_max - 18.0f) {
            const float beta = __expf(score - m_max);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                av[i] = fmaf(beta, __bfloat162float(__ldcs(row + kMqaDim + lane + i * 32)), av[i]);
            }
            l_sum += beta;
        }
    }

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][lane + i * 32] = av[i];
    }
    __syncthreads();

    if (tid < kMqaDim) {
        float gm = -INFINITY;
#pragma unroll
        for (int w = 0; w < kMtpAttnWarps; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f, ga = 0.0f;
#pragma unroll
        for (int w = 0; w < kMtpAttnWarps; ++w) {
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

__device__ void argmax_f32_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];

    const float* row = logits + static_cast<size_t>(tok) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    for (int i = tid; i < vocab_size; i += kThreads) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        out_ids[tok] = gi;
    }
}

__device__ void argmax_softmax_f32_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int vocab_size) {
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];
    __shared__ float s_max;

    const float* row = logits + static_cast<size_t>(tok) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    for (int i = tid; i < vocab_size; i += kThreads) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        out_ids[tok] = gi;
        s_max = gv;
    }
    __syncthreads();

    const float m = s_max;
    float sum = 0.0f;
    for (int i = tid; i < vocab_size; i += kThreads) {
        sum += __expf(row[i] - m);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_val[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += s_val[w];
        out_probs[tok] = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
}

struct u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_v8_u32_ef(const void* ptr) {
    u32x8 out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile(
        "ld.global.L1::no_allocate.L2::evict_first.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        : "=r"(out.v[0]), "=r"(out.v[1]), "=r"(out.v[2]), "=r"(out.v[3]),
          "=r"(out.v[4]), "=r"(out.v[5]), "=r"(out.v[6]), "=r"(out.v[7])
        : "l"(ptr));
#else
    const uint4* p4 = static_cast<const uint4*>(ptr);
    const uint4 lo = __ldcs(p4);
    const uint4 hi = __ldcs(p4 + 1);
    out.v[0] = lo.x; out.v[1] = lo.y; out.v[2] = lo.z; out.v[3] = lo.w;
    out.v[4] = hi.x; out.v[5] = hi.y; out.v[6] = hi.z; out.v[7] = hi.w;
#endif
    return out;
}

__device__ __forceinline__ uint4 ld_u4_stream(const uint4* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ float dot_bf16x8_u4(uint4 w, uint4 x) {
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
    float s = w0.x * x0.x;
    s = fmaf(w0.y, x0.y, s);
    s = fmaf(w1.x, x1.x, s);
    s = fmaf(w1.y, x1.y, s);
    s = fmaf(w2.x, x2.x, s);
    s = fmaf(w2.y, x2.y, s);
    s = fmaf(w3.x, x3.x, s);
    s = fmaf(w3.y, x3.y, s);
    return s;
}

// Vectorized 256-bit `v8.u32 L1::no_allocate.L2::evict_first` BF16 GEMV (TILE_T tokens share each weight load; exact FP32 accumulation).
template <int TILE_T, int WARPS, bool OUT_F32>
__device__ void bf16_gemv_tiled_stage(
    int tok_base,
    int row_block,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    void* __restrict__ y_out,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    extern __shared__ uint4 sx_u4[];
    const int n_vec = K / 8;  // 8 BF16s per uint4
    const int valid_t = min(TILE_T, num_tokens - tok_base);

    for (int t = 0; t < valid_t; ++t) {
        const uint4* x_row = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok_base + t) * K);
        uint4* dst = sx_u4 + static_cast<size_t>(t) * n_vec;
        for (int i = tid; i < n_vec; i += WARPS * 32) dst[i] = x_row[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * WARPS + warp;
    if (row >= N) return;

    const __nv_bfloat16* w_row_bf = w_bf16 + static_cast<size_t>(row) * K;
    const bool use_v8 = ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_row_bf) & 31u) == 0u);

    float acc[TILE_T];
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    if (use_v8) {
        const int n_v8 = K / 16;  // 16 BF16s per 256-bit v8.u32
        const u32x8* w_row_v8 = reinterpret_cast<const u32x8*>(w_row_bf);
        for (int i = lane; i < n_v8; i += 32) {
            const u32x8 wv = ld_v8_u32_ef(w_row_v8 + i);
            const uint4 w0 = make_uint4(wv.v[0], wv.v[1], wv.v[2], wv.v[3]);
            const uint4 w1 = make_uint4(wv.v[4], wv.v[5], wv.v[6], wv.v[7]);
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < valid_t) {
                    const size_t off = static_cast<size_t>(t) * n_vec + static_cast<size_t>(i) * 2u;
                    acc[t] += dot_bf16x8_u4(w0, sx_u4[off]) + dot_bf16x8_u4(w1, sx_u4[off + 1]);
                }
            }
        }
    } else {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_row_bf);
        int i = lane;
        for (; i + 32 < n_vec; i += 64) {
            const uint4 w0 = ld_u4_stream(w_row + i);
            const uint4 w1 = ld_u4_stream(w_row + i + 32);
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < valid_t) {
                    const size_t off = static_cast<size_t>(t) * n_vec;
                    acc[t] += dot_bf16x8_u4(w0, sx_u4[off + i]) + dot_bf16x8_u4(w1, sx_u4[off + i + 32]);
                }
            }
        }
        if (i < n_vec) {
            const uint4 w0 = ld_u4_stream(w_row + i);
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < valid_t) {
                    acc[t] += dot_bf16x8_u4(w0, sx_u4[static_cast<size_t>(t) * n_vec + i]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    static_cast<float*>(y_out)[static_cast<size_t>(tok_base + t) * N + row] = sum;
                } else {
                    if (clamp_scale > 0.0f) {
                        const float c = clamp_scale * tanhf(sum * inv_clamp);
                        const float r = fmaxf(0.0f, c);
                        sum = r * r;
                    }
                    static_cast<__nv_bfloat16*>(y_out)[static_cast<size_t>(tok_base + t) * N + row] = __float2bfloat16(sum);
                }
            }
        }
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kThreads) void embed_tile_wide_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    __nv_bfloat16* __restrict__ wide_streams,
    int hidden_size,
    int num_streams) {
    embed_tile_wide_stage(blockIdx.x, threadIdx.x, token_ids, emb_table, wide_streams, hidden_size, num_streams);
}

extern "C" __global__ __launch_bounds__(kThreads) void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_out,
    int hidden_size,
    float eps) {
    layernorm_bf16_stage(blockIdx.x, threadIdx.x, x_in, weight, bias, y_out, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ y_out,
    int hidden_size,
    float eps) {
    rmsnorm_bf16_stage(blockIdx.x, threadIdx.x, x_in, weight, y_out, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void mtp_megatron_concat_norm_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    const __nv_bfloat16* __restrict__ h_prev,
    const float* __restrict__ norm_e_w,
    const float* __restrict__ norm_h_w,
    __nv_bfloat16* __restrict__ out_2d,
    int hidden_size,
    float eps) {
    mtp_megatron_concat_norm_stage(
        blockIdx.x, threadIdx.x, token_ids, emb_table, h_prev, norm_e_w, norm_h_w, out_2d, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void bf16_add_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ in,
    float* __restrict__ out,
    int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __bfloat162float(in[i]);
}

extern "C" __global__ __launch_bounds__(kThreads) void cpu_rows_weighted_accum_kernel(
    const float* __restrict__ h_rows_dev,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ row_idx,
    const float* __restrict__ weights,
    float* __restrict__ y_lat_accum,
    int n_lat) {
    const int e = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_lat) return;
    const int tok = tok_idx[e];
    const int row = row_idx[e];
    const float v = h_rows_dev[static_cast<size_t>(row) * n_lat + d] * weights[e];
    atomicAdd(&y_lat_accum[static_cast<size_t>(tok) * n_lat + d], v);
}

extern "C" __global__ __launch_bounds__(kThreads) void bf16_to_q8_0_rows_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_q8_0,
    int n_cols) {
    bf16_to_q8_0_rows_stage(blockIdx.x, blockIdx.y, threadIdx.x, w_bf16, w_q8_0, n_cols);
}

extern "C" __global__ __launch_bounds__(kMqaDim) void dsa_kv_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    const int32_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ kv_cache_bf16) {
    const int tok = blockIdx.x;
    const int d = threadIdx.x;
    const int32_t slot = slot_mapping[tok];
    if (slot < 0) return;
    __nv_bfloat16* dst = kv_cache_bf16 + static_cast<size_t>(slot) * (2 * kMqaDim);
    dst[d] = k_mqa[static_cast<size_t>(tok) * kMqaDim + d];
    dst[kMqaDim + d] = v_mqa[static_cast<size_t>(tok) * kMqaDim + d];
}

extern "C" __global__ __launch_bounds__(kMtpAttnThreads) void dsa_sparse_mqa_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk) {
    dsa_sparse_mqa_attn_bf16_stage(blockIdx.y, blockIdx.x, threadIdx.x, q_mqa, kv_cache_bf16, topk_indices, out, topk);
}

extern "C" __global__ __launch_bounds__(kThreads) void argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    argmax_f32_stage(blockIdx.x, threadIdx.x, logits, out_ids, vocab_size);
}

extern "C" __global__ __launch_bounds__(64) void bf16_gemv_bf16_t1_w2_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    bf16_gemv_tiled_stage<1, 2, false>(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128) void bf16_gemv_bf16_t1_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    bf16_gemv_tiled_stage<1, 4, false>(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(64) void bf16_gemv_bf16_t4_w2_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    bf16_gemv_tiled_stage<4, 2, false>(blockIdx.y * 4, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128) void bf16_gemv_bf16_t4_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    bf16_gemv_tiled_stage<4, 4, false>(blockIdx.y * 4, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(64) void bf16_gemv_f32_t1_w2_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    bf16_gemv_tiled_stage<1, 2, true>(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K, 0.0f, 0.0f);
}

extern "C" __global__ __launch_bounds__(128) void bf16_gemv_f32_t1_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    bf16_gemv_tiled_stage<1, 4, true>(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K, 0.0f, 0.0f);
}

extern "C" __global__ __launch_bounds__(128) void bf16_gemv_f32_t4_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    bf16_gemv_tiled_stage<4, 4, true>(blockIdx.y * 4, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K, 0.0f, 0.0f);
}

void launch_embed_tile_wide(
    const int32_t* token_ids,
    const __nv_bfloat16* emb_table,
    __nv_bfloat16* wide_streams,
    int num_tokens,
    int hidden_size,
    int num_streams,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    embed_tile_wide_kernel<<<num_tokens, kThreads, 0, stream>>>(
        token_ids, emb_table, wide_streams, hidden_size, num_streams);
}

void launch_layernorm_bf16(
    const __nv_bfloat16* x_in,
    const float* weight,
    const float* bias,
    __nv_bfloat16* y_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    layernorm_bf16_kernel<<<num_tokens, kThreads, 0, stream>>>(x_in, weight, bias, y_out, hidden_size, eps);
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x_in,
    const float* weight,
    __nv_bfloat16* y_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    rmsnorm_bf16_kernel<<<num_tokens, kThreads, 0, stream>>>(x_in, weight, y_out, hidden_size, eps);
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    mtp_megatron_concat_norm_kernel<<<num_tokens, kThreads, 0, stream>>>(
        token_ids, emb_table, h_prev, norm_e_w, norm_h_w, out_2d, hidden_size, eps);
}

void launch_bf16_add(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) return;
    const int grid = static_cast<int>((count + kThreads - 1) / kThreads);
    bf16_add_kernel<<<grid, kThreads, 0, stream>>>(a, b, out, count);
}

void launch_bf16_to_f32(
    const __nv_bfloat16* in,
    float* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) return;
    const int grid = static_cast<int>((count + kThreads - 1) / kThreads);
    bf16_to_f32_kernel<<<grid, kThreads, 0, stream>>>(in, out, count);
}

void launch_cpu_rows_weighted_accum(
    const float* h_rows_dev,
    const int32_t* tok_idx,
    const int32_t* row_idx,
    const float* weights,
    float* y_lat_accum,
    int n_cpu_entries,
    int n_lat,
    cudaStream_t stream) {
    if (n_cpu_entries <= 0 || n_lat <= 0) return;
    const dim3 grid((n_lat + kThreads - 1) / kThreads, n_cpu_entries);
    cpu_rows_weighted_accum_kernel<<<grid, kThreads, 0, stream>>>(
        h_rows_dev, tok_idx, row_idx, weights, y_lat_accum, n_lat);
}

void launch_bf16_to_q8_0_rows(
    const __nv_bfloat16* w_bf16,
    uint8_t* w_q8_0,
    int64_t n_rows,
    int n_cols,
    cudaStream_t stream) {
    if (n_rows <= 0 || n_cols <= 0) return;
    const int nb = n_cols / 32;
    const dim3 grid(static_cast<unsigned int>(n_rows), (nb + kWarps - 1) / kWarps);
    bf16_to_q8_0_rows_kernel<<<grid, kThreads, 0, stream>>>(w_bf16, w_q8_0, n_cols);
}

void launch_dsa_kv_write_bf16(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    __nv_bfloat16* kv_cache_bf16,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    dsa_kv_write_bf16_kernel<<<num_tokens, kMqaDim, 0, stream>>>(k_mqa, v_mqa, slot_mapping, kv_cache_bf16);
}

extern "C" __global__ __launch_bounds__(kMtpSplitThreads) void dsa_sparse_mqa_attn_bf16_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk) {
    dsa_sparse_mqa_attn_bf16_splitk_stage(blockIdx.z, blockIdx.x, blockIdx.y, threadIdx.x,
                                          q_mqa, kv_cache_bf16, topk_indices, split_buf, topk);
}

extern "C" __global__ __launch_bounds__(kMqaDim) void dsa_sparse_mqa_attn_bf16_reduce_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out) {
    dsa_sparse_mqa_attn_bf16_reduce_stage(blockIdx.y, blockIdx.x, threadIdx.x, split_buf, out);
}

void launch_dsa_sparse_mqa_attn_bf16(
    const __nv_bfloat16* q_mqa,
    const __nv_bfloat16* kv_cache_bf16,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch) {
    if (num_tokens <= 0 || topk <= 0) return;
    if (split_scratch != nullptr && topk >= 256) {
        const dim3 grid_split(kMqaHeads, kMtpSplitK, num_tokens);
        dsa_sparse_mqa_attn_bf16_splitk_kernel<<<grid_split, kMtpSplitThreads, 0, stream>>>(
            q_mqa, kv_cache_bf16, topk_indices, split_scratch, topk);
        const dim3 grid_red(kMqaHeads, num_tokens);
        dsa_sparse_mqa_attn_bf16_reduce_kernel<<<grid_red, kMqaDim, 0, stream>>>(split_scratch, out);
        return;
    }
    const dim3 grid(kMqaHeads, num_tokens);
    dsa_sparse_mqa_attn_bf16_kernel<<<grid, kMtpAttnThreads, 0, stream>>>(q_mqa, kv_cache_bf16, topk_indices, out, topk);
}

namespace {

__device__ __forceinline__ int mtp_kv_batch_session(const MtpKvBatchCaches& c, int tok) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        if (i + 1 < c.n_sessions && tok >= c.row_end[i]) ++s;
    }
    return s;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
__global__ void mtp_draft_cond_kernel(float* __restrict__ conf, int step, int max_d, float thresh, unsigned long long h_next) {
    float prod = 1.0f;
    for (int i = 0; i <= step; ++i) prod *= conf[i];
    const bool keep = (prod >= thresh);
    if (!keep) {
        for (int k = step + 1; k < max_d; ++k) conf[k] = -1.0f;
    }
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(h_next), keep ? 1u : 0u);
}
#endif

}  // namespace

extern "C" __global__ __launch_bounds__(kMqaDim) void dsa_kv_write_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    const int32_t* __restrict__ slot_mapping,
    MtpKvBatchCaches caches) {
    const int tok = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const int32_t slot = slot_mapping[tok];
    if (slot < 0) return;
    const int s = mtp_kv_batch_session(caches, tok);
    __nv_bfloat16* dst = caches.kv[s] + static_cast<size_t>(slot) * (2 * kMqaDim);
    dst[d] = k_mqa[static_cast<size_t>(tok) * kMqaDim + d];
    dst[kMqaDim + d] = v_mqa[static_cast<size_t>(tok) * kMqaDim + d];
}

extern "C" __global__ __launch_bounds__(kMtpSplitThreads) void dsa_sparse_mqa_attn_bf16_splitk_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    MtpKvBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk) {
    const int tok = static_cast<int>(blockIdx.z);
    const int s = mtp_kv_batch_session(caches, tok);
    dsa_sparse_mqa_attn_bf16_splitk_stage(tok, blockIdx.x, blockIdx.y, threadIdx.x,
                                          q_mqa, caches.kv[s], topk_indices, split_buf, topk);
}

extern "C" __global__ __launch_bounds__(kMtpAttnThreads) void dsa_sparse_mqa_attn_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    MtpKvBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk) {
    const int tok = static_cast<int>(blockIdx.y);
    const int s = mtp_kv_batch_session(caches, tok);
    dsa_sparse_mqa_attn_bf16_stage(tok, blockIdx.x, threadIdx.x, q_mqa, caches.kv[s], topk_indices, out, topk);
}

void launch_dsa_kv_write_bf16_batch(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    MtpKvBatchCaches caches,
    int num_tokens,
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    dsa_kv_write_bf16_batch_kernel<<<num_tokens, kMqaDim, 0, stream>>>(k_mqa, v_mqa, slot_mapping, caches);
}

void launch_dsa_sparse_mqa_attn_bf16_batch(
    const __nv_bfloat16* q_mqa,
    MtpKvBatchCaches caches,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch) {
    if (num_tokens <= 0 || topk <= 0) return;
    if (split_scratch != nullptr && topk >= 256) {
        const dim3 grid_split(kMqaHeads, kMtpSplitK, num_tokens);
        dsa_sparse_mqa_attn_bf16_splitk_batch_kernel<<<grid_split, kMtpSplitThreads, 0, stream>>>(
            q_mqa, caches, topk_indices, split_scratch, topk);
        const dim3 grid_red(kMqaHeads, num_tokens);
        dsa_sparse_mqa_attn_bf16_reduce_kernel<<<grid_red, kMqaDim, 0, stream>>>(split_scratch, out);
        return;
    }
    const dim3 grid(kMqaHeads, num_tokens);
    dsa_sparse_mqa_attn_bf16_batch_kernel<<<grid, kMtpAttnThreads, 0, stream>>>(q_mqa, caches, topk_indices, out, topk);
}

bool launch_mtp_draft_cond(
    float* conf,
    int step,
    int max_d,
    float thresh,
    unsigned long long h_next,
    cudaStream_t stream) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    mtp_draft_cond_kernel<<<1, 1, 0, stream>>>(conf, step, max_d, thresh, h_next);
    return true;
#else
    (void) conf; (void) step; (void) max_d; (void) thresh; (void) h_next; (void) stream;
    return false;
#endif
}

void launch_argmax_f32(
    const float* logits,
    int32_t* out_ids,
    int num_tokens,
    int vocab_size,
    cudaStream_t stream) {
    if (num_tokens <= 0 || vocab_size <= 0) return;
    argmax_f32_kernel<<<num_tokens, kThreads, 0, stream>>>(logits, out_ids, vocab_size);
}

extern "C" __global__ __launch_bounds__(kThreads) void argmax_softmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int vocab_size) {
    argmax_softmax_f32_stage(blockIdx.x, threadIdx.x, logits, out_ids, out_probs, vocab_size);
}

void launch_argmax_softmax_f32(
    const float* logits,
    int32_t* out_ids,
    float* out_probs,
    int num_tokens,
    int vocab_size,
    cudaStream_t stream) {
    if (num_tokens <= 0 || vocab_size <= 0) return;
    argmax_softmax_f32_kernel<<<num_tokens, kThreads, 0, stream>>>(logits, out_ids, out_probs, vocab_size);
}

void launch_bf16_gemv_bf16(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_bf16,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0) return;
    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;
    const size_t smem_t1 = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (num_tokens >= 2 && smem_t1 * 4u <= 48000u) {
        if (N <= 1024) {
            const dim3 grid((N + 1) / 2, (num_tokens + 3) / 4);
            bf16_gemv_bf16_t4_w2_kernel<<<grid, 64, smem_t1 * 4u, stream>>>(
                x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
        } else {
            const dim3 grid((N + 3) / 4, (num_tokens + 3) / 4);
            bf16_gemv_bf16_t4_w4_kernel<<<grid, 128, smem_t1 * 4u, stream>>>(
                x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
        }
    } else if (N <= 1024) {
        const dim3 grid((N + 1) / 2, num_tokens);
        bf16_gemv_bf16_t1_w2_kernel<<<grid, 64, smem_t1, stream>>>(
            x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
    } else {
        const dim3 grid((N + 3) / 4, num_tokens);
        bf16_gemv_bf16_t1_w4_kernel<<<grid, 128, smem_t1, stream>>>(
            x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
    }
}

void launch_bf16_gemv_f32(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_bf16,
    float* y_f32,
    int num_tokens,
    int N,
    int K,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0) return;
    const size_t smem_t1 = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (num_tokens >= 2 && smem_t1 * 4u <= 48000u) {
        const dim3 grid((N + 3) / 4, (num_tokens + 3) / 4);
        bf16_gemv_f32_t4_w4_kernel<<<grid, 128, smem_t1 * 4u, stream>>>(
            x_bf16, w_bf16, y_f32, num_tokens, N, K);
    } else if (N <= 1024) {
        const dim3 grid((N + 1) / 2, num_tokens);
        bf16_gemv_f32_t1_w2_kernel<<<grid, 64, smem_t1, stream>>>(
            x_bf16, w_bf16, y_f32, num_tokens, N, K);
    } else {
        const dim3 grid((N + 3) / 4, num_tokens);
        bf16_gemv_f32_t1_w4_kernel<<<grid, 128, smem_t1, stream>>>(
            x_bf16, w_bf16, y_f32, num_tokens, N, K);
    }
}

}  // namespace basalt::models::nemochonk
