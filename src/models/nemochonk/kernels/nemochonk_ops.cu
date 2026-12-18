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
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float beta = expf(score - m_new);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            av[i] = fmaf(av[i], alpha, beta * __bfloat162float(__ldcs(row + kMqaDim + lane + i * 32)));
        }
        l_sum = fmaf(l_sum, alpha, beta);
        m_max = m_new;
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

void launch_dsa_sparse_mqa_attn_bf16(
    const __nv_bfloat16* q_mqa,
    const __nv_bfloat16* kv_cache_bf16,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream) {
    if (num_tokens <= 0 || topk <= 0) return;
    const dim3 grid(kMqaHeads, num_tokens);
    dsa_sparse_mqa_attn_bf16_kernel<<<grid, kMtpAttnThreads, 0, stream>>>(q_mqa, kv_cache_bf16, topk_indices, out, topk);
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

}  // namespace basalt::models::nemochonk
