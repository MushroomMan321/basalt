// src/models/nemochonk/kernels/dsa_sparse_mqa.cu - DSA FP8 Lightning Indexer + 132B K cache + 528B FP8 KV + d=256 NoPE MQA.
#include "models/nemochonk/kernels/dsa_sparse_mqa.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
constexpr int kTopkBins = 2048;
constexpr int kTopkShift = 21;
constexpr int kTopkTieCap = 8192;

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

__device__ __forceinline__ uint32_t to_ordered_f32(float x) {
    if (x == 0.0f) x = 0.0f;  // normalize -0.0f to +0.0f
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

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
        if (q_idx == nullptr || w_idx == nullptr) return;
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
    int kv_stride,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ kv_cache_528) {
    const int32_t slot = slot_mapping[tok];
    if (slot < 0) return;

    const int warp = tid >> 5;  // 0: K[0..127], 1: K[128..255], 2: V[0..127], 3: V[128..255]
    const int lane = tid & 31;
    const int part = warp >> 1;
    const int grp = warp & 1;

    const __nv_bfloat16* src = ((part == 0) ? k_mqa : v_mqa) + static_cast<size_t>(tok) * kv_stride + grp * 128;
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

    // Load 4x128 Q FP8 once per block into shared float array (2 KB SMEM), vectorized 4x E4M3/load.
    const uint32_t* q_base32 = reinterpret_cast<const uint32_t*>(q_idx_fp8 + static_cast<size_t>(tok) * (kIdxHeads * kIdxDim));
    {
        const int h = tid >> 5;
        const int l = tid & 31;
        __nv_fp8x4_e4m3 q4;
        q4.__x = q_base32[h * 32 + l];
        const float4 qf = static_cast<float4>(q4);
        sq[h][l * 4 + 0] = qf.x;
        sq[h][l * 4 + 1] = qf.y;
        sq[h][l * 4 + 2] = qf.z;
        sq[h][l * 4 + 3] = qf.w;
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
    __nv_fp8x4_e4m3 k4;
    k4.__x = __ldcs(reinterpret_cast<const uint32_t*>(k_row) + lane);
    const float4 kf = static_cast<float4>(k4);

    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 qf = *reinterpret_cast<const float4*>(&sq[h][lane * 4]);
        float dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, fmaf(qf.z, kf.z, qf.w * kf.w)));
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

// Deterministic in-CTA ascending bitonic sort (256 threads, n <= 2048).
__device__ __forceinline__ void bitonic_sort_asc_256(int32_t* s_arr, int n, int tid) {
    int pow2 = 1;
    while (pow2 < n) pow2 <<= 1;
    for (int i = n + tid; i < pow2; i += 256) s_arr[i] = 0x7FFFFFFF;
    __syncthreads();
    const int half = pow2 >> 1;
    for (int k = 2; k <= pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int pair = tid; pair < half; pair += 256) {
                const int lo_mask = j - 1;
                const int idx_a = ((pair & ~lo_mask) << 1) | (pair & lo_mask);
                const int idx_b = idx_a ^ j;
                const int32_t a = s_arr[idx_a];
                const int32_t b = s_arr[idx_b];
                const bool asc = ((idx_a & k) == 0);
                if (asc ? (a > b) : (a < b)) {
                    s_arr[idx_a] = b;
                    s_arr[idx_b] = a;
                }
            }
            __syncthreads();
        }
    }
}

// Fast deterministic in-CTA ascending sort for unique indices in [0, seq_len) (256 threads).
// Uses a 16 KiB bitset (4 __syncthreads() per 128K window vs 66 barriers for 2048-elem bitonic sort).
__device__ __forceinline__ void bitset_sort_asc_256(
    int32_t* s_arr,
    uint32_t* s_bits,
    uint32_t* s_wsum,
    int n,
    int seq_len,
    int tid,
    int32_t* dst) {
    if (seq_len > 262144) {
        bitonic_sort_asc_256(s_arr, n, tid);
        for (int i = tid; i < n; i += 256) dst[i] = s_arr[i];
        return;
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t out_base = 0u;
    for (int win = 0; win < seq_len; win += 131072) {
        const int win_len = min(131072, seq_len - win);
        const int win_words = (win_len + 31) >> 5;
        const int win_words_pad = (win_words + 255) & ~255;
        const int wpt = win_words_pad >> 8;
        for (int i = tid; i < win_words_pad; i += 256) s_bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += 256) {
            const int v = s_arr[i] - win;
            if (v >= 0 && v < 131072) {
                atomicOr(&s_bits[v >> 5], 1u << (v & 31));
            }
        }
        __syncthreads();
        const int w0 = tid * wpt;
        uint32_t cnt = 0u;
        for (int k = 0; k < wpt; ++k) {
            if (w0 + k < win_words) cnt += static_cast<uint32_t>(__popc(s_bits[w0 + k]));
        }
        uint32_t incl = cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t p = __shfl_up_sync(0xFFFFFFFFu, incl, o);
            if (lane >= o) incl += p;
        }
        if (lane == 31) s_wsum[warp] = incl;
        __syncthreads();
        if (warp == 0) {
            uint32_t v = (lane < 8) ? s_wsum[lane] : 0u;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t p = __shfl_up_sync(0xFFFFFFFFu, v, o);
                if (lane >= o) v += p;
            }
            if (lane < 8) s_wsum[lane] = v;
        }
        __syncthreads();
        const uint32_t w_excl = (warp > 0) ? s_wsum[warp - 1] : 0u;
        uint32_t pos = out_base + w_excl + (incl - cnt);
        if (cnt > 0u) {
            for (int k = 0; k < wpt; ++k) {
                if (w0 + k < win_words) {
                    uint32_t m = s_bits[w0 + k];
                    const int idx_base = win + (w0 + k) * 32;
                    while (m != 0u) {
                        const int b = __ffs(m) - 1;
                        dst[pos++] = idx_base + b;
                        m &= m - 1u;
                    }
                }
            }
        }
        out_base += s_wsum[7];
        if (out_base >= static_cast<uint32_t>(n)) break;
        __syncthreads();
    }
}

// Deterministic ascending-order emit of elements matching `pred`, stopping immediately when `s_count >= topk`.
template <typename Pred>
__device__ __forceinline__ void emit_ascending_matches_256(
    int seq_len,
    int topk,
    int tid,
    uint32_t* s_count,
    uint32_t* s_wsum,
    int32_t* out_arr,
    Pred pred) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int j_base = 0; j_base < seq_len; j_base += 256) {
        const uint32_t cur = *s_count;
        if (cur >= static_cast<uint32_t>(topk)) break;
        const int j = j_base + tid;
        const bool match = (j < seq_len) && pred(j);
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, match);
        const uint32_t wcnt = static_cast<uint32_t>(__popc(mask));
        if (lane == 0) s_wsum[warp] = wcnt;
        __syncthreads();
        if (warp == 0) {
            uint32_t v = (lane < 8) ? s_wsum[lane] : 0u;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, v, o);
                if (lane >= o) v += prev;
            }
            if (lane < 8) s_wsum[lane] = v;
        }
        __syncthreads();
        const uint32_t w_excl = (warp > 0) ? s_wsum[warp - 1] : 0u;
        const uint32_t tot = s_wsum[7];
        if (match) {
            const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            const uint32_t pos = cur + w_excl + rank;
            if (pos < static_cast<uint32_t>(topk)) out_arr[pos] = j;
        }
        __syncthreads();
        if (tid == 0) *s_count = cur + tot;
        __syncthreads();
    }
}

// Stage 4: Deterministic Top-K index selection per query token (1 block per token, 256 threads).
// Emits indices in strictly canonical ascending order with deterministic lowest-index-first tie breaking.
__device__ void dsa_indexer_topk_stage(
    int tok,
    int tid,
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ topk_indices,
    int max_seq_len,
    int topk) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_prefix_val;
    __shared__ uint32_t s_done;
    __shared__ int32_t s_dst[2048];
    __shared__ uint32_t s_bits[4096];

    const int seq_len = seq_lens[tok];
    int32_t* dst = topk_indices + static_cast<size_t>(tok) * topk;

    if (seq_len <= topk) {
        for (int i = tid; i < topk; i += 256) {
            dst[i] = (i < seq_len) ? i : -1;
        }
        return;
    }

    const float* row = scores_in + static_cast<size_t>(tok) * max_seq_len;
    const bool use_smem = (topk <= 2048);

    // Fast 11-bit float4 radix path (2 vectorized passes + exact 21-bit tie refinement, reuses s_bits as hist+ties).
    if (use_smem) {
        uint32_t* s_h11 = s_bits;                                       // [0..2047]
        int32_t* s_ties = reinterpret_cast<int32_t*>(s_bits + 2048);    // [2048..4095], cap=2048
        for (int i = tid; i < kTopkBins; i += 256) s_h11[i] = 0u;
        if (tid == 0) {
            s_prefix_val = 0u;
            s_count = 0u;
            s_done = 0u;
        }
        __syncthreads();

        const bool aligned4 = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
        const int seq4 = seq_len >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        if (aligned4) {
            for (int j4 = tid; j4 < seq4; j4 += 256) {
                const float4 v = __ldg(row4 + j4);
                atomicAdd(&s_h11[to_ordered_f32(v.x) >> kTopkShift], 1u);
                atomicAdd(&s_h11[to_ordered_f32(v.y) >> kTopkShift], 1u);
                atomicAdd(&s_h11[to_ordered_f32(v.z) >> kTopkShift], 1u);
                atomicAdd(&s_h11[to_ordered_f32(v.w) >> kTopkShift], 1u);
            }
            for (int j = (seq4 << 2) + tid; j < seq_len; j += 256) {
                atomicAdd(&s_h11[to_ordered_f32(row[j]) >> kTopkShift], 1u);
            }
        } else {
            for (int j = tid; j < seq_len; j += 256) {
                atomicAdd(&s_h11[to_ordered_f32(row[j]) >> kTopkShift], 1u);
            }
        }
        __syncthreads();

        uint32_t vals[8];
        uint32_t my_sum = 0u;
        const int b_hi = kTopkBins - 1 - tid * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            vals[i] = s_h11[b_hi - i];
            my_sum += vals[i];
        }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        uint32_t incl = my_sum;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
            if (lane >= o) incl += v;
        }
        if (lane == 31) s_wsum[warp] = incl;
        __syncthreads();
        if (warp == 0) {
            uint32_t w = (lane < 8) ? s_wsum[lane] : 0u;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, w, o);
                if (lane >= o) w += v;
            }
            if (lane < 8) s_wsum[lane] = w;
        }
        __syncthreads();
        const uint32_t w_off = (warp > 0) ? s_wsum[warp - 1] : 0u;
        const uint32_t excl = w_off + incl - my_sum;
        const uint32_t end = w_off + incl;
        if (excl < static_cast<uint32_t>(topk) && end >= static_cast<uint32_t>(topk)) {
            uint32_t acc = excl;
            int i = 0;
            while (i < 7 && acc + vals[i] < static_cast<uint32_t>(topk)) {
                acc += vals[i];
                ++i;
            }
            s_prefix_val = static_cast<uint32_t>(b_hi - i);
        }
        __syncthreads();

        const uint32_t b_thr = s_prefix_val;
        auto emit_elem = [&](int j, float val) {
            const uint32_t bin = to_ordered_f32(val) >> kTopkShift;
            if (bin > b_thr) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < static_cast<uint32_t>(topk)) s_dst[p] = j;
            } else if (bin == b_thr) {
                const uint32_t tp = atomicAdd(&s_done, 1u);
                if (tp < 2048u) s_ties[tp] = j;
            }
        };
        if (aligned4) {
            for (int j4 = tid; j4 < seq4; j4 += 256) {
                const float4 v = __ldg(row4 + j4);
                const int jb = j4 << 2;
                emit_elem(jb + 0, v.x);
                emit_elem(jb + 1, v.y);
                emit_elem(jb + 2, v.z);
                emit_elem(jb + 3, v.w);
            }
            for (int j = (seq4 << 2) + tid; j < seq_len; j += 256) emit_elem(j, row[j]);
        } else {
            for (int j = tid; j < seq_len; j += 256) emit_elem(j, row[j]);
        }
        __syncthreads();

        const uint32_t cnt_gt = s_count;
        const uint32_t raw_ties = s_done;
        if (cnt_gt >= static_cast<uint32_t>(topk)) {
            bitset_sort_asc_256(s_dst, s_bits, s_wsum, topk, seq_len, tid, dst);
            return;
        }
        uint32_t remaining = static_cast<uint32_t>(topk) - cnt_gt;
        const bool overflow = (raw_ties > 2048u);
        if (!overflow && raw_ties <= remaining) {
            for (uint32_t i = tid; i < raw_ties; i += 256) s_dst[cnt_gt + i] = s_ties[i];
            __syncthreads();
            bitset_sort_asc_256(s_dst, s_bits, s_wsum, static_cast<int>(cnt_gt + raw_ties), seq_len, tid, dst);
            return;
        }

        __syncthreads();
        if (tid == 0) {
            s_prefix_val = (b_thr << kTopkShift);
            s_done = 0u;
        }
        __syncthreads();
        const int shifts[3] = {13, 5, 0};
        const uint32_t pmasks[3] = {~0u << 21, ~0u << 13, ~0u << 5};
        const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x1Fu};
        for (int pass = 0; pass < 3; ++pass) {
            s_hist[tid] = 0u;
            __syncthreads();
            const int sh = shifts[pass];
            const uint32_t pm = pmasks[pass];
            const uint32_t bm = bmasks[pass];
            const uint32_t tp = s_prefix_val;
            if (!overflow) {
                for (uint32_t i = tid; i < raw_ties; i += 256) {
                    const uint32_t key = to_ordered_f32(row[s_ties[i]]);
                    if ((key & pm) == tp) atomicAdd(&s_hist[(key >> sh) & bm], 1u);
                }
            } else {
                for (int j = tid; j < seq_len; j += 256) {
                    const uint32_t key = to_ordered_f32(row[j]);
                    if ((key & pm) == tp) atomicAdd(&s_hist[(key >> sh) & bm], 1u);
                }
            }
            __syncthreads();
            if (tid < 32) {
                uint32_t b[8];
                uint32_t s = 0u;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    b[j] = s_hist[255 - 8 * tid - j];
                    s += b[j];
                }
                uint32_t incl_p = s;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl_p, o);
                    if (tid >= o) incl_p += v;
                }
                const uint32_t excl_p = incl_p - s;
                if (excl_p < remaining && incl_p >= remaining) {
                    uint32_t acc = excl_p;
                    int j = 0;
                    while (j < 7 && acc + b[j] < remaining) {
                        acc += b[j];
                        ++j;
                    }
                    s_prefix_val = tp | (static_cast<uint32_t>(255 - 8 * tid - j) << sh);
                    s_count = remaining - acc;
                    if (b[j] == remaining - acc && pass < 2) s_done = 1u;
                }
            }
            __syncthreads();
            if (s_done != 0u) break;
            remaining = s_count;
        }
        const uint32_t thr = s_prefix_val;
        __syncthreads();
        if (tid == 0) s_count = cnt_gt;
        __syncthreads();
        if (!overflow) {
            for (uint32_t i = tid; i < raw_ties; i += 256) {
                const int32_t idx = s_ties[i];
                if (to_ordered_f32(row[idx]) > thr) {
                    const uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < static_cast<uint32_t>(topk)) s_dst[p] = idx;
                }
            }
            __syncthreads();
        } else {
            for (int j = tid; j < seq_len; j += 256) {
                const uint32_t key = to_ordered_f32(row[j]);
                if ((key >> kTopkShift) == b_thr && key > thr) {
                    const uint32_t p = atomicAdd(&s_count, 1u);
                    if (p < static_cast<uint32_t>(topk)) s_dst[p] = j;
                }
            }
            __syncthreads();
        }
        emit_ascending_matches_256(seq_len, topk, tid, &s_count, s_wsum, s_dst,
                                   [&](int j) { return to_ordered_f32(row[j]) == thr; });
        bitset_sort_asc_256(s_dst, s_bits, s_wsum, topk, seq_len, tid, dst);
        return;
    }

    auto to_ordered = [](float x) -> uint32_t {
        if (x == 0.0f) x = 0.0f;  // normalize -0.0f to +0.0f
        const uint32_t u = __float_as_uint(x);
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    };

    if (tid == 0) {
        s_prefix_val = 0u;
        s_done = 0u;
    }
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
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        // Parallel 1-warp prefix scan of 256 bins (lane l owns bins 255 - 8*l .. 248 - 8*l) -> ~12 cycles vs 256 serial!
        if (tid < 32) {
            uint32_t b[8];
            uint32_t s = 0u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                b[j] = s_hist[255 - 8 * tid - j];
                s += b[j];
            }
            uint32_t incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
                if (tid >= o) incl += v;
            }
            const uint32_t excl = incl - s;
            if (excl < remaining && incl >= remaining) {
                uint32_t acc = excl;
                int j = 0;
                while (j < 7 && acc + b[j] < remaining) {
                    acc += b[j];
                    ++j;
                }
                const uint32_t chosen = static_cast<uint32_t>(255 - 8 * tid - j);
                const uint32_t new_rem = remaining - acc;
                s_prefix_val = target_prefix | (chosen << shift);
                s_count = new_rem;
                if (b[j] == new_rem && shift > 0) {
                    s_done = 1u;
                }
            }
        }
        __syncthreads();
        if (s_done != 0u) break;
        remaining = s_count;
    }

    const uint32_t threshold = s_prefix_val;
    __syncthreads();
    if (tid == 0) s_count = 0u;
    __syncthreads();

    int32_t* out_arr = dst;

    // Pass 1: emit all strictly greater than threshold
    for (int j = tid; j < seq_len; j += 256) {
        if (to_ordered(row[j]) > threshold) {
            const uint32_t pos = atomicAdd(&s_count, 1u);
            if (pos < static_cast<uint32_t>(topk)) out_arr[pos] = j;
        }
    }
    __syncthreads();

    // Pass 2: deterministic ascending lowest-index-first tie fill up to exact topk
    emit_ascending_matches_256(seq_len, topk, tid, &s_count, s_wsum, out_arr,
                               [&](int j) { return to_ordered(row[j]) == threshold; });

    if (use_smem) {
        bitset_sort_asc_256(s_dst, s_bits, s_wsum, topk, seq_len, tid, dst);
    }
}

// Stage 5: 16-Head-Shared Sparse NoPE MQA attention (d=256, 16Q/1KV, 528B FP8 KV cache).
// 1 block per token, 512 threads (16 warps): warp h owns Q head h in registers, while all 16 warps
// cooperatively load tiles of 16 KV cache rows ONCE into SMEM (cutting KV global bandwidth by 16x!).
constexpr int kAttnWarps = 16;
constexpr int kAttnThreads = kAttnWarps * 32;  // 512
constexpr int kMqaKvTile = 16;

__device__ __forceinline__ float4 e4m3x4_to_f4(uint32_t packed) {
    __nv_fp8x4_e4m3 q;
    q.__x = packed;
    return static_cast<float4>(q);
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_m16n8k32(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Stage 3b: Tensor-Core FP8 4-head ReLU indexer scoring for prefill (num_tokens >= 16).
// 1 CTA processes 16 query tokens x 32 keys (4 warps = 128 threads, each warp scores 8 keys via 16 FP8 MMAs).
__device__ void dsa_indexer_score_tc_stage(
    int k_tile,
    int t_tile,
    int tid,
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache_132,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int num_tokens,
    int max_seq_len) {
    __shared__ __align__(16) uint32_t s_q[16][kIdxHeads][32];
    __shared__ float s_w[16][kIdxHeads];
    __shared__ int32_t s_len[16];
    __shared__ __align__(16) uint32_t s_k[32][34];

    const int k_base = k_tile * 32;
    const int t_base = t_tile * 16;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;

    const int valid_t = min(16, num_tokens - t_base);
    for (int t = warp; t < valid_t; t += 4) {
        const uint4* qsrc = reinterpret_cast<const uint4*>(
            q_idx_fp8 + static_cast<size_t>(t_base + t) * (kIdxHeads * kIdxDim));
        uint4* qdst = reinterpret_cast<uint4*>(s_q[t]);
        qdst[lane] = __ldg(qsrc + lane);
        if (lane < kIdxHeads) {
            s_w[t][lane] = __ldg(w_eff + static_cast<size_t>(t_base + t) * kIdxHeads + lane);
        }
    }
    if (tid < 16) {
        s_len[tid] = (tid < valid_t) ? seq_lens[t_base + tid] : 0;
    }

    const int valid_k = min(32, max_seq_len - k_base);
    for (int k = warp; k < valid_k; k += 4) {
        const uint32_t* ksrc = reinterpret_cast<const uint32_t*>(
            idx_k_cache_132 + static_cast<size_t>(k_base + k) * kIdxCacheBytes);
        s_k[k][lane] = __ldcs(ksrc + lane);
        if (lane == 0) {
            s_k[k][32] = __ldcs(ksrc + 32);
        }
    }
    __syncthreads();

    const int wk = warp * 8;
    const int my_k = wk + group;
    const bool my_k_ok = (my_k < valid_k);
    const uint32_t* kr = s_k[my_k];

    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool r0_ok = (group < valid_t);
    const bool r1_ok = (group + 8 < valid_t);

#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t* ql = s_q[group][h];
        const uint32_t* qh = s_q[group + 8][h];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t af[4] = {
                r0_ok ? ql[ks * 8 + tig] : 0u,
                r1_ok ? qh[ks * 8 + tig] : 0u,
                r0_ok ? ql[ks * 8 + 4 + tig] : 0u,
                r1_ok ? qh[ks * 8 + 4 + tig] : 0u,
            };
            const uint32_t b0 = my_k_ok ? kr[ks * 8 + tig] : 0u;
            const uint32_t b1 = my_k_ok ? kr[ks * 8 + 4 + tig] : 0u;
            mma_e4m3_m16n8k32(acc, af, b0, b1);
        }
        const float w0 = r0_ok ? s_w[group][h] : 0.0f;
        const float w1 = r1_ok ? s_w[group + 8][h] : 0.0f;
        if (acc[0] > 0.0f) tot[0] = fmaf(w0, acc[0], tot[0]);
        if (acc[1] > 0.0f) tot[1] = fmaf(w0, acc[1], tot[1]);
        if (acc[2] > 0.0f) tot[2] = fmaf(w1, acc[2], tot[2]);
        if (acc[3] > 0.0f) tot[3] = fmaf(w1, acc[3], tot[3]);
    }

    const int j0 = k_base + wk + tig * 2;
    const int j1 = j0 + 1;
    const float ks0 = (j0 < max_seq_len) ? __uint_as_float(s_k[wk + tig * 2][32]) : 0.0f;
    const float ks1 = (j1 < max_seq_len) ? __uint_as_float(s_k[wk + tig * 2 + 1][32]) : 0.0f;
    if (r0_ok) {
        const int sl = s_len[group];
        if (j0 < max_seq_len) {
            scores_out[static_cast<size_t>(t_base + group) * max_seq_len + j0] = (j0 < sl) ? (tot[0] * ks0) : -INFINITY;
        }
        if (j1 < max_seq_len) {
            scores_out[static_cast<size_t>(t_base + group) * max_seq_len + j1] = (j1 < sl) ? (tot[1] * ks1) : -INFINITY;
        }
    }
    if (r1_ok) {
        const int sl = s_len[group + 8];
        if (j0 < max_seq_len) {
            scores_out[static_cast<size_t>(t_base + group + 8) * max_seq_len + j0] = (j0 < sl) ? (tot[2] * ks0) : -INFINITY;
        }
        if (j1 < max_seq_len) {
            scores_out[static_cast<size_t>(t_base + group + 8) * max_seq_len + j1] = (j1 < sl) ? (tot[3] * ks1) : -INFINITY;
        }
    }
}

// Stage 3c: Batched-T (T = 1..8) Tensor-Core FP8 indexer scoring reading the 132B K cache ONCE across all tokens.
// Uses contiguous 4,224-byte (32 keys x 132B = 132 x 32B) v8.u32 streaming bursts + native FP8 m16n8k32 MMA.
template <int MAX_T>
__device__ void dsa_indexer_score_smallt_stage(
    int blk_x,
    int grid_x,
    int tid,
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache_132,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int num_tokens,
    int max_seq_len) {
    constexpr int kMTiles = (MAX_T * kIdxHeads + 15) / 16;
    __shared__ __align__(16) uint32_t s_q[kMTiles * 16][32];
    __shared__ float s_w[kMTiles * 16];
    __shared__ int32_t s_len[MAX_T];
    __shared__ __align__(32) uint32_t s_kflat[32 * 33];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int q_rows = num_tokens * kIdxHeads;

    for (int r = warp; r < kMTiles * 16; r += 4) {
        if (r < q_rows) {
            s_q[r][lane] = __ldg(reinterpret_cast<const uint32_t*>(q_idx_fp8 + static_cast<size_t>(r) * kIdxDim) + lane);
            if (lane == 0) s_w[r] = __ldg(w_eff + r);
        } else {
            s_q[r][lane] = 0u;
            if (lane == 0) s_w[r] = 0.0f;
        }
    }
    if (tid < MAX_T) s_len[tid] = (tid < num_tokens) ? seq_lens[tid] : 0;
    __syncthreads();

    const bool k_aligned32 = ((reinterpret_cast<uintptr_t>(idx_k_cache_132) & 31u) == 0u);
    const int n_ktiles = (max_seq_len + 31) / 32;
    u32x8* sk_v8 = reinterpret_cast<u32x8*>(s_kflat);

    for (int kt = blk_x; kt < n_ktiles; kt += grid_x) {
        const int k_base = kt * 32;
        const int valid_k = min(32, max_seq_len - k_base);
        if (valid_k == 32 && k_aligned32) {
            const u32x8* src = reinterpret_cast<const u32x8*>(idx_k_cache_132 + static_cast<size_t>(k_base) * kIdxCacheBytes);
            sk_v8[tid] = ld_v8_u32_ef(src + tid);
            if (tid < 4) sk_v8[128 + tid] = ld_v8_u32_ef(src + 128 + tid);
        } else {
            for (int k = warp; k < valid_k; k += 4) {
                const uint32_t* ksrc = reinterpret_cast<const uint32_t*>(
                    idx_k_cache_132 + static_cast<size_t>(k_base + k) * kIdxCacheBytes);
                s_kflat[k * 33 + lane] = __ldcs(ksrc + lane);
                if (lane == 0) s_kflat[k * 33 + 32] = __ldcs(ksrc + 32);
            }
        }
        __syncthreads();

        const int wk = warp * 8;
        const int my_k = wk + group;
        const bool my_k_ok = (my_k < valid_k);
        const uint32_t* kr = s_kflat + my_k * 33;
        const int j0 = k_base + wk + tig * 2;
        const int j1 = j0 + 1;
        const float ks0 = (j0 < max_seq_len) ? __uint_as_float(s_kflat[(wk + tig * 2) * 33 + 32]) : 0.0f;
        const float ks1 = (j1 < max_seq_len) ? __uint_as_float(s_kflat[(wk + tig * 2 + 1) * 33 + 32]) : 0.0f;

#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
            const int r0 = mt * 16 + group;
            const int r1 = r0 + 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* ql = s_q[r0];
            const uint32_t* qh = s_q[r1];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t af[4] = {
                    ql[ks * 8 + tig], qh[ks * 8 + tig],
                    ql[ks * 8 + 4 + tig], qh[ks * 8 + 4 + tig]
                };
                const uint32_t b0 = my_k_ok ? kr[ks * 8 + tig] : 0u;
                const uint32_t b1 = my_k_ok ? kr[ks * 8 + 4 + tig] : 0u;
                mma_e4m3_m16n8k32(acc, af, b0, b1);
            }
            float v0 = fmaxf(acc[0], 0.0f) * s_w[r0];
            float v1 = fmaxf(acc[1], 0.0f) * s_w[r0];
            float v2 = fmaxf(acc[2], 0.0f) * s_w[r1];
            float v3 = fmaxf(acc[3], 0.0f) * s_w[r1];
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4);
            v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
            v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);
            if ((group & 3) == 0) {
                const int t0 = mt * 4 + (group >> 2);
                const int t1 = t0 + 2;
                if (t0 < num_tokens) {
                    const int sl = s_len[t0];
                    if (j0 < max_seq_len) scores_out[static_cast<size_t>(t0) * max_seq_len + j0] = (j0 < sl) ? (v0 * ks0) : -INFINITY;
                    if (j1 < max_seq_len) scores_out[static_cast<size_t>(t0) * max_seq_len + j1] = (j1 < sl) ? (v1 * ks1) : -INFINITY;
                }
                if (t1 < num_tokens) {
                    const int sl = s_len[t1];
                    if (j0 < max_seq_len) scores_out[static_cast<size_t>(t1) * max_seq_len + j0] = (j0 < sl) ? (v2 * ks0) : -INFINITY;
                    if (j1 < max_seq_len) scores_out[static_cast<size_t>(t1) * max_seq_len + j1] = (j1 < sl) ? (v3 * ks1) : -INFINITY;
                }
            }
        }
        if (kt + grid_x < n_ktiles) __syncthreads();
    }
}

// Stage 4b: Parallel multi-CTA 11-bit radix Top-K pass 1 (histogram + threshold bin selection by last CTA).
__device__ void dsa_indexer_topk_hist_p1_stage(
    int blk_x,
    int grid_x,
    int tok,
    int tid,
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ seq_lens,
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_meta,
    int max_seq_len,
    int topk) {
    const int seq_len = seq_lens[tok];
    if (seq_len <= topk) return;

    __shared__ uint32_t s_hist[kTopkBins];
    const float* row = scores_in + static_cast<size_t>(tok) * max_seq_len;
    for (int i = tid; i < kTopkBins; i += 256) s_hist[i] = 0u;
    __syncthreads();

    const int chunk = (seq_len + grid_x - 1) / grid_x;
    const int j0 = blk_x * chunk;
    const int j1 = min(seq_len, j0 + chunk);
    if (((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) && ((j0 & 3) == 0)) {
        const int j1_v = j1 & ~3;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int j4 = (j0 >> 2) + tid; j4 < (j1_v >> 2); j4 += 256) {
            const float4 v = __ldg(row4 + j4);
            atomicAdd(&s_hist[to_ordered_f32(v.x) >> kTopkShift], 1u);
            atomicAdd(&s_hist[to_ordered_f32(v.y) >> kTopkShift], 1u);
            atomicAdd(&s_hist[to_ordered_f32(v.z) >> kTopkShift], 1u);
            atomicAdd(&s_hist[to_ordered_f32(v.w) >> kTopkShift], 1u);
        }
        for (int j = j1_v + tid; j < j1; j += 256) {
            atomicAdd(&s_hist[to_ordered_f32(row[j]) >> kTopkShift], 1u);
        }
    } else {
        for (int j = j0 + tid; j < j1; j += 256) {
            atomicAdd(&s_hist[to_ordered_f32(row[j]) >> kTopkShift], 1u);
        }
    }
    __syncthreads();

    uint32_t* gh = g_hist + static_cast<size_t>(tok) * kTopkBins;
    for (int i = tid; i < kTopkBins; i += 256) {
        const uint32_t c = s_hist[i];
        if (c != 0u) {
            asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(&gh[i]), "r"(c) : "memory");
        }
    }
    __syncthreads();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");

    __shared__ bool is_last;
    if (tid == 0) {
        uint32_t prev = 0u;
        asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(&g_meta[tok * 8 + 3]) : "memory");
        is_last = (prev + 1u == static_cast<uint32_t>(grid_x));
    }
    __syncthreads();
    if (!is_last) return;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");

    __shared__ uint32_t s_wsum[8];
    uint32_t vals[8];
    uint32_t my_sum = 0u;
    const int b_hi = kTopkBins - 1 - tid * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = __ldcg(&gh[b_hi - i]);
        my_sum += vals[i];
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t incl = my_sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
        if (lane >= o) incl += v;
    }
    if (lane == 31) s_wsum[warp] = incl;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < 8) ? s_wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, w, o);
            if (lane >= o) w += v;
        }
        if (lane < 8) s_wsum[lane] = w;
    }
    __syncthreads();

    const uint32_t w_off = (warp > 0) ? s_wsum[warp - 1] : 0u;
    const uint32_t excl = w_off + incl - my_sum;
    const uint32_t end = w_off + incl;
    if (excl < static_cast<uint32_t>(topk) && end >= static_cast<uint32_t>(topk)) {
        uint32_t acc = excl;
        int i = 0;
        while (i < 7 && acc + vals[i] < static_cast<uint32_t>(topk)) {
            acc += vals[i];
            ++i;
        }
        g_meta[tok * 8 + 0] = static_cast<uint32_t>(b_hi - i);
        g_meta[tok * 8 + 1] = 0u;
        g_meta[tok * 8 + 2] = 0u;
        g_meta[tok * 8 + 3] = 0u;
        g_meta[tok * 8 + 4] = 0xFFFFFFFFu;
        g_meta[tok * 8 + 5] = 0u;
    }
}

// Stage 4c: Parallel multi-CTA 11-bit radix Top-K pass 2 (emit > threshold, gather ties, exact 21-bit refinement).
__device__ void dsa_indexer_topk_emit_p2_stage(
    int blk_x,
    int grid_x,
    int tok,
    int tid,
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ seq_lens,
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_meta,
    int32_t* __restrict__ g_ties,
    int32_t* __restrict__ topk_indices,
    int max_seq_len,
    int topk) {
    const int seq_len = seq_lens[tok];
    int32_t* dst = topk_indices + static_cast<size_t>(tok) * topk;
    if (seq_len <= topk) {
        if (blk_x == 0) {
            for (int i = tid; i < topk; i += 256) {
                dst[i] = (i < seq_len) ? i : -1;
            }
        }
        return;
    }

    const float* row = scores_in + static_cast<size_t>(tok) * max_seq_len;
    const uint32_t b_thr = __ldcg(&g_meta[tok * 8 + 0]);
    int32_t* ties = g_ties + static_cast<size_t>(tok) * kTopkTieCap;

    if (blk_x == 0) {
        uint32_t* gh = g_hist + static_cast<size_t>(tok) * kTopkBins;
        for (int i = tid; i < kTopkBins; i += 256) gh[i] = 0u;
    }

    bool tie_full = false;
    uint32_t t_min = 0xFFFFFFFFu;
    uint32_t t_max = 0u;
    auto handle_elem = [&](int j, float val) {
        const uint32_t key = to_ordered_f32(val);
        const uint32_t bin = key >> kTopkShift;
        if (bin > b_thr) {
            uint32_t p = 0u;
            asm volatile("atom.relaxed.gpu.add.u32 %0, [%1], 1;" : "=r"(p) : "l"(&g_meta[tok * 8 + 1]) : "memory");
            if (p < static_cast<uint32_t>(topk)) dst[p] = j;
        } else if (bin == b_thr) {
            t_min = min(t_min, key);
            t_max = max(t_max, key);
            if (!tie_full) {
                uint32_t p = 0u;
                asm volatile("atom.relaxed.gpu.add.u32 %0, [%1], 1;" : "=r"(p) : "l"(&g_meta[tok * 8 + 2]) : "memory");
                if (p < static_cast<uint32_t>(kTopkTieCap)) ties[p] = j;
                else tie_full = true;
            }
        }
    };

    const int chunk = (seq_len + grid_x - 1) / grid_x;
    const int j0 = blk_x * chunk;
    const int j1 = min(seq_len, j0 + chunk);
    if (((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) && ((j0 & 3) == 0)) {
        const int j1_v = j1 & ~3;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int j4 = (j0 >> 2) + tid; j4 < (j1_v >> 2); j4 += 256) {
            const float4 v = __ldg(row4 + j4);
            const int jb = j4 << 2;
            handle_elem(jb + 0, v.x);
            handle_elem(jb + 1, v.y);
            handle_elem(jb + 2, v.z);
            handle_elem(jb + 3, v.w);
        }
        for (int j = j1_v + tid; j < j1; j += 256) handle_elem(j, row[j]);
    } else {
        for (int j = j0 + tid; j < j1; j += 256) handle_elem(j, row[j]);
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        t_min = min(t_min, __shfl_xor_sync(0xFFFFFFFFu, t_min, o));
        t_max = max(t_max, __shfl_xor_sync(0xFFFFFFFFu, t_max, o));
    }
    __shared__ uint32_t s_min[8];
    __shared__ uint32_t s_max[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_min[warp] = t_min;
        s_max[warp] = t_max;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t wmin = (lane < 8) ? s_min[lane] : 0xFFFFFFFFu;
        uint32_t wmax = (lane < 8) ? s_max[lane] : 0u;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            wmin = min(wmin, __shfl_xor_sync(0xFFFFFFFFu, wmin, o));
            wmax = max(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, o));
        }
        if (lane == 0 && wmin <= wmax) {
            asm volatile("red.relaxed.gpu.global.min.u32 [%0], %1;" :: "l"(&g_meta[tok * 8 + 4]), "r"(wmin) : "memory");
            asm volatile("red.relaxed.gpu.global.max.u32 [%0], %1;" :: "l"(&g_meta[tok * 8 + 5]), "r"(wmax) : "memory");
        }
    }
    __syncthreads();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");

    __shared__ bool is_last;
    if (tid == 0) {
        uint32_t prev = 0u;
        asm volatile("atom.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(&g_meta[tok * 8 + 3]) : "memory");
        is_last = (prev + 1u == static_cast<uint32_t>(grid_x));
    }
    __syncthreads();
    if (!is_last) return;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_count;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_done;
    __shared__ int32_t s_dst[2048];
    __shared__ uint32_t s_bits[4096];

    const uint32_t cnt_gt = __ldcg(&g_meta[tok * 8 + 1]);
    const uint32_t raw_ties = __ldcg(&g_meta[tok * 8 + 2]);
    const uint32_t min_tie = __ldcg(&g_meta[tok * 8 + 4]);
    const uint32_t max_tie = __ldcg(&g_meta[tok * 8 + 5]);
    if (tid == 0) g_meta[tok * 8 + 3] = 0u;
    if (cnt_gt >= static_cast<uint32_t>(topk)) {
        for (int i = tid; i < topk; i += 256) s_dst[i] = __ldcg(&dst[i]);
        __syncthreads();
        bitset_sort_asc_256(s_dst, s_bits, s_wsum, topk, seq_len, tid, dst);
        return;
    }

    uint32_t remaining = static_cast<uint32_t>(topk) - cnt_gt;
    const bool overflow = (raw_ties > static_cast<uint32_t>(kTopkTieCap));
    if (!overflow && raw_ties <= remaining) {
        for (uint32_t i = tid; i < cnt_gt; i += 256) s_dst[i] = __ldcg(&dst[i]);
        for (uint32_t i = tid; i < raw_ties; i += 256) s_dst[cnt_gt + i] = __ldcg(&ties[i]);
        __syncthreads();
        bitset_sort_asc_256(s_dst, s_bits, s_wsum, static_cast<int>(cnt_gt + raw_ties), seq_len, tid, dst);
        return;
    }
    // Deterministic uniform-tie overflow fast path (e.g., exact 0.0f ReLU ties in MTP draft at 128K).
    if (min_tie == max_tie) {
        for (uint32_t i = tid; i < cnt_gt; i += 256) s_dst[i] = __ldcg(&dst[i]);
        if (tid == 0) s_count = cnt_gt;
        __syncthreads();
        emit_ascending_matches_256(seq_len, topk, tid, &s_count, s_wsum, s_dst,
                                   [&](int j) { return to_ordered_f32(row[j]) == min_tie; });
        bitset_sort_asc_256(s_dst, s_bits, s_wsum, topk, seq_len, tid, dst);
        return;
    }

    if (tid == 0) {
        s_prefix = (b_thr << kTopkShift);
        s_done = 0u;
    }
    __syncthreads();

    const int shifts[3] = {13, 5, 0};
    const uint32_t pmasks[3] = {~0u << 21, ~0u << 13, ~0u << 5};
    const uint32_t bmasks[3] = {0xFFu, 0xFFu, 0x1Fu};
    const bool aligned_row = ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u);
    const int seq4 = seq_len >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int pass = 0; pass < 3; ++pass) {
        s_hist[tid] = 0u;
        __syncthreads();
        const int sh = shifts[pass];
        const uint32_t pm = pmasks[pass];
        const uint32_t bm = bmasks[pass];
        const uint32_t tp = s_prefix;
        if (!overflow) {
            for (uint32_t i = tid; i < raw_ties; i += 256) {
                const uint32_t key = to_ordered_f32(row[__ldcg(&ties[i])]);
                if ((key & pm) == tp) atomicAdd(&s_hist[(key >> sh) & bm], 1u);
            }
        } else if (aligned_row) {
            for (int j4 = tid; j4 < seq4; j4 += 256) {
                const float4 v = __ldg(row4 + j4);
                const uint32_t k0 = to_ordered_f32(v.x); if ((k0 & pm) == tp) atomicAdd(&s_hist[(k0 >> sh) & bm], 1u);
                const uint32_t k1 = to_ordered_f32(v.y); if ((k1 & pm) == tp) atomicAdd(&s_hist[(k1 >> sh) & bm], 1u);
                const uint32_t k2 = to_ordered_f32(v.z); if ((k2 & pm) == tp) atomicAdd(&s_hist[(k2 >> sh) & bm], 1u);
                const uint32_t k3 = to_ordered_f32(v.w); if ((k3 & pm) == tp) atomicAdd(&s_hist[(k3 >> sh) & bm], 1u);
            }
            for (int j = (seq4 << 2) + tid; j < seq_len; j += 256) {
                const uint32_t key = to_ordered_f32(row[j]);
                if ((key & pm) == tp) atomicAdd(&s_hist[(key >> sh) & bm], 1u);
            }
        } else {
            for (int j = tid; j < seq_len; j += 256) {
                const uint32_t key = to_ordered_f32(row[j]);
                if ((key & pm) == tp) atomicAdd(&s_hist[(key >> sh) & bm], 1u);
            }
        }
        __syncthreads();
        if (tid < 32) {
            uint32_t b[8];
            uint32_t s = 0u;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                b[j] = s_hist[255 - 8 * tid - j];
                s += b[j];
            }
            uint32_t incl = s;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
                if (tid >= o) incl += v;
            }
            const uint32_t excl = incl - s;
            if (excl < remaining && incl >= remaining) {
                uint32_t acc = excl;
                int j = 0;
                while (j < 7 && acc + b[j] < remaining) {
                    acc += b[j];
                    ++j;
                }
                s_prefix = tp | (static_cast<uint32_t>(255 - 8 * tid - j) << sh);
                s_count = remaining - acc;
                if (b[j] == remaining - acc && pass < 2) s_done = 1u;
            }
        }
        __syncthreads();
        if (s_done != 0u) break;
        remaining = s_count;
    }

    const uint32_t thr = s_prefix;
    for (uint32_t i = tid; i < cnt_gt; i += 256) s_dst[i] = __ldcg(&dst[i]);
    __syncthreads();
    if (tid == 0) s_count = cnt_gt;
    __syncthreads();
    if (!overflow) {
        for (uint32_t i = tid; i < raw_ties; i += 256) {
            const int32_t idx = __ldcg(&ties[i]);
            if (to_ordered_f32(row[idx]) > thr) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < static_cast<uint32_t>(topk)) s_dst[p] = idx;
            }
        }
        __syncthreads();
    } else if (aligned_row) {
        for (int j4 = tid; j4 < seq4; j4 += 256) {
            const float4 v = __ldg(row4 + j4);
            const int jb = j4 << 2;
            const uint32_t k0 = to_ordered_f32(v.x); if ((k0 >> kTopkShift) == b_thr && k0 > thr) { const uint32_t p = atomicAdd(&s_count, 1u); if (p < static_cast<uint32_t>(topk)) s_dst[p] = jb + 0; }
            const uint32_t k1 = to_ordered_f32(v.y); if ((k1 >> kTopkShift) == b_thr && k1 > thr) { const uint32_t p = atomicAdd(&s_count, 1u); if (p < static_cast<uint32_t>(topk)) s_dst[p] = jb + 1; }
            const uint32_t k2 = to_ordered_f32(v.z); if ((k2 >> kTopkShift) == b_thr && k2 > thr) { const uint32_t p = atomicAdd(&s_count, 1u); if (p < static_cast<uint32_t>(topk)) s_dst[p] = jb + 2; }
            const uint32_t k3 = to_ordered_f32(v.w); if ((k3 >> kTopkShift) == b_thr && k3 > thr) { const uint32_t p = atomicAdd(&s_count, 1u); if (p < static_cast<uint32_t>(topk)) s_dst[p] = jb + 3; }
        }
        for (int j = (seq4 << 2) + tid; j < seq_len; j += 256) {
            const uint32_t key = to_ordered_f32(row[j]);
            if ((key >> kTopkShift) == b_thr && key > thr) { const uint32_t p = atomicAdd(&s_count, 1u); if (p < static_cast<uint32_t>(topk)) s_dst[p] = j; }
        }
        __syncthreads();
    } else {
        for (int j = tid; j < seq_len; j += 256) {
            const uint32_t key = to_ordered_f32(row[j]);
            if ((key >> kTopkShift) == b_thr && key > thr) {
                const uint32_t p = atomicAdd(&s_count, 1u);
                if (p < static_cast<uint32_t>(topk)) s_dst[p] = j;
            }
        }
        __syncthreads();
    }
    emit_ascending_matches_256(seq_len, topk, tid, &s_count, s_wsum, s_dst,
                               [&](int j) { return to_ordered_f32(row[j]) == thr; });
    bitset_sort_asc_256(s_dst, s_bits, s_wsum, topk, seq_len, tid, dst);
}

// Tensor-Core Flash-DSA Sparse NoPE MQA prefill stage (1 block/token, 4 warps = 128 threads, 32-key KV tile):
__device__ __forceinline__ float halfwarp16_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float halfwarp16_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t e2) {
    uint32_t out;
    asm volatile("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(out) : "h"(e2));
    return out;
}

// QK^T runs directly on raw 528B E4M3 K cache via `mma.m16n8k32.f32.e4m3.e4m3.f32`,
// and PV runs via prescaled softmax weights + hardware `cvt.rn.f16x2.e4m3x2` + `mma.m16n8k16.f32.f16.f16.f32`.
// TILE_K = 16 keeps SMEM at 16.2 KB for high occupancy and L2-cached KV reads (`__ldg`).
__device__ __forceinline__ void dsa_cp_async_ca_16(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src_gmem));
#else
    *reinterpret_cast<uint4*>(dst_smem) = __ldg(reinterpret_cast<const uint4*>(src_gmem));
#endif
}

__device__ __forceinline__ void dsa_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void dsa_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ void dsa_sparse_mqa_tc_fp8_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk,
    int n_heads,
    int q_stride = 0) {
    __shared__ __align__(16) uint32_t s_q[kMqaHeads][68];
    __shared__ float s_qs[kMqaHeads][2];
    __shared__ __align__(16) uint32_t s_kv[32][136];
    __shared__ __align__(16) float s_scores[2][kMqaHeads][33];
    __shared__ __align__(16) __half s_p[2][kMqaHeads][32];
    __shared__ int32_t s_slots[32];
    __shared__ float s_m[kMqaHeads];
    __shared__ float s_l[kMqaHeads];
    __shared__ float s_alpha[kMqaHeads];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int qs = (q_stride > 0) ? q_stride : (n_heads * kMqaDim);

    for (int h = warp; h < kMqaHeads; h += 8) {
        if (h < n_heads) {
            const __nv_bfloat16* qr = q_mqa + static_cast<size_t>(tok) * qs + static_cast<size_t>(h) * kMqaDim;
            for (int half = 0; half < 2; ++half) {
                const uint2 raw = *reinterpret_cast<const uint2*>(qr + half * 128 + lane * 4);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                const float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                const float inv = 1.0f / sc;
                const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3));
                const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3));
                s_q[h][half * 32 + lane] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                if (lane == 0) s_qs[h][half] = sc * kMqaScale;
            }
        } else {
            s_q[h][lane] = 0u;
            s_q[h][32 + lane] = 0u;
            if (lane == 0) { s_qs[h][0] = 0.0f; s_qs[h][1] = 0.0f; }
        }
    }
    if (tid < kMqaHeads) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
    };

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;
    const int p_grp = warp >> 2;
    const int v_byte_base = 256 + warp * 32;
    const uint8_t* kv_bytes = reinterpret_cast<const uint8_t*>(s_kv);
    constexpr int kRowB = 136 * 4;

    for (int base = 0; base < topk; base += 32) {
        const int tile_n = min(32, topk - base);
        if (tid < 32) s_slots[tid] = (tid < tile_n) ? sel[base + tid] : -1;
        __syncthreads();
        if (s_slots[0] < 0) break;

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int k = warp + r * 8;
            const int32_t sl = (k < tile_n) ? s_slots[k] : -1;
            if (sl >= 0) {
                const uint8_t* src = kv_cache_528 + static_cast<size_t>(sl) * kKvCacheBytes;
                dsa_cp_async_ca_16(&s_kv[k][lane * 4], src + lane * 16);
                if (lane == 0) dsa_cp_async_ca_16(&s_kv[k][128], src + 512);
            } else {
                *reinterpret_cast<uint4*>(&s_kv[k][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
                if (lane == 0) *reinterpret_cast<uint4*>(&s_kv[k][128]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dsa_cp_commit();
        dsa_cp_wait<0>();
        __syncthreads();

        const int kg = warp >> 2;
        const int k_base = (warp & 3) * 8;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t* ql0 = s_q[group] + kg * 32;
        const uint32_t* qh0 = s_q[group + 8] + kg * 32;
        const int kb = k_base + group;
        const bool kb_ok = (kb < tile_n && s_slots[kb] >= 0);
        const uint32_t* kr = s_kv[kb] + kg * 32;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t af[4] = {ql0[ks * 8 + tig], qh0[ks * 8 + tig], ql0[ks * 8 + 4 + tig], qh0[ks * 8 + 4 + tig]};
            const uint32_t b0 = kb_ok ? kr[ks * 8 + tig] : 0u;
            const uint32_t b1 = kb_ok ? kr[ks * 8 + 4 + tig] : 0u;
            mma_e4m3_m16n8k32(sc, af, b0, b1);
        }

        const int kc0 = k_base + tig * 2;
        const int kc1 = kc0 + 1;
        const bool v0 = (kc0 < tile_n && s_slots[kc0] >= 0);
        const bool v1 = (kc1 < tile_n && s_slots[kc1] >= 0);
        const float sk0 = v0 ? __uint_as_float(s_kv[kc0][128 + kg]) : 0.0f;
        const float sk1 = v1 ? __uint_as_float(s_kv[kc1][128 + kg]) : 0.0f;
        s_scores[kg][group    ][kc0] = v0 ? (sc[0] * s_qs[group    ][kg] * sk0) : -INFINITY;
        s_scores[kg][group    ][kc1] = v1 ? (sc[1] * s_qs[group    ][kg] * sk1) : -INFINITY;
        s_scores[kg][group + 8][kc0] = v0 ? (sc[2] * s_qs[group + 8][kg] * sk0) : -INFINITY;
        s_scores[kg][group + 8][kc1] = v1 ? (sc[3] * s_qs[group + 8][kg] * sk1) : -INFINITY;
        __syncthreads();

        const bool k_ok = (lane < tile_n && s_slots[lane] >= 0);
        const float sv0_l = k_ok ? __uint_as_float(s_kv[lane][130]) : 0.0f;
        const float sv1_l = k_ok ? __uint_as_float(s_kv[lane][131]) : 0.0f;
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int h = iter * 8 + warp;
            const float scv = k_ok ? (s_scores[0][h][lane] + s_scores[1][h][lane]) : -INFINITY;
            const float tmax = warp_reduce_max(scv);
            const float old_m = s_m[h];
            const float new_m = fmaxf(old_m, tmax);
            const float alpha = (old_m == -INFINITY) ? 0.0f : ((new_m == -INFINITY) ? 1.0f : __expf(old_m - new_m));
            const float p = (scv > -1e30f && new_m > -1e30f) ? __expf(scv - new_m) : 0.0f;
            const float psum = warp_reduce_sum(p);
            if (lane == 0) {
                s_m[h] = new_m;
                s_l[h] = fmaf(s_l[h], alpha, psum);
                s_alpha[h] = alpha;
            }
            s_p[0][h][lane] = __float2half(p * sv0_l);
            s_p[1][h][lane] = __float2half(p * sv1_l);
        }
        __syncthreads();

        const float al0 = s_alpha[group];
        const float al1 = s_alpha[group + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] *= al0;
            o_acc[nt][1] *= al0;
            o_acc[nt][2] *= al1;
            o_acc[nt][3] *= al1;
        }

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k0 = kh * 16 + 2 * tig;
            const int k1 = k0 + 1;
            const int k2 = k0 + 8;
            const int k3 = k2 + 1;
            const uint32_t af[4] = {
                *reinterpret_cast<const uint32_t*>(&s_p[p_grp][group    ][k0]),
                *reinterpret_cast<const uint32_t*>(&s_p[p_grp][group + 8][k0]),
                *reinterpret_cast<const uint32_t*>(&s_p[p_grp][group    ][k2]),
                *reinterpret_cast<const uint32_t*>(&s_p[p_grp][group + 8][k2]),
            };
            const uint8_t* rk0 = kv_bytes + k0 * kRowB + v_byte_base;
            const uint8_t* rk1 = kv_bytes + k1 * kRowB + v_byte_base;
            const uint8_t* rk2 = kv_bytes + k2 * kRowB + v_byte_base;
            const uint8_t* rk3 = kv_bytes + k3 * kRowB + v_byte_base;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int dc = nt * 8 + group;
                const uint16_t e0 = static_cast<uint16_t>(rk0[dc]) | (static_cast<uint16_t>(rk1[dc]) << 8);
                const uint16_t e1 = static_cast<uint16_t>(rk2[dc]) | (static_cast<uint16_t>(rk3[dc]) << 8);
                mma_f16_m16n8k16(o_acc[nt], af, cvt_e4m3x2_to_f16x2(e0), cvt_e4m3x2_to_f16x2(e1));
            }
        }
        __syncthreads();
    }

    const float inv0 = (s_l[group] > 0.0f) ? (1.0f / s_l[group]) : 0.0f;
    const float inv1 = (s_l[group + 8] > 0.0f) ? (1.0f / s_l[group + 8]) : 0.0f;
    if (group < n_heads) {
        __nv_bfloat16* dst0 = out + (static_cast<size_t>(tok) * n_heads + group) * kMqaDim + warp * 32;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dst0[nt * 8 + tig * 2 + 0] = __float2bfloat16(o_acc[nt][0] * inv0);
            dst0[nt * 8 + tig * 2 + 1] = __float2bfloat16(o_acc[nt][1] * inv0);
        }
    }
    if (group + 8 < n_heads) {
        __nv_bfloat16* dst1 = out + (static_cast<size_t>(tok) * n_heads + group + 8) * kMqaDim + warp * 32;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dst1[nt * 8 + tig * 2 + 0] = __float2bfloat16(o_acc[nt][2] * inv1);
            dst1[nt * 8 + tig * 2 + 1] = __float2bfloat16(o_acc[nt][3] * inv1);
        }
    }
}

__device__ void dsa_sparse_mqa_shared16_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk,
    int n_heads,
    int q_stride = 0) {
    // 16 KV rows x 528 B = 8,448 B SMEM (aligned to 544 B/row for bank-conflict-free access -> 8,704 B)
    __shared__ __align__(16) uint32_t s_kv[kMqaKvTile][136];  // 132 u32 (528 B) + 4 pad
    __shared__ int32_t s_slots[kMqaKvTile];

    const int warp = tid >> 5;  // Q head 0..n_heads-1 (all 16 warps cooperatively load s_kv)
    const int lane = tid & 31;
    const int c0 = lane * 4;        // [0..127] (group 0)
    const int c1 = 128 + lane * 4;  // [128..255] (group 1)
    const bool head_active = (warp < n_heads);
    const int qs = (q_stride > 0) ? q_stride : (n_heads * kMqaDim);

    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f, q4 = 0.f, q5 = 0.f, q6 = 0.f, q7 = 0.f;
    if (head_active) {
        const __nv_bfloat16* q_row = q_mqa + static_cast<size_t>(tok) * qs + static_cast<size_t>(warp) * kMqaDim;
        q0 = __bfloat162float(q_row[c0 + 0]) * kMqaScale;
        q1 = __bfloat162float(q_row[c0 + 1]) * kMqaScale;
        q2 = __bfloat162float(q_row[c0 + 2]) * kMqaScale;
        q3 = __bfloat162float(q_row[c0 + 3]) * kMqaScale;
        q4 = __bfloat162float(q_row[c1 + 0]) * kMqaScale;
        q5 = __bfloat162float(q_row[c1 + 1]) * kMqaScale;
        q6 = __bfloat162float(q_row[c1 + 2]) * kMqaScale;
        q7 = __bfloat162float(q_row[c1 + 3]) * kMqaScale;
    }

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    for (int base = 0; base < topk; base += kMqaKvTile) {
        const int tile_n = min(kMqaKvTile, topk - base);
        if (tid < kMqaKvTile) {
            s_slots[tid] = (tid < tile_n) ? sel[base + tid] : -1;
        }
        __syncthreads();

        // Warp w loads KV slot w (132 u32 = 528 B) once via coalesced __ldcs!
        const int32_t my_slot = s_slots[warp];
        if (my_slot >= 0) {
            const uint4* src16 = reinterpret_cast<const uint4*>(
                kv_cache_528 + static_cast<size_t>(my_slot) * kKvCacheBytes);
            uint4* dst16 = reinterpret_cast<uint4*>(s_kv[warp]);
            dst16[lane] = __ldcs(src16 + lane);
            if (lane == 0) dst16[32] = __ldcs(src16 + 32);
        }
        __syncthreads();

        bool saw_end = false;
        for (int k = 0; k < tile_n; ++k) {
            if (s_slots[k] < 0) { saw_end = true; break; }
            const uint32_t* row32 = s_kv[k];
            const float sk0 = __uint_as_float(row32[128]);
            const float sk1 = __uint_as_float(row32[129]);
            const float sv0 = __uint_as_float(row32[130]);
            const float sv1 = __uint_as_float(row32[131]);

            const float4 kf0 = e4m3x4_to_f4(row32[lane]);
            const float4 kf1 = e4m3x4_to_f4(row32[32 + lane]);

            const float dot = (q0 * kf0.x + q1 * kf0.y + q2 * kf0.z + q3 * kf0.w) * sk0 +
                              (q4 * kf1.x + q5 * kf1.y + q6 * kf1.z + q7 * kf1.w) * sk1;
            const float score = warp_reduce_sum(dot);

            if (score > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
                const float4 vf0 = e4m3x4_to_f4(row32[64 + lane]);
                const float4 vf1 = e4m3x4_to_f4(row32[96 + lane]);
                a0 = fmaf(a0, alpha, sv0 * vf0.x);
                a1 = fmaf(a1, alpha, sv0 * vf0.y);
                a2 = fmaf(a2, alpha, sv0 * vf0.z);
                a3 = fmaf(a3, alpha, sv0 * vf0.w);
                a4 = fmaf(a4, alpha, sv1 * vf1.x);
                a5 = fmaf(a5, alpha, sv1 * vf1.y);
                a6 = fmaf(a6, alpha, sv1 * vf1.z);
                a7 = fmaf(a7, alpha, sv1 * vf1.w);
                l_sum = fmaf(l_sum, alpha, 1.0f);
                m_max = score;
            } else if (score > m_max - 18.0f) {
                const float beta = __expf(score - m_max);
                const float bv0 = beta * sv0;
                const float bv1 = beta * sv1;
                const float4 vf0 = e4m3x4_to_f4(row32[64 + lane]);
                const float4 vf1 = e4m3x4_to_f4(row32[96 + lane]);
                a0 = fmaf(bv0, vf0.x, a0);
                a1 = fmaf(bv0, vf0.y, a1);
                a2 = fmaf(bv0, vf0.z, a2);
                a3 = fmaf(bv0, vf0.w, a3);
                a4 = fmaf(bv1, vf1.x, a4);
                a5 = fmaf(bv1, vf1.y, a5);
                a6 = fmaf(bv1, vf1.z, a6);
                a7 = fmaf(bv1, vf1.w, a7);
                l_sum += beta;
            }
        }
        if (saw_end) break;
        if (base + kMqaKvTile < topk) __syncthreads();
    }

    if (!head_active) return;
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16* dst = out + (static_cast<size_t>(tok) * n_heads + warp) * kMqaDim;
    dst[c0 + 0] = __float2bfloat16(a0 * inv_l);
    dst[c0 + 1] = __float2bfloat16(a1 * inv_l);
    dst[c0 + 2] = __float2bfloat16(a2 * inv_l);
    dst[c0 + 3] = __float2bfloat16(a3 * inv_l);
    dst[c1 + 0] = __float2bfloat16(a4 * inv_l);
    dst[c1 + 1] = __float2bfloat16(a5 * inv_l);
    dst[c1 + 2] = __float2bfloat16(a6 * inv_l);
    dst[c1 + 3] = __float2bfloat16(a7 * inv_l);
}

// Stage 5b: 8-way Split-K FlashDecoding for small decode windows (T < 16):
// 1 block per (tok, head, split) -> 128 CTAs at T=1, 512 CTAs at T=4, 0 barriers inside KV loop!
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
    int topk,
    int n_heads,
    int q_stride = 0) {
    __shared__ float s_m[kSplitWarps];
    __shared__ float s_l[kSplitWarps];
    __shared__ float s_acc[kSplitWarps][kMqaDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * 4;
    const int c1 = 128 + lane * 4;
    const int qs = (q_stride > 0) ? q_stride : (n_heads * kMqaDim);

    const __nv_bfloat16* q_ptr = q_mqa + static_cast<size_t>(tok) * qs + static_cast<size_t>(head) * kMqaDim;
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

        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
            a0 = fmaf(a0, alpha, sv0 * vf0.x);
            a1 = fmaf(a1, alpha, sv0 * vf0.y);
            a2 = fmaf(a2, alpha, sv0 * vf0.z);
            a3 = fmaf(a3, alpha, sv0 * vf0.w);
            a4 = fmaf(a4, alpha, sv1 * vf1.x);
            a5 = fmaf(a5, alpha, sv1 * vf1.y);
            a6 = fmaf(a6, alpha, sv1 * vf1.z);
            a7 = fmaf(a7, alpha, sv1 * vf1.w);
            l_sum = fmaf(l_sum, alpha, 1.0f);
            m_max = score;
        } else {
            const float beta = __expf(score - m_max);
            const float bv0 = beta * sv0;
            const float bv1 = beta * sv1;
            a0 = fmaf(bv0, vf0.x, a0);
            a1 = fmaf(bv0, vf0.y, a1);
            a2 = fmaf(bv0, vf0.z, a2);
            a3 = fmaf(bv0, vf0.w, a3);
            a4 = fmaf(bv1, vf1.x, a4);
            a5 = fmaf(bv1, vf1.y, a5);
            a6 = fmaf(bv1, vf1.z, a6);
            a7 = fmaf(bv1, vf1.w, a7);
            l_sum += beta;
        }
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
    float* dst = split_buf + ((static_cast<size_t>(tok) * n_heads + head) * kDsaSplitK + split) * kDsaSplitRowFloats;
    dst[tid] = ga;
    if (tid == 0) {
        dst[kMqaDim] = gm;
        dst[kMqaDim + 1] = gl;
    }
}

// Stage 5c: Q-head-shared Split-K FlashDecoding for small decode windows (T <= 8):
// 16 warps share one coalesced uint4 KV tile read per split (cutting KV bandwidth by 16x while keeping exact BF16 Q math).
// DOUBLE_BUF=true overlaps the next 16-key random gather in registers behind the current tile's softmax.
template <int SPLITS, bool DOUBLE_BUF = false>
__device__ void dsa_sparse_mqa_shared16_splitk_stage(
    int tok,
    int split,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride = 0) {
    constexpr int kBufs = DOUBLE_BUF ? 2 : 1;
    __shared__ __align__(16) uint32_t s_kv[kBufs][kMqaKvTile][136];
    __shared__ int32_t s_slots[kBufs][kMqaKvTile];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = lane * 4;
    const int c1 = 128 + lane * 4;
    const bool head_active = (warp < n_heads);
    const int qs = (q_stride > 0) ? q_stride : (n_heads * kMqaDim);

    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f, q4 = 0.f, q5 = 0.f, q6 = 0.f, q7 = 0.f;
    if (head_active) {
        const __nv_bfloat16* q_row = q_mqa + static_cast<size_t>(tok) * qs + static_cast<size_t>(warp) * kMqaDim;
        q0 = __bfloat162float(q_row[c0 + 0]) * kMqaScale;
        q1 = __bfloat162float(q_row[c0 + 1]) * kMqaScale;
        q2 = __bfloat162float(q_row[c0 + 2]) * kMqaScale;
        q3 = __bfloat162float(q_row[c0 + 3]) * kMqaScale;
        q4 = __bfloat162float(q_row[c1 + 0]) * kMqaScale;
        q5 = __bfloat162float(q_row[c1 + 1]) * kMqaScale;
        q6 = __bfloat162float(q_row[c1 + 2]) * kMqaScale;
        q7 = __bfloat162float(q_row[c1 + 3]) * kMqaScale;
    }

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;
    const int per_split = ((topk + SPLITS - 1) / SPLITS + 15) & ~15;
    const int i_begin = split * per_split;
    const int i_end = min(topk, i_begin + per_split);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    auto process_tile = [&](int buf, int tile_n) -> bool {
        bool saw_end = false;
        for (int k = 0; k < tile_n; ++k) {
            if (s_slots[buf][k] < 0) { saw_end = true; break; }
            const uint32_t* row32 = s_kv[buf][k];
            const float sk0 = __uint_as_float(row32[128]);
            const float sk1 = __uint_as_float(row32[129]);
            const float sv0 = __uint_as_float(row32[130]);
            const float sv1 = __uint_as_float(row32[131]);

            const float4 kf0 = e4m3x4_to_f4(row32[lane]);
            const float4 kf1 = e4m3x4_to_f4(row32[32 + lane]);
            const float dot = (q0 * kf0.x + q1 * kf0.y + q2 * kf0.z + q3 * kf0.w) * sk0 +
                              (q4 * kf1.x + q5 * kf1.y + q6 * kf1.z + q7 * kf1.w) * sk1;
            const float score = warp_reduce_sum(dot);

            if (score > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
                const float4 vf0 = e4m3x4_to_f4(row32[64 + lane]);
                const float4 vf1 = e4m3x4_to_f4(row32[96 + lane]);
                a0 = fmaf(a0, alpha, sv0 * vf0.x);
                a1 = fmaf(a1, alpha, sv0 * vf0.y);
                a2 = fmaf(a2, alpha, sv0 * vf0.z);
                a3 = fmaf(a3, alpha, sv0 * vf0.w);
                a4 = fmaf(a4, alpha, sv1 * vf1.x);
                a5 = fmaf(a5, alpha, sv1 * vf1.y);
                a6 = fmaf(a6, alpha, sv1 * vf1.z);
                a7 = fmaf(a7, alpha, sv1 * vf1.w);
                l_sum = fmaf(l_sum, alpha, 1.0f);
                m_max = score;
            } else if (score > m_max - 18.0f) {
                const float beta = __expf(score - m_max);
                const float bv0 = beta * sv0;
                const float bv1 = beta * sv1;
                const float4 vf0 = e4m3x4_to_f4(row32[64 + lane]);
                const float4 vf1 = e4m3x4_to_f4(row32[96 + lane]);
                a0 = fmaf(bv0, vf0.x, a0);
                a1 = fmaf(bv0, vf0.y, a1);
                a2 = fmaf(bv0, vf0.z, a2);
                a3 = fmaf(bv0, vf0.w, a3);
                a4 = fmaf(bv1, vf1.x, a4);
                a5 = fmaf(bv1, vf1.y, a5);
                a6 = fmaf(bv1, vf1.z, a6);
                a7 = fmaf(bv1, vf1.w, a7);
                l_sum += beta;
            }
        }
        return saw_end;
    };

    if constexpr (DOUBLE_BUF) {
        const int n_tiles = (i_end > i_begin) ? ((i_end - i_begin + 15) / 16) : 0;
        if (n_tiles > 0) {
            int cur = 0;
            if (tid < kMqaKvTile) {
                const int idx = i_begin + tid;
                s_slots[0][tid] = (idx < i_end) ? sel[idx] : -1;
            }
            __syncthreads();
            const int32_t sl0 = s_slots[0][warp];
            if (sl0 >= 0) {
                const uint4* src16 = reinterpret_cast<const uint4*>(
                    kv_cache_528 + static_cast<size_t>(sl0) * kKvCacheBytes);
                uint4* dst16 = reinterpret_cast<uint4*>(s_kv[0][warp]);
                dst16[lane] = __ldcs(src16 + lane);
                if (lane == 0) dst16[32] = __ldcs(src16 + 32);
            }
            __syncthreads();
            for (int t = 0; t < n_tiles; ++t) {
                const int nxt = cur ^ 1;
                const bool has_nxt = (t + 1 < n_tiles);
                int32_t nsl = -1;
                uint4 pf0{}, pf1{};
                if (has_nxt) {
                    const int idx = i_begin + (t + 1) * kMqaKvTile + warp;
                    nsl = (idx < i_end) ? sel[idx] : -1;
                    if (nsl >= 0) {
                        const uint4* src16 = reinterpret_cast<const uint4*>(
                            kv_cache_528 + static_cast<size_t>(nsl) * kKvCacheBytes);
                        pf0 = __ldcs(src16 + lane);
                        if (lane == 0) pf1 = __ldcs(src16 + 32);
                    }
                }
                const int tile_n = min(kMqaKvTile, i_end - (i_begin + t * kMqaKvTile));
                const bool saw_end = process_tile(cur, tile_n);
                if (has_nxt) {
                    if (lane == 0) s_slots[nxt][warp] = nsl;
                    if (nsl >= 0) {
                        uint4* dst16 = reinterpret_cast<uint4*>(s_kv[nxt][warp]);
                        dst16[lane] = pf0;
                        if (lane == 0) dst16[32] = pf1;
                    }
                    __syncthreads();
                }
                if (saw_end) break;
                cur = nxt;
            }
        }
    } else {
        for (int base = i_begin; base < i_end; base += kMqaKvTile) {
            const int tile_n = min(kMqaKvTile, i_end - base);
            if (tid < kMqaKvTile) s_slots[0][tid] = (tid < tile_n) ? sel[base + tid] : -1;
            __syncthreads();
            const int32_t my_slot = s_slots[0][warp];
            if (my_slot >= 0) {
                const uint4* src16 = reinterpret_cast<const uint4*>(
                    kv_cache_528 + static_cast<size_t>(my_slot) * kKvCacheBytes);
                uint4* dst16 = reinterpret_cast<uint4*>(s_kv[0][warp]);
                dst16[lane] = __ldcs(src16 + lane);
                if (lane == 0) dst16[32] = __ldcs(src16 + 32);
            }
            __syncthreads();
            if (process_tile(0, tile_n)) break;
            if (base + kMqaKvTile < i_end) __syncthreads();
        }
    }

    if (!head_active) return;
    float* dst = split_buf + ((static_cast<size_t>(tok) * n_heads + warp) * SPLITS + split) * kDsaSplitRowFloats;
    dst[c0 + 0] = a0; dst[c0 + 1] = a1; dst[c0 + 2] = a2; dst[c0 + 3] = a3;
    dst[c1 + 0] = a4; dst[c1 + 1] = a5; dst[c1 + 2] = a6; dst[c1 + 3] = a7;
    if (lane == 0) {
        dst[kMqaDim] = m_max;
        dst[kMqaDim + 1] = l_sum;
    }
}

template <int SPLITS>
__device__ void dsa_sparse_mqa_reduce_n_stage(
    int tok,
    int head,
    int tid,
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    const float* base = split_buf + (static_cast<size_t>(tok) * n_heads + head) * SPLITS * kDsaSplitRowFloats;
    float gm = -INFINITY;
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        gm = fmaxf(gm, base[s * kDsaSplitRowFloats + kMqaDim]);
    }
    float gl = 0.0f;
    float ga = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        const float* row = base + s * kDsaSplitRowFloats;
        const float sl = row[kMqaDim + 1];
        if (sl > 0.0f) {
            const float fac = expf(row[kMqaDim] - gm);
            gl = fmaf(sl, fac, gl);
            ga = fmaf(row[tid], fac, ga);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out[(static_cast<size_t>(tok) * n_heads + head) * kMqaDim + tid] = __float2bfloat16(ga * inv_l);
}

__device__ void dsa_sparse_mqa_reduce_stage(
    int tok,
    int head,
    int tid,
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_reduce_n_stage<kDsaSplitK>(tok, head, tid, split_buf, out, n_heads);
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
    int kv_stride,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ kv_cache_528) {
    dsa_kv_write_528_stage(blockIdx.x, threadIdx.x, k_mqa, v_mqa, kv_stride, slot_mapping, kv_cache_528);
}

extern "C" __global__ __launch_bounds__(288, 2) void dsa_kv_and_indexer_prep_528_kernel(
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    int kv_stride,
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ kv_cache_528,
    uint8_t* __restrict__ q_idx_fp8,
    float* __restrict__ w_eff_out,
    uint8_t* __restrict__ idx_k_cache_132,
    float k_norm_eps,
    float amax_floor) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 160) {
        dsa_indexer_prep_cache_stage(
            static_cast<int>(blockIdx.x), tid, q_idx, k_idx, w_idx, k_norm_w, k_norm_b,
            slot_mapping, q_idx_fp8, w_eff_out, idx_k_cache_132, k_norm_eps, amax_floor);
    } else {
        dsa_kv_write_528_stage(
            static_cast<int>(blockIdx.x), tid - 160, k_mqa, v_mqa, kv_stride, slot_mapping, kv_cache_528);
    }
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

extern "C" __global__ __launch_bounds__(128, 4) void dsa_indexer_score_tc_kernel(
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache_132,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int num_tokens,
    int max_seq_len) {
    dsa_indexer_score_tc_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        q_idx_fp8, w_eff, idx_k_cache_132, seq_lens, scores_out, num_tokens, max_seq_len);
}

extern "C" __global__ __launch_bounds__(128, 6) void dsa_indexer_score_smallt_t4_kernel(
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache_132,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int num_tokens,
    int max_seq_len) {
    dsa_indexer_score_smallt_stage<4>(
        static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), static_cast<int>(threadIdx.x),
        q_idx_fp8, w_eff, idx_k_cache_132, seq_lens, scores_out, num_tokens, max_seq_len);
}

extern "C" __global__ __launch_bounds__(128, 6) void dsa_indexer_score_smallt_t8_kernel(
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    const uint8_t* __restrict__ idx_k_cache_132,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int num_tokens,
    int max_seq_len) {
    dsa_indexer_score_smallt_stage<8>(
        static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), static_cast<int>(threadIdx.x),
        q_idx_fp8, w_eff, idx_k_cache_132, seq_lens, scores_out, num_tokens, max_seq_len);
}

extern "C" __global__ __launch_bounds__(256) void dsa_indexer_topk_hist_p1_kernel(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ seq_lens,
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_meta,
    int max_seq_len,
    int topk) {
    dsa_indexer_topk_hist_p1_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), static_cast<int>(blockIdx.y),
        static_cast<int>(threadIdx.x), scores_in, seq_lens, g_hist, g_meta, max_seq_len, topk);
}

extern "C" __global__ __launch_bounds__(256) void dsa_indexer_topk_emit_p2_kernel(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ seq_lens,
    uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ g_meta,
    int32_t* __restrict__ g_ties,
    int32_t* __restrict__ topk_indices,
    int max_seq_len,
    int topk) {
    dsa_indexer_topk_emit_p2_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), static_cast<int>(blockIdx.y),
        static_cast<int>(threadIdx.x), scores_in, seq_lens, g_hist, g_meta, g_ties, topk_indices, max_seq_len, topk);
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_sparse_mqa_shared16_s64_db_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_shared16_splitk_stage<64, true>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        q_mqa, kv_cache_528, topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_sparse_mqa_shared16_s48_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_shared16_splitk_stage<48, true>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        q_mqa, kv_cache_528, topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_sparse_mqa_shared16_s32_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_shared16_splitk_stage<32, false>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        q_mqa, kv_cache_528, topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_sparse_mqa_shared16_s24_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_shared16_splitk_stage<24, false>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        q_mqa, kv_cache_528, topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(256) void dsa_sparse_mqa_reduce_s64_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_reduce_n_stage<64>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        split_buf, out, n_heads);
}

extern "C" __global__ __launch_bounds__(256) void dsa_sparse_mqa_reduce_s48_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_reduce_n_stage<48>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        split_buf, out, n_heads);
}

extern "C" __global__ __launch_bounds__(256) void dsa_sparse_mqa_reduce_s32_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_reduce_n_stage<32>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        split_buf, out, n_heads);
}

extern "C" __global__ __launch_bounds__(256) void dsa_sparse_mqa_reduce_s24_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_reduce_n_stage<24>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        split_buf, out, n_heads);
}

extern "C" __global__ __launch_bounds__(256) void dsa_sparse_mqa_reduce_s16_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_reduce_n_stage<16>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        split_buf, out, n_heads);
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
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_shared16_stage(blockIdx.x, threadIdx.x, q_mqa, kv_cache_528, topk_indices, out, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(kSplitThreads) void dsa_sparse_mqa_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_splitk_stage(blockIdx.z, blockIdx.x, blockIdx.y, threadIdx.x, q_mqa, kv_cache_528, topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(256) void dsa_sparse_mqa_reduce_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_reduce_stage(blockIdx.y, blockIdx.x, threadIdx.x, split_buf, out, n_heads);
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
    cudaStream_t stream,
    int kv_stride) {
    if (num_tokens <= 0) return;
    dsa_kv_write_528_kernel<<<num_tokens, 128, 0, stream>>>(k_mqa, v_mqa, kv_stride, slot_mapping, kv_cache_528);
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    dsa_kv_and_indexer_prep_528_kernel<<<num_tokens, 288, 0, stream>>>(
        k_mqa, v_mqa, kv_stride, q_idx, k_idx, w_idx, k_norm_w, k_norm_b,
        slot_mapping, kv_cache_528, q_idx_fp8, w_eff_out, idx_k_cache_132, k_norm_eps, amax_floor);
}

void launch_dsa_indexer_score(
    const uint8_t* q_idx_fp8,
    const float* w_eff,
    const uint8_t* idx_k_cache_132,
    const int32_t* seq_lens,
    float* scores_out,
    int num_tokens,
    int max_seq_len,
    cudaStream_t stream,
    bool unify_t1) {
    if (num_tokens <= 0 || max_seq_len <= 0) return;
    if (num_tokens >= 16) {
        const dim3 grid((max_seq_len + 31) / 32, (num_tokens + 15) / 16);
        dsa_indexer_score_tc_kernel<<<grid, 128, 0, stream>>>(
            q_idx_fp8, w_eff, idx_k_cache_132, seq_lens, scores_out, num_tokens, max_seq_len);
        return;
    }
    if ((num_tokens >= 2 && num_tokens <= 8 && max_seq_len >= 2048) ||
        (num_tokens == 1 && (max_seq_len >= 32768 || (unify_t1 && max_seq_len >= 2048)))) {
        const int n_ktiles = (max_seq_len + 31) / 32;
        const unsigned grid_x = static_cast<unsigned>(n_ktiles < 384 ? n_ktiles : 384);
        if (num_tokens <= 4) {
            dsa_indexer_score_smallt_t4_kernel<<<grid_x, 128, 0, stream>>>(
                q_idx_fp8, w_eff, idx_k_cache_132, seq_lens, scores_out, num_tokens, max_seq_len);
        } else {
            dsa_indexer_score_smallt_t8_kernel<<<grid_x, 128, 0, stream>>>(
                q_idx_fp8, w_eff, idx_k_cache_132, seq_lens, scores_out, num_tokens, max_seq_len);
        }
        return;
    }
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
    cudaStream_t stream,
    void* topk_scratch) {
    if (num_tokens <= 0 || topk <= 0) return;
    if (topk_scratch != nullptr && num_tokens <= kDsaTopkMaxTokens && max_seq_len > 16384 && topk <= 2048) {
        uint8_t* base = static_cast<uint8_t*>(topk_scratch);
        uint32_t* g_hist = reinterpret_cast<uint32_t*>(base);
        const size_t hist_bytes = static_cast<size_t>(kDsaTopkMaxTokens) * kTopkBins * sizeof(uint32_t);
        uint32_t* g_meta = reinterpret_cast<uint32_t*>(base + hist_bytes);
        const size_t ties_off = ((hist_bytes + static_cast<size_t>(kDsaTopkMaxTokens) * 8u * sizeof(uint32_t)) + 127u) & ~static_cast<size_t>(127u);
        int32_t* g_ties = reinterpret_cast<int32_t*>(base + ties_off);
        const dim3 grid(48u, static_cast<unsigned>(num_tokens));
        dsa_indexer_topk_hist_p1_kernel<<<grid, 256, 0, stream>>>(
            scores_in, seq_lens, g_hist, g_meta, max_seq_len, topk);
        dsa_indexer_topk_emit_p2_kernel<<<grid, 256, 0, stream>>>(
            scores_in, seq_lens, g_hist, g_meta, g_ties, topk_indices, max_seq_len, topk);
        return;
    }
    dsa_indexer_topk_kernel<<<num_tokens, 256, 0, stream>>>(scores_in, seq_lens, topk_indices, max_seq_len, topk);
}

extern "C" __global__ __launch_bounds__(256, 3) void dsa_sparse_mqa_tc_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const uint8_t* __restrict__ kv_cache_528,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_tc_fp8_stage(static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x), q_mqa, kv_cache_528, topk_indices, out, topk, n_heads, q_stride);
}

void launch_dsa_sparse_mqa_attn(
    const __nv_bfloat16* q_mqa,
    const uint8_t* kv_cache_528,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch,
    int n_heads,
    int q_stride,
    bool compact_gpu) {
    if (num_tokens <= 0 || topk <= 0 || n_heads <= 0) return;
    if (split_scratch != nullptr && topk >= 256 && num_tokens <= 8 && n_heads <= kMqaHeads) {
        // Keep split-K reduction order identical across all solo/MTP decode window widths (T = 1..8)
        // so dynamic DraftPolicy / suffix window sizing never perturbs greedy outputs.
        if (compact_gpu) {
            const dim3 grid_split(48u, static_cast<unsigned>(num_tokens));
            dsa_sparse_mqa_shared16_s48_kernel<<<grid_split, kAttnThreads, 0, stream>>>(
                q_mqa, kv_cache_528, topk_indices, split_scratch, topk, n_heads, q_stride);
            const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
            dsa_sparse_mqa_reduce_s48_kernel<<<grid_red, 256, 0, stream>>>(split_scratch, out, n_heads);
            return;
        }
        const dim3 grid_split(64u, static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_shared16_s64_db_kernel<<<grid_split, kAttnThreads, 0, stream>>>(
            q_mqa, kv_cache_528, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_reduce_s64_kernel<<<grid_red, 256, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    if (split_scratch != nullptr && topk >= 256 && num_tokens <= 64) {
        const dim3 grid_split(static_cast<unsigned>(n_heads), kDsaSplitK, static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_splitk_kernel<<<grid_split, kSplitThreads, 0, stream>>>(
            q_mqa, kv_cache_528, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_reduce_kernel<<<grid_red, 256, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    if (num_tokens >= 16 && topk >= 64) {
        dsa_sparse_mqa_tc_fp8_kernel<<<num_tokens, 256, 0, stream>>>(q_mqa, kv_cache_528, topk_indices, out, topk, n_heads, q_stride);
        return;
    }
    dsa_sparse_mqa_attn_kernel<<<num_tokens, kAttnThreads, 0, stream>>>(q_mqa, kv_cache_528, topk_indices, out, topk, n_heads, q_stride);
}

namespace {

__device__ __forceinline__ int dsa_batch_session(const DsaBatchCaches& c, int tok) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 15; ++i) {
        if (i + 1 < c.n_sessions && tok >= c.row_end[i]) ++s;
    }
    return s;
}

}  // namespace

extern "C" __global__ __launch_bounds__(160) void dsa_indexer_prep_cache_batch_kernel(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ q_idx_fp8,
    float* __restrict__ w_eff_out,
    DsaBatchCaches caches,
    float k_norm_eps,
    float amax_floor) {
    const int tok = static_cast<int>(blockIdx.x);
    const int s = dsa_batch_session(caches, tok);
    dsa_indexer_prep_cache_stage(
        tok, threadIdx.x, q_idx, k_idx, w_idx, k_norm_w, k_norm_b,
        slot_mapping, q_idx_fp8, w_eff_out, caches.idx_k[s], k_norm_eps, amax_floor);
}

extern "C" __global__ __launch_bounds__(128) void dsa_kv_write_528_batch_kernel(
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    int kv_stride,
    const int32_t* __restrict__ slot_mapping,
    DsaBatchCaches caches) {
    const int tok = static_cast<int>(blockIdx.x);
    const int s = dsa_batch_session(caches, tok);
    dsa_kv_write_528_stage(tok, threadIdx.x, k_mqa, v_mqa, kv_stride, slot_mapping, caches.kv[s]);
}

extern "C" __global__ __launch_bounds__(288, 2) void dsa_kv_and_indexer_prep_528_batch_kernel(
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    int kv_stride,
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ k_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ k_norm_b,
    const int32_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ q_idx_fp8,
    float* __restrict__ w_eff_out,
    DsaBatchCaches caches,
    float k_norm_eps,
    float amax_floor) {
    const int tok = static_cast<int>(blockIdx.x);
    const int s = dsa_batch_session(caches, tok);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 160) {
        dsa_indexer_prep_cache_stage(
            tok, tid, q_idx, k_idx, w_idx, k_norm_w, k_norm_b,
            slot_mapping, q_idx_fp8, w_eff_out, caches.idx_k[s], k_norm_eps, amax_floor);
    } else {
        dsa_kv_write_528_stage(tok, tid - 160, k_mqa, v_mqa, kv_stride, slot_mapping, caches.kv[s]);
    }
}

extern "C" __global__ __launch_bounds__(128) void dsa_indexer_score_batch_kernel(
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    DsaBatchCaches caches,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int max_seq_len) {
    const int tok = static_cast<int>(blockIdx.y);
    const int s = dsa_batch_session(caches, tok);
    dsa_indexer_score_stage(
        tok, blockIdx.x, threadIdx.x, q_idx_fp8, w_eff, caches.idx_k[s], seq_lens, scores_out, max_seq_len);
}

extern "C" __global__ __launch_bounds__(kSplitThreads) void dsa_sparse_mqa_splitk_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    DsaBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    const int tok = static_cast<int>(blockIdx.z);
    const int s = dsa_batch_session(caches, tok);
    dsa_sparse_mqa_splitk_stage(tok, blockIdx.x, blockIdx.y, threadIdx.x, q_mqa, caches.kv[s], topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(kAttnThreads) void dsa_sparse_mqa_attn_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    DsaBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk,
    int n_heads,
    int q_stride) {
    const int tok = static_cast<int>(blockIdx.x);
    const int s = dsa_batch_session(caches, tok);
    dsa_sparse_mqa_shared16_stage(tok, threadIdx.x, q_mqa, caches.kv[s], topk_indices, out, topk, n_heads, q_stride);
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    dsa_indexer_prep_cache_batch_kernel<<<num_tokens, 160, 0, stream>>>(
        q_idx, k_idx, w_idx, k_norm_w, k_norm_b, slot_mapping,
        q_idx_fp8, w_eff_out, caches, k_norm_eps, amax_floor);
}

void launch_dsa_kv_write_528_batch(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    DsaBatchCaches caches,
    int num_tokens,
    cudaStream_t stream,
    int kv_stride) {
    if (num_tokens <= 0) return;
    dsa_kv_write_528_batch_kernel<<<num_tokens, 128, 0, stream>>>(k_mqa, v_mqa, kv_stride, slot_mapping, caches);
}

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
    cudaStream_t stream) {
    if (num_tokens <= 0) return;
    dsa_kv_and_indexer_prep_528_batch_kernel<<<num_tokens, 288, 0, stream>>>(
        k_mqa, v_mqa, kv_stride, q_idx, k_idx, w_idx, k_norm_w, k_norm_b,
        slot_mapping, q_idx_fp8, w_eff_out, caches, k_norm_eps, amax_floor);
}

extern "C" __global__ __launch_bounds__(128, 6) void dsa_indexer_score_smallt_batch_kernel(
    const uint8_t* __restrict__ q_idx_fp8,
    const float* __restrict__ w_eff,
    DsaBatchCaches caches,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int max_seq_len) {
    const int s = static_cast<int>(blockIdx.y);
    if (s >= caches.n_sessions) return;
    const int row_start = (s == 0) ? 0 : caches.row_end[s - 1];
    const int n_tok = caches.row_end[s] - row_start;
    if (n_tok <= 0) return;
    for (int off = 0; off < n_tok; off += 4) {
        const int cur = min(4, n_tok - off);
        const int r = row_start + off;
        dsa_indexer_score_smallt_stage<4>(
            static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), static_cast<int>(threadIdx.x),
            q_idx_fp8 + static_cast<size_t>(r) * (kIdxHeads * kIdxDim),
            w_eff + static_cast<size_t>(r) * kIdxHeads,
            caches.idx_k[s],
            seq_lens + r,
            scores_out + static_cast<size_t>(r) * max_seq_len,
            cur, max_seq_len);
        if (off + 4 < n_tok) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_sparse_mqa_shared16_s32_db_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    DsaBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    const int tok = static_cast<int>(blockIdx.y);
    const int s = dsa_batch_session(caches, tok);
    dsa_sparse_mqa_shared16_splitk_stage<32, true>(
        tok, static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        q_mqa, caches.kv[s], topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_sparse_mqa_shared16_s16_db_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    DsaBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    const int tok = static_cast<int>(blockIdx.y);
    const int s = dsa_batch_session(caches, tok);
    dsa_sparse_mqa_shared16_splitk_stage<16, true>(
        tok, static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        q_mqa, caches.kv[s], topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_sparse_mqa_shared16_s8_db_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    DsaBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    const int tok = static_cast<int>(blockIdx.y);
    const int s = dsa_batch_session(caches, tok);
    dsa_sparse_mqa_shared16_splitk_stage<8, true>(
        tok, static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        q_mqa, caches.kv[s], topk_indices, split_buf, topk, n_heads, q_stride);
}

void launch_dsa_indexer_score_batch(
    const uint8_t* q_idx_fp8,
    const float* w_eff,
    DsaBatchCaches caches,
    const int32_t* seq_lens,
    float* scores_out,
    int num_tokens,
    int max_seq_len,
    cudaStream_t stream) {
    if (num_tokens <= 0 || max_seq_len <= 0) return;
    if (caches.n_sessions > 0 && max_seq_len >= 512) {
        const int n_ktiles = (max_seq_len + 31) / 32;
        const int target_x = (384 + caches.n_sessions - 1) / caches.n_sessions;
        const int grid_x = (n_ktiles < target_x) ? n_ktiles : target_x;
        const dim3 grid(static_cast<unsigned>(grid_x), static_cast<unsigned>(caches.n_sessions));
        dsa_indexer_score_smallt_batch_kernel<<<grid, 128, 0, stream>>>(
            q_idx_fp8, w_eff, caches, seq_lens, scores_out, max_seq_len);
        return;
    }
    const dim3 grid((max_seq_len + 3) / 4, num_tokens);
    dsa_indexer_score_batch_kernel<<<grid, 128, 0, stream>>>(
        q_idx_fp8, w_eff, caches, seq_lens, scores_out, max_seq_len);
}

void launch_dsa_sparse_mqa_attn_batch(
    const __nv_bfloat16* q_mqa,
    DsaBatchCaches caches,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch,
    int n_heads,
    int q_stride) {
    if (num_tokens <= 0 || topk <= 0 || n_heads <= 0) return;
    if (split_scratch != nullptr && topk >= 256 && num_tokens <= 16 && n_heads <= kMqaHeads) {
        const dim3 grid_split(32u, static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_shared16_s32_db_batch_kernel<<<grid_split, kAttnThreads, 0, stream>>>(
            q_mqa, caches, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_reduce_s32_kernel<<<grid_red, 256, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    if (split_scratch != nullptr && topk >= 256 && num_tokens <= 32 && n_heads <= kMqaHeads) {
        const dim3 grid_split(16u, static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_shared16_s16_db_batch_kernel<<<grid_split, kAttnThreads, 0, stream>>>(
            q_mqa, caches, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_reduce_s16_kernel<<<grid_red, 256, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    if (split_scratch != nullptr && topk >= 256 && num_tokens <= 64 && n_heads <= kMqaHeads) {
        const dim3 grid_split(8u, static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_shared16_s8_db_batch_kernel<<<grid_split, kAttnThreads, 0, stream>>>(
            q_mqa, caches, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_reduce_kernel<<<grid_red, 256, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    if (split_scratch != nullptr && topk >= 256 && num_tokens <= 64) {
        const dim3 grid_split(static_cast<unsigned>(n_heads), kDsaSplitK, static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_splitk_batch_kernel<<<grid_split, kSplitThreads, 0, stream>>>(
            q_mqa, caches, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_reduce_kernel<<<grid_red, 256, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    dsa_sparse_mqa_attn_batch_kernel<<<num_tokens, kAttnThreads, 0, stream>>>(q_mqa, caches, topk_indices, out, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(256) void dsa_split_qkv_bf16_kernel(
    const uint4* __restrict__ qkv_u4,
    uint4* __restrict__ q_u4,
    uint4* __restrict__ k_u4,
    uint4* __restrict__ v_u4,
    int q_u4_dim,
    int kv_u4_dim) {
    const int tok = static_cast<int>(blockIdx.y);
    const int total_u4 = q_u4_dim + 2 * kv_u4_dim;
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (col >= total_u4) return;
    const uint4 val = qkv_u4[static_cast<size_t>(tok) * total_u4 + col];
    if (col < q_u4_dim) {
        if (q_u4 != nullptr) q_u4[static_cast<size_t>(tok) * q_u4_dim + col] = val;
    } else if (col < q_u4_dim + kv_u4_dim) {
        k_u4[static_cast<size_t>(tok) * kv_u4_dim + (col - q_u4_dim)] = val;
    } else {
        v_u4[static_cast<size_t>(tok) * kv_u4_dim + (col - q_u4_dim - kv_u4_dim)] = val;
    }
}

void launch_dsa_split_qkv_bf16(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    int num_tokens,
    int q_dim,
    int kv_dim,
    cudaStream_t stream) {
    if (num_tokens <= 0 || kv_dim <= 0) return;
    const int q_u4 = q_dim >> 3;
    const int kv_u4 = kv_dim >> 3;
    const int total_u4 = q_u4 + 2 * kv_u4;
    const dim3 grid(static_cast<unsigned>((total_u4 + 255) / 256), static_cast<unsigned>(num_tokens));
    dsa_split_qkv_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint4*>(qkv),
        reinterpret_cast<uint4*>(q_out),
        reinterpret_cast<uint4*>(k_out),
        reinterpret_cast<uint4*>(v_out),
        q_u4, kv_u4);
}

}  // namespace basalt::models::nemochonk
