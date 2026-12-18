// src/models/qwen4exp/kernels/dfly2_qsa.cu - CUDA kernels for Qwen4 DFly2-QSA drafting.
//
// Device stage functions with thin global wrappers; sm_120/sm_121 safe (<4 KiB SMEM, 0 cluster multicast).
#include "basalt/models/qwen4exp/kernels/dfly2_qsa.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/dfly2_q4.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ float hw_f32_from_f16(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float2 hw_f32x2_from_u32(uint32_t w) {
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

__device__ __forceinline__ uint32_t hw_u32_from_f32x2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

constexpr int kAttnThreads = 128;   // 4 warps, 2 dims/thread across head_dim = 256
constexpr int kAttnSplits = 8;      // split-K count for single-query HC attention
constexpr int kKvQ8Group = 64;      // matches kv_q8.hpp KV_Q8_GROUP

struct DflyQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(DflyQ81Block) == 36);

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ void gate_add_stage(const float* __restrict__ base,
                                               const float* __restrict__ fused,
                                               const float* __restrict__ gate,
                                               int cols, float valid_scale,
                                               float* __restrict__ out, int i) {
    if (i < cols) out[i] = base[i] + valid_scale * gate[i] * fused[i];
}

__global__ void gate_add_kernel(const float* __restrict__ base,
                                const float* __restrict__ fused,
                                const float* __restrict__ gate,
                                int cols, float valid_scale,
                                float* __restrict__ out) {
    gate_add_stage(base, fused, gate, cols, valid_scale, out, (int) (blockIdx.x * blockDim.x + threadIdx.x));
}

__device__ __forceinline__ void split_q_stage(const float* __restrict__ q_raw,
                                              float* __restrict__ q_out,
                                              int total_heads, int hd, int h_idx, int tid, int bdim) {
    if (h_idx >= total_heads) return;
    const float* src = q_raw + (size_t) h_idx * (size_t) (2 * hd);
    float* dst = q_out + (size_t) h_idx * (size_t) hd;
    for (int d = tid; d < hd; d += bdim) dst[d] = src[d];
}

__global__ void split_q_kernel(const float* __restrict__ q_raw, float* __restrict__ q_out,
                               int total_heads, int hd) {
    split_q_stage(q_raw, q_out, total_heads, hd, (int) blockIdx.x, (int) threadIdx.x, (int) blockDim.x);
}

__device__ __forceinline__ void add3_stage(const float* __restrict__ a, const float* __restrict__ b,
                                           const float* __restrict__ c, float* __restrict__ out,
                                           int n, int i) {
    if (i < n) out[i] = a[i] + b[i] + c[i];
}

__global__ void add3_kernel(const float* __restrict__ a, const float* __restrict__ b,
                            const float* __restrict__ c, float* __restrict__ out, int n) {
    add3_stage(a, b, c, out, n, (int) (blockIdx.x * blockDim.x + threadIdx.x));
}

// Loads two head_dim=256 elements (d0 = tid, d1 = tid + 128) for one target QSA cell directly from
// resident FP16 or INT8 paged pools. Returns false if the page is unmapped.
__device__ __forceinline__ bool load_target_kv_pair(const DflyQsaKvView& kv, int cell, int kv_h,
                                                    int kv_heads, int hd, int d0, int d1,
                                                    float& k0, float& k1, float& v0, float& v1) {
    const int page_idx = cell / kv.page_size;
    const int off = cell - page_idx * kv.page_size;
    const long long phys = (long long) __ldg(kv.page_table + page_idx);
    if (phys < 0) return false;
    const long long row = (phys * kv_heads + kv_h) * kv.page_size + off;
    if (kv.kv_int8) {
        const int groups = hd / kKvQ8Group;
        const float ks0 = f32_from_f16(__ldg(kv.k_scale + row * groups + (d0 >> 6)));
        const float ks1 = f32_from_f16(__ldg(kv.k_scale + row * groups + (d1 >> 6)));
        const float vs0 = f32_from_f16(__ldg(kv.v_scale + row * groups + (d0 >> 6)));
        const float vs1 = f32_from_f16(__ldg(kv.v_scale + row * groups + (d1 >> 6)));
        k0 = (float) __ldg(kv.k_q + row * hd + d0) * ks0;
        k1 = (float) __ldg(kv.k_q + row * hd + d1) * ks1;
        v0 = (float) __ldg(kv.v_q + row * hd + d0) * vs0;
        v1 = (float) __ldg(kv.v_q + row * hd + d1) * vs1;
    } else {
        k0 = f32_from_f16(__ldg(kv.k_pool + row * hd + d0));
        k1 = f32_from_f16(__ldg(kv.k_pool + row * hd + d1));
        v0 = f32_from_f16(__ldg(kv.v_pool + row * hd + d0));
        v1 = f32_from_f16(__ldg(kv.v_pool + row * hd + d1));
    }
    return true;
}

// Device stage for exact FP32 online-softmax GQA over a range [c_beg, c_end) of target cells plus
// optional local intra-block slots [0, s_loc_active). Assumes hd == 256, 128 threads/CTA.
__device__ void gqa_online_stage(const float* __restrict__ q_row, const DflyQsaKvView& kv,
                                 const int32_t* __restrict__ sel_ids, int c_beg, int c_end,
                                 const float* __restrict__ k_loc, const float* __restrict__ v_loc,
                                 int s_loc_active, bool do_local,
                                 int kv_h, int kv_heads, int hd, float scale,
                                 float& m_out, float& l_out, float& acc0_out, float& acc1_out) {
    __shared__ float wsum[4];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = tid;
    const int d1 = tid + 128;

    const float q0 = q_row[d0];
    const float q1 = q_row[d1];
    float m = -INFINITY;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int c = c_beg; c < c_end; ++c) {
        const int cell = __ldg(sel_ids + c);
        if (cell < 0) continue;
        float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
        if (!load_target_kv_pair(kv, cell, kv_h, kv_heads, hd, d0, d1, k0, k1, v0, v1)) continue;
        float dot = warp_sum(q0 * k0 + q1 * k1);
        if (lane == 0) wsum[warp] = dot;
        __syncthreads();
        const float s = (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * scale;
        __syncthreads();
        const float new_m = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float p = expf(s - new_m);
        acc0 = acc0 * alpha + p * v0;
        acc1 = acc1 * alpha + p * v1;
        l = l * alpha + p;
        m = new_m;
    }

    if (do_local) {
        for (int r = 0; r < s_loc_active; ++r) {
            const size_t base = ((size_t) r * (size_t) kv_heads + (size_t) kv_h) * (size_t) hd;
            const float k0 = k_loc[base + d0];
            const float k1 = k_loc[base + d1];
            const float v0 = v_loc[base + d0];
            const float v1 = v_loc[base + d1];
            float dot = warp_sum(q0 * k0 + q1 * k1);
            if (lane == 0) wsum[warp] = dot;
            __syncthreads();
            const float s = (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * scale;
            __syncthreads();
            const float new_m = fmaxf(m, s);
            const float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
            const float p = expf(s - new_m);
            acc0 = acc0 * alpha + p * v0;
            acc1 = acc1 * alpha + p * v1;
            l = l * alpha + p;
            m = new_m;
        }
    }

    m_out = m;
    l_out = l;
    acc0_out = acc0;
    acc1_out = acc1;
}

// Trunk bidirectional GQA: grid (heads, n_q), 128 threads/CTA.
__global__ void __launch_bounds__(kAttnThreads)
gqa_block_kernel(const float* __restrict__ q, DflyQsaKvView kv,
                 const int32_t* __restrict__ sel_ids, int n_ctx,
                 const float* __restrict__ k_loc, const float* __restrict__ v_loc,
                 int s_loc_active, int heads, int kv_heads, int hd, float scale,
                 float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int g = heads / kv_heads;
    const int kv_h = h / g;
    const size_t q_off = ((size_t) r * (size_t) heads + (size_t) h) * (size_t) hd;
    float m = -INFINITY, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    gqa_online_stage(q + q_off, kv, sel_ids, 0, n_ctx, k_loc, v_loc, s_loc_active, true,
                     kv_h, kv_heads, hd, scale, m, l, acc0, acc1);
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    const int tid = (int) threadIdx.x;
    out[q_off + tid] = acc0 * inv_l;
    out[q_off + tid + 128] = acc1 * inv_l;
}

// Single-query split-K GQA (HC step j): grid (heads, kAttnSplits), 128 threads/CTA.
// Split 0 also attends the local causal prefix [0..s_loc_active-1].
__global__ void __launch_bounds__(kAttnThreads)
gqa_splitk_kernel(const float* __restrict__ q, DflyQsaKvView kv,
                  const int32_t* __restrict__ sel_ids, int n_ctx,
                  const float* __restrict__ k_loc, const float* __restrict__ v_loc,
                  int s_loc_active, int heads, int kv_heads, int hd, float scale,
                  float* __restrict__ scratch) {
    const int h = (int) blockIdx.x;
    const int sp = (int) blockIdx.y;
    const int g = heads / kv_heads;
    const int kv_h = h / g;
    const int chunk = (n_ctx + kAttnSplits - 1) / kAttnSplits;
    const int c_beg = sp * chunk;
    const int c_end = c_beg + chunk < n_ctx ? c_beg + chunk : n_ctx;
    const size_t q_off = (size_t) h * (size_t) hd;
    float m = -INFINITY, l = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    gqa_online_stage(q + q_off, kv, sel_ids, c_beg < c_end ? c_beg : 0, c_beg < c_end ? c_end : 0,
                     k_loc, v_loc, s_loc_active, sp == 0,
                     kv_h, kv_heads, hd, scale, m, l, acc0, acc1);
    const int stride = hd + 2;
    float* dst = scratch + ((size_t) h * kAttnSplits + (size_t) sp) * (size_t) stride;
    const int tid = (int) threadIdx.x;
    dst[tid] = acc0;
    dst[tid + 128] = acc1;
    if (tid == 0) {
        dst[hd] = m;
        dst[hd + 1] = l;
    }
}

// Deterministic split-K merge in split order 0..kAttnSplits-1: grid (heads), 128 threads/CTA.
__global__ void __launch_bounds__(kAttnThreads)
gqa_splitk_merge_kernel(const float* __restrict__ scratch, int heads, int hd, float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int stride = hd + 2;
    const float* base = scratch + (size_t) h * kAttnSplits * (size_t) stride;
    float m = -INFINITY;
    float l = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int sp = 0; sp < kAttnSplits; ++sp) {
        const float* src = base + (size_t) sp * (size_t) stride;
        const float ms = src[hd];
        const float ls = src[hd + 1];
        if (ls <= 0.0f) continue;
        const float new_m = fmaxf(m, ms);
        const float a_prev = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float a_cur = expf(ms - new_m);
        acc0 = acc0 * a_prev + src[tid] * a_cur;
        acc1 = acc1 * a_prev + src[tid + 128] * a_cur;
        l = l * a_prev + ls * a_cur;
        m = new_m;
    }
    const float inv_l = l > 0.0f ? (1.0f / l) : 0.0f;
    float* dst = out + (size_t) h * (size_t) hd;
    dst[tid] = acc0 * inv_l;
    dst[tid + 128] = acc1 * inv_l;
}

// ---- Opt-in split-K KV-grouped bidirectional trunk sparse attention (--exp dfly2_trunk_attn_opt=1) ----
// Each CTA processes 1 (kv_h, head_sub_group of 4 query heads, q_row, key split) with 128 threads (4 warps):
//   - All 4 warps cooperatively load a tile of 16 selected target KV cells into SMEM via coalesced 128-bit loads.
//   - Each warp owns 1 query head with all 256 dims across its 32 lanes (8 dims/lane), eliminating per-cell
//     __syncthreads() (warp_sum shuffle only) and sharing each SMEM KV tile across 4 query heads.
//   - Split sp in [0..n_splits-1] processes contiguous target cells [c_beg, c_end); the final split (n_splits - 1)
//     appends local intra-block keys [0..s_loc_active-1], preserving exact [target, local] selection order.
//   - SMEM <= 16.4 KiB (FP16) / 8.4 KiB (INT8), zero dynamic alloc, 100% CUDA graph capture safe.
constexpr int kTrunkOptTileK = 16;

template <bool KV_INT8, int TILE_K = kTrunkOptTileK>
struct TrunkOptTileSmem {
    static constexpr int kRowBytes = KV_INT8 ? 256 : 512;
    static constexpr int kScales = 4;   // 256 / kKvQ8Group (64)
    alignas(16) uint8_t k[TILE_K][kRowBytes];
    alignas(16) uint8_t v[TILE_K][kRowBytes];
    alignas(16) uint16_t ks[TILE_K][kScales];
    alignas(16) uint16_t vs[TILE_K][kScales];
    alignas(16) long long row[TILE_K];
};

static_assert(alignof(TrunkOptTileSmem<false>) >= 16 && alignof(TrunkOptTileSmem<true>) >= 16,
              "TrunkOptTileSmem must be 16-byte aligned");
static_assert(offsetof(TrunkOptTileSmem<false>, k) % 16 == 0 && offsetof(TrunkOptTileSmem<false>, v) % 16 == 0 &&
                  offsetof(TrunkOptTileSmem<false>, ks) % 16 == 0 && offsetof(TrunkOptTileSmem<false>, vs) % 16 == 0 &&
                  offsetof(TrunkOptTileSmem<false>, row) % 8 == 0 &&
                  sizeof(TrunkOptTileSmem<false>::k[0]) % 16 == 0 && sizeof(TrunkOptTileSmem<false>::v[0]) % 16 == 0,
              "FP16 TrunkOptTileSmem fields and rows must preserve 16-byte vector alignment");
static_assert(offsetof(TrunkOptTileSmem<true>, k) % 16 == 0 && offsetof(TrunkOptTileSmem<true>, v) % 16 == 0 &&
                  offsetof(TrunkOptTileSmem<true>, ks) % 16 == 0 && offsetof(TrunkOptTileSmem<true>, vs) % 16 == 0 &&
                  offsetof(TrunkOptTileSmem<true>, row) % 8 == 0 &&
                  sizeof(TrunkOptTileSmem<true>::k[0]) % 16 == 0 && sizeof(TrunkOptTileSmem<true>::v[0]) % 16 == 0 &&
                  sizeof(TrunkOptTileSmem<true>::ks[0]) % 8 == 0 && sizeof(TrunkOptTileSmem<true>::vs[0]) % 8 == 0,
              "INT8 TrunkOptTileSmem fields and rows must preserve 16B/8B vector alignment");

template <bool KV_INT8, int Q_ROWS, int HEADS_PER_CTA>
__global__ void __launch_bounds__(HEADS_PER_CTA * 32, Q_ROWS >= 4 ? 2 : 4)
gqa_trunk_opt_splitk_kernel(const float* __restrict__ q, DflyQsaKvView kv,
                            const int32_t* __restrict__ sel_ids, int n_ctx_host,
                            const int32_t* __restrict__ n_ctx_dev,
                            const float* __restrict__ k_loc, const float* __restrict__ v_loc,
                            int s_loc_active, int heads, int kv_heads, int n_splits,
                            float scale, float* __restrict__ scratch) {
    constexpr int kThreads = HEADS_PER_CTA * 32;
    constexpr bool kPackQ16 = (Q_ROWS >= 4);
    constexpr int kTileK = kTrunkOptTileK;
    __shared__ TrunkOptTileSmem<KV_INT8, kTileK> sm;

    const int n_ctx = n_ctx_dev ? *n_ctx_dev : n_ctx_host;
    const int g = heads / kv_heads;
    const int groups_per_kv = g / HEADS_PER_CTA;
    const int bx = (int) blockIdx.x;
    const int kv_h = bx / groups_per_kv;
    const int sub_g = bx - kv_h * groups_per_kv;
    const int r0 = (int) blockIdx.y * Q_ROWS;
    const int sp = (int) blockIdx.z;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = kv_h * g + sub_g * HEADS_PER_CTA + warp;
    const int d0 = lane * 8;
    const int grp = lane >> 3;   // (lane * 8) / 64 in [0..3]

    uint4 qh_reg[kPackQ16 ? Q_ROWS : 1];
    float qr[kPackQ16 ? 1 : Q_ROWS][8];
    float m_reg[Q_ROWS];
    float l_reg[Q_ROWS];
    float acc[Q_ROWS][8];
#pragma unroll
    for (int qi = 0; qi < Q_ROWS; ++qi) {
        const float* q_row = q + ((size_t) (r0 + qi) * (size_t) heads + (size_t) h) * 256ull + d0;
        const float4 qa = __ldg(reinterpret_cast<const float4*>(q_row));
        const float4 qb = __ldg(reinterpret_cast<const float4*>(q_row + 4));
        if constexpr (kPackQ16) {
            qh_reg[qi] = make_uint4(hw_u32_from_f32x2(qa.x, qa.y), hw_u32_from_f32x2(qa.z, qa.w),
                                    hw_u32_from_f32x2(qb.x, qb.y), hw_u32_from_f32x2(qb.z, qb.w));
        } else {
            qr[qi][0] = qa.x; qr[qi][1] = qa.y; qr[qi][2] = qa.z; qr[qi][3] = qa.w;
            qr[qi][4] = qb.x; qr[qi][5] = qb.y; qr[qi][6] = qb.z; qr[qi][7] = qb.w;
        }
        m_reg[qi] = -INFINITY;
        l_reg[qi] = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) acc[qi][u] = 0.0f;
    }

    auto q_dot = [&](int qi, float k0, float k1, float k2, float k3, float k4, float k5, float k6, float k7) -> float {
        if constexpr (kPackQ16) {
            const uint4 qv = qh_reg[qi];
            const float2 q0 = hw_f32x2_from_u32(qv.x), q1 = hw_f32x2_from_u32(qv.y);
            const float2 q2 = hw_f32x2_from_u32(qv.z), q3 = hw_f32x2_from_u32(qv.w);
            return q0.x * k0 + q0.y * k1 + q1.x * k2 + q1.y * k3
                 + q2.x * k4 + q2.y * k5 + q3.x * k6 + q3.y * k7;
        } else {
            return qr[qi][0] * k0 + qr[qi][1] * k1 + qr[qi][2] * k2 + qr[qi][3] * k3
                 + qr[qi][4] * k4 + qr[qi][5] * k5 + qr[qi][6] * k6 + qr[qi][7] * k7;
        }
    };

    const int eff_ctx = n_ctx > 0 ? n_ctx : 0;
    const int chunk = (eff_ctx + n_splits - 1) / n_splits;
    const int c_beg = sp * chunk;
    const int c_end = (c_beg + chunk < eff_ctx) ? (c_beg + chunk) : eff_ctx;

    constexpr int kVecPerRow = TrunkOptTileSmem<KV_INT8>::kRowBytes / 16;   // 32 (FP16) or 16 (INT8)

    for (int c_tile = c_beg; c_tile < c_end; c_tile += kTileK) {
        const int n_tile = (c_end - c_tile < kTileK) ? (c_end - c_tile) : kTileK;
        if (tid < kTileK) {
            long long phys_row = -1;
            if (tid < n_tile) {
                const int cell = __ldg(sel_ids + c_tile + tid);
                if (cell >= 0) {
                    const int page_idx = cell / kv.page_size;
                    const int off = cell - page_idx * kv.page_size;
                    const long long phys = (long long) __ldg(kv.page_table + page_idx);
                    if (phys >= 0) phys_row = (phys * kv_heads + kv_h) * kv.page_size + off;
                }
            }
            sm.row[tid] = phys_row;
        }
        __syncthreads();

        const int total_vecs = n_tile * kVecPerRow;
        for (int i = tid; i < total_vecs; i += kThreads) {
            const int c = i / kVecPerRow;
            const int j = i - c * kVecPerRow;
            const long long phys_row = sm.row[c];
            if (phys_row >= 0) {
                if constexpr (KV_INT8) {
                    *reinterpret_cast<uint4*>(&sm.k[c][j * 16]) =
                        __ldg(reinterpret_cast<const uint4*>(kv.k_q + phys_row * 256ll + j * 16));
                    *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) =
                        __ldg(reinterpret_cast<const uint4*>(kv.v_q + phys_row * 256ll + j * 16));
                } else {
                    *reinterpret_cast<uint4*>(&sm.k[c][j * 16]) =
                        __ldg(reinterpret_cast<const uint4*>(kv.k_pool + phys_row * 256ll + j * 8));
                    *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) =
                        __ldg(reinterpret_cast<const uint4*>(kv.v_pool + phys_row * 256ll + j * 8));
                }
            }
        }
        if constexpr (KV_INT8) {
            if (tid < 2 * n_tile) {
                const bool is_v = tid >= n_tile;
                const int c = is_v ? (tid - n_tile) : tid;
                const long long phys_row = sm.row[c];
                if (phys_row >= 0) {
                    if (!is_v) {
                        *reinterpret_cast<uint2*>(&sm.ks[c][0]) =
                            __ldg(reinterpret_cast<const uint2*>(kv.k_scale + phys_row * 4ll));
                    } else {
                        *reinterpret_cast<uint2*>(&sm.vs[c][0]) =
                            __ldg(reinterpret_cast<const uint2*>(kv.v_scale + phys_row * 4ll));
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < n_tile; ++t) {
            if (sm.row[t] < 0) continue;
            if constexpr (KV_INT8) {
                const float ks_s = hw_f32_from_f16(sm.ks[t][grp]);
                const float vs_s = hw_f32_from_f16(sm.vs[t][grp]);
                const uint2 kr = *reinterpret_cast<const uint2*>(&sm.k[t][d0]);
                const uint2 vr = *reinterpret_cast<const uint2*>(&sm.v[t][d0]);
                const float k0 = (float) (int8_t) (kr.x & 0xffu);
                const float k1 = (float) (int8_t) ((kr.x >> 8) & 0xffu);
                const float k2 = (float) (int8_t) ((kr.x >> 16) & 0xffu);
                const float k3 = (float) (int8_t) ((kr.x >> 24) & 0xffu);
                const float k4 = (float) (int8_t) (kr.y & 0xffu);
                const float k5 = (float) (int8_t) ((kr.y >> 8) & 0xffu);
                const float k6 = (float) (int8_t) ((kr.y >> 16) & 0xffu);
                const float k7 = (float) (int8_t) ((kr.y >> 24) & 0xffu);
                const float v0 = (float) (int8_t) (vr.x & 0xffu);
                const float v1 = (float) (int8_t) ((vr.x >> 8) & 0xffu);
                const float v2 = (float) (int8_t) ((vr.x >> 16) & 0xffu);
                const float v3 = (float) (int8_t) ((vr.x >> 24) & 0xffu);
                const float v4 = (float) (int8_t) (vr.y & 0xffu);
                const float v5 = (float) (int8_t) ((vr.y >> 8) & 0xffu);
                const float v6 = (float) (int8_t) ((vr.y >> 16) & 0xffu);
                const float v7 = (float) (int8_t) ((vr.y >> 24) & 0xffu);
#pragma unroll
                for (int qi = 0; qi < Q_ROWS; ++qi) {
                    const float dot = q_dot(qi, k0, k1, k2, k3, k4, k5, k6, k7) * ks_s;
                    const float s = warp_sum(dot) * scale;
                    const float new_m = fmaxf(m_reg[qi], s);
                    const float alpha = (m_reg[qi] == -INFINITY) ? 0.0f : __expf(m_reg[qi] - new_m);
                    const float p = __expf(s - new_m);
                    l_reg[qi] = l_reg[qi] * alpha + p;
                    m_reg[qi] = new_m;
                    const float pv = vs_s * p;
                    acc[qi][0] = acc[qi][0] * alpha + pv * v0;
                    acc[qi][1] = acc[qi][1] * alpha + pv * v1;
                    acc[qi][2] = acc[qi][2] * alpha + pv * v2;
                    acc[qi][3] = acc[qi][3] * alpha + pv * v3;
                    acc[qi][4] = acc[qi][4] * alpha + pv * v4;
                    acc[qi][5] = acc[qi][5] * alpha + pv * v5;
                    acc[qi][6] = acc[qi][6] * alpha + pv * v6;
                    acc[qi][7] = acc[qi][7] * alpha + pv * v7;
                }
            } else {
                const uint4 kr = *reinterpret_cast<const uint4*>(&sm.k[t][d0 * 2]);
                const uint4 vr = *reinterpret_cast<const uint4*>(&sm.v[t][d0 * 2]);
                const float2 k0 = hw_f32x2_from_u32(kr.x), k1 = hw_f32x2_from_u32(kr.y);
                const float2 k2 = hw_f32x2_from_u32(kr.z), k3 = hw_f32x2_from_u32(kr.w);
                const float2 v0 = hw_f32x2_from_u32(vr.x), v1 = hw_f32x2_from_u32(vr.y);
                const float2 v2 = hw_f32x2_from_u32(vr.z), v3 = hw_f32x2_from_u32(vr.w);
#pragma unroll
                for (int qi = 0; qi < Q_ROWS; ++qi) {
                    const float dot = q_dot(qi, k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                    const float s = warp_sum(dot) * scale;
                    const float new_m = fmaxf(m_reg[qi], s);
                    const float alpha = (m_reg[qi] == -INFINITY) ? 0.0f : __expf(m_reg[qi] - new_m);
                    const float p = __expf(s - new_m);
                    l_reg[qi] = l_reg[qi] * alpha + p;
                    m_reg[qi] = new_m;
                    acc[qi][0] = acc[qi][0] * alpha + p * v0.x;
                    acc[qi][1] = acc[qi][1] * alpha + p * v0.y;
                    acc[qi][2] = acc[qi][2] * alpha + p * v1.x;
                    acc[qi][3] = acc[qi][3] * alpha + p * v1.y;
                    acc[qi][4] = acc[qi][4] * alpha + p * v2.x;
                    acc[qi][5] = acc[qi][5] * alpha + p * v2.y;
                    acc[qi][6] = acc[qi][6] * alpha + p * v3.x;
                    acc[qi][7] = acc[qi][7] * alpha + p * v3.y;
                }
            }
        }
        __syncthreads();
    }

    // Preserve exact [target 0..n_ctx-1, local 0..s_loc_active-1] order by appending local keys on the final split.
    if (sp == n_splits - 1) {
        for (int rl = 0; rl < s_loc_active; ++rl) {
            const size_t base = ((size_t) rl * (size_t) kv_heads + (size_t) kv_h) * 256ull + d0;
            const float4 ka = __ldg(reinterpret_cast<const float4*>(k_loc + base));
            const float4 kb = __ldg(reinterpret_cast<const float4*>(k_loc + base + 4));
            const float4 va = __ldg(reinterpret_cast<const float4*>(v_loc + base));
            const float4 vb = __ldg(reinterpret_cast<const float4*>(v_loc + base + 4));
#pragma unroll
            for (int qi = 0; qi < Q_ROWS; ++qi) {
                const float dot = q_dot(qi, ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w);
                const float s = warp_sum(dot) * scale;
                const float new_m = fmaxf(m_reg[qi], s);
                const float alpha = (m_reg[qi] == -INFINITY) ? 0.0f : __expf(m_reg[qi] - new_m);
                const float p = __expf(s - new_m);
                acc[qi][0] = acc[qi][0] * alpha + p * va.x;
                acc[qi][1] = acc[qi][1] * alpha + p * va.y;
                acc[qi][2] = acc[qi][2] * alpha + p * va.z;
                acc[qi][3] = acc[qi][3] * alpha + p * va.w;
                acc[qi][4] = acc[qi][4] * alpha + p * vb.x;
                acc[qi][5] = acc[qi][5] * alpha + p * vb.y;
                acc[qi][6] = acc[qi][6] * alpha + p * vb.z;
                acc[qi][7] = acc[qi][7] * alpha + p * vb.w;
                l_reg[qi] = l_reg[qi] * alpha + p;
                m_reg[qi] = new_m;
            }
        }
    }

    constexpr size_t stride = static_cast<size_t>(kDflyQsaTrunkOptScratchStride);
    static_assert((stride * sizeof(float)) % 16 == 0, "split-K scratch stride must be 16-byte aligned for float4");
#pragma unroll
    for (int qi = 0; qi < Q_ROWS; ++qi) {
        float* dst = scratch + (((size_t) (r0 + qi) * (size_t) heads + (size_t) h) * (size_t) n_splits + (size_t) sp) * stride;
        *reinterpret_cast<float4*>(dst + d0) = make_float4(acc[qi][0], acc[qi][1], acc[qi][2], acc[qi][3]);
        *reinterpret_cast<float4*>(dst + d0 + 4) = make_float4(acc[qi][4], acc[qi][5], acc[qi][6], acc[qi][7]);
        if (lane == 0) {
            dst[256] = m_reg[qi];
            dst[257] = l_reg[qi];
        }
    }
}

// Tensor Core FlashDecoding stage for FP16 paged trunk GQA (M=64 = 8 q_rows x 8 heads/group, D=256, 128 threads).
// Overlaps V_cur loads with QK^T and K_next loads with PV via cp.async.cg in 48.1 KiB dynamic SMEM (2 CTAs/SM).
struct MmaTrunkSmem {
    alignas(16) uint4 q[64][32];
    alignas(16) uint4 k[16][32];
    alignas(16) uint4 v[16][32];
    uint32_t valid[2][16];
};

__device__ __forceinline__ unsigned dfly_smem_u32(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

__device__ __forceinline__ void dfly_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const unsigned s = dfly_smem_u32(smem_ptr);
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr) : "memory");
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void dfly_ldmatrix_x4(uint32_t (&d)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(dfly_smem_u32(p)));
}

__device__ __forceinline__ void dfly_ldmatrix_x4_trans(uint32_t (&d)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(dfly_smem_u32(p)));
}

__device__ __forceinline__ void dfly_mma_f16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float dfly_fast_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ void gqa_trunk_mma_splitk_stage(MmaTrunkSmem& sm, const float* __restrict__ q, const DflyQsaKvView& kv,
                                           const int32_t* __restrict__ sel_ids, int n_ctx,
                                           const float* __restrict__ k_loc, const float* __restrict__ v_loc,
                                           int loc_stride, int s_loc_active, int bi, int n_q,
                                           int kv_h, int h_base, int heads, int kv_heads, int sp, int n_splits,
                                           float scale, float* __restrict__ scratch) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_lane = lane >> 2;
    const int t_lane = lane & 3;
    const float scale_l2 = scale * 1.4426950408889634f;

    for (int idx = tid; idx < 64 * 32; idx += 128) {
        const int m = idx >> 5;
        const int c = idx & 31;
        const int qr = m >> 3;
        const int h = h_base + (m & 7);
        const float* qp = q + ((size_t) (bi * n_q + qr) * (size_t) heads + (size_t) h) * 256ull + c * 8;
        const float4 a = __ldg(reinterpret_cast<const float4*>(qp));
        const float4 b = __ldg(reinterpret_cast<const float4*>(qp + 4));
        sm.q[m][c ^ (m & 7)] = make_uint4(
            hw_u32_from_f32x2(a.x, a.y), hw_u32_from_f32x2(a.z, a.w),
            hw_u32_from_f32x2(b.x, b.y), hw_u32_from_f32x2(b.z, b.w));
    }

    const int chunk = (n_ctx + n_splits - 1) / n_splits;
    const int c_beg = sp * chunk;
    const int c_end = c_beg + chunk < n_ctx ? c_beg + chunk : n_ctx;
    const int row_k = tid >> 3;
    const int seg = tid & 7;

    auto lookup_prow = [&](int c_base) -> long long {
        const int c_idx = c_base + row_k;
        if (c_idx < c_end) {
            const int cell = __ldg(sel_ids + c_idx);
            if (cell >= 0) {
                const int page_idx = cell / kv.page_size;
                const int off = cell - page_idx * kv.page_size;
                const long long phys = (long long) __ldg(kv.page_table + page_idx);
                if (phys >= 0) return (phys * (long long) kv_heads + (long long) kv_h) * (long long) kv.page_size + off;
            }
        }
        return -1;
    };

    auto issue_k = [&](long long prow, int vbuf) {
        if (seg == 0) sm.valid[vbuf][row_k] = (prow >= 0) ? 1u : 0u;
        const uint4* kp = (prow >= 0) ? reinterpret_cast<const uint4*>(kv.k_pool + prow * 256ll) : nullptr;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = seg + j * 8;
            dfly_cp_async_cg_16(&sm.k[row_k][col ^ (row_k & 7)], kp + col, prow >= 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto issue_v = [&](long long prow) {
        const uint4* vp = (prow >= 0) ? reinterpret_cast<const uint4*>(kv.v_pool + prow * 256ll) : nullptr;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = seg + j * 8;
            dfly_cp_async_cg_16(&sm.v[row_k][col ^ (row_k & 7)], vp + col, prow >= 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    long long cur_prow = -1;
    int vbuf = 0;
    if (c_beg < c_end) {
        cur_prow = lookup_prow(c_beg);
        issue_k(cur_prow, vbuf);
    }

    const int m0 = warp * 16;
    float mA = -INFINITY, mB = -INFINITY;
    float lA = 0.0f, lB = 0.0f;
    float O[32][4];
#pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        O[dt][0] = 0.0f; O[dt][1] = 0.0f; O[dt][2] = 0.0f; O[dt][3] = 0.0f;
    }

    const int q_r = m0 + (lane & 15);
    const int k_r = ((lane >> 4) << 3) + (lane & 7);
    const int k_hi = (lane >> 3) & 1;
    const int q_hi = lane >> 4;
    const int v_r = lane & 15;
    const int v_hi = lane >> 4;
    const int c0 = 2 * t_lane;

    auto compute_qk_softmax = [&](int vb, uint32_t (&pa)[4]) {
        float S0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float S1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            uint32_t qa[4], kb[4];
            dfly_ldmatrix_x4(qa, &sm.q[q_r][(2 * kt + q_hi) ^ (q_r & 7)]);
            dfly_ldmatrix_x4(kb, &sm.k[k_r][(2 * kt + k_hi) ^ (k_r & 7)]);
            dfly_mma_f16_k16(S0, qa, kb[0], kb[1]);
            dfly_mma_f16_k16(S1, qa, kb[2], kb[3]);
        }
        const float sA0 = sm.valid[vb][c0]     ? S0[0] * scale_l2 : -INFINITY;
        const float sA1 = sm.valid[vb][c0 + 1] ? S0[1] * scale_l2 : -INFINITY;
        const float sA2 = sm.valid[vb][c0 + 8] ? S1[0] * scale_l2 : -INFINITY;
        const float sA3 = sm.valid[vb][c0 + 9] ? S1[1] * scale_l2 : -INFINITY;
        const float sB0 = sm.valid[vb][c0]     ? S0[2] * scale_l2 : -INFINITY;
        const float sB1 = sm.valid[vb][c0 + 1] ? S0[3] * scale_l2 : -INFINITY;
        const float sB2 = sm.valid[vb][c0 + 8] ? S1[2] * scale_l2 : -INFINITY;
        const float sB3 = sm.valid[vb][c0 + 9] ? S1[3] * scale_l2 : -INFINITY;

        float mxA = fmaxf(fmaxf(sA0, sA1), fmaxf(sA2, sA3));
        float mxB = fmaxf(fmaxf(sB0, sB1), fmaxf(sB2, sB3));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 1));
        mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 1));
        mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));

        const float nmA = fmaxf(mA, mxA);
        const float nmB = fmaxf(mB, mxB);
        const float aA = (mA == -INFINITY) ? 0.0f : dfly_fast_exp2(mA - nmA);
        const float aB = (mB == -INFINITY) ? 0.0f : dfly_fast_exp2(mB - nmB);

        const float pA0 = (sA0 == -INFINITY) ? 0.0f : dfly_fast_exp2(sA0 - nmA);
        const float pA1 = (sA1 == -INFINITY) ? 0.0f : dfly_fast_exp2(sA1 - nmA);
        const float pA2 = (sA2 == -INFINITY) ? 0.0f : dfly_fast_exp2(sA2 - nmA);
        const float pA3 = (sA3 == -INFINITY) ? 0.0f : dfly_fast_exp2(sA3 - nmA);
        const float pB0 = (sB0 == -INFINITY) ? 0.0f : dfly_fast_exp2(sB0 - nmB);
        const float pB1 = (sB1 == -INFINITY) ? 0.0f : dfly_fast_exp2(sB1 - nmB);
        const float pB2 = (sB2 == -INFINITY) ? 0.0f : dfly_fast_exp2(sB2 - nmB);
        const float pB3 = (sB3 == -INFINITY) ? 0.0f : dfly_fast_exp2(sB3 - nmB);

        float sumA = (pA0 + pA1) + (pA2 + pA3);
        float sumB = (pB0 + pB1) + (pB2 + pB3);
        sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
        sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
        sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
        sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);

        lA = lA * aA + sumA;
        lB = lB * aB + sumB;
        mA = nmA;
        mB = nmB;
#pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            O[dt][0] *= aA; O[dt][1] *= aA;
            O[dt][2] *= aB; O[dt][3] *= aB;
        }
        pa[0] = hw_u32_from_f32x2(pA0, pA1);
        pa[1] = hw_u32_from_f32x2(pB0, pB1);
        pa[2] = hw_u32_from_f32x2(pA2, pA3);
        pa[3] = hw_u32_from_f32x2(pB2, pB3);
    };

    auto compute_pv = [&](const uint32_t (&pa)[4]) {
#pragma unroll
        for (int dp = 0; dp < 16; ++dp) {
            uint32_t vb[4];
            dfly_ldmatrix_x4_trans(vb, &sm.v[v_r][(2 * dp + v_hi) ^ (v_r & 7)]);
            dfly_mma_f16_k16(O[2 * dp],     pa, vb[0], vb[1]);
            dfly_mma_f16_k16(O[2 * dp + 1], pa, vb[2], vb[3]);
        }
    };

    for (int c_base = c_beg; c_base < c_end; c_base += 16) {
        issue_v(cur_prow);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();

        uint32_t pa[4];
        compute_qk_softmax(vbuf, pa);

        const int next_c = c_base + 16;
        const bool has_next = next_c < c_end;
        long long next_prow = has_next ? lookup_prow(next_c) : -1;
        __syncthreads();
        if (has_next) {
            issue_k(next_prow, vbuf ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        compute_pv(pa);
        __syncthreads();
        cur_prow = next_prow;
        vbuf ^= 1;
    }

    if (sp == n_splits - 1 && s_loc_active > 0) {
        if (c_beg >= c_end) __syncthreads();
        const bool v_loc_ok = row_k < s_loc_active;
        if (seg == 0) sm.valid[0][row_k] = v_loc_ok ? 1u : 0u;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        if (v_loc_ok) {
            const size_t base = ((size_t) (bi * loc_stride + row_k) * (size_t) kv_heads + (size_t) kv_h) * 256ull;
            const float* kp = k_loc + base;
            const float* vp = v_loc + base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = seg + j * 8;
                const float4 ka = __ldg(reinterpret_cast<const float4*>(kp + col * 8));
                const float4 kb = __ldg(reinterpret_cast<const float4*>(kp + col * 8 + 4));
                const float4 va = __ldg(reinterpret_cast<const float4*>(vp + col * 8));
                const float4 vb = __ldg(reinterpret_cast<const float4*>(vp + col * 8 + 4));
                sm.k[row_k][col ^ (row_k & 7)] = make_uint4(
                    hw_u32_from_f32x2(ka.x, ka.y), hw_u32_from_f32x2(ka.z, ka.w),
                    hw_u32_from_f32x2(kb.x, kb.y), hw_u32_from_f32x2(kb.z, kb.w));
                sm.v[row_k][col ^ (row_k & 7)] = make_uint4(
                    hw_u32_from_f32x2(va.x, va.y), hw_u32_from_f32x2(va.z, va.w),
                    hw_u32_from_f32x2(vb.x, vb.y), hw_u32_from_f32x2(vb.z, vb.w));
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = seg + j * 8;
                sm.k[row_k][col ^ (row_k & 7)] = zero4;
                sm.v[row_k][col ^ (row_k & 7)] = zero4;
            }
        }
        __syncthreads();
        uint32_t pa[4];
        compute_qk_softmax(0, pa);
        compute_pv(pa);
    }

    constexpr float kLn2 = 0.6931471805599453f;
    const float mA_nat = (mA == -INFINITY) ? -INFINITY : (mA * kLn2);
    const float mB_nat = (mB == -INFINITY) ? -INFINITY : (mB * kLn2);

    constexpr size_t stride = static_cast<size_t>(kDflyQsaTrunkOptScratchStride);
    const int mA_idx = m0 + g_lane;
    const int mB_idx = m0 + g_lane + 8;
    const int qrA = mA_idx >> 3, hA = h_base + (mA_idx & 7);
    const int qrB = mB_idx >> 3, hB = h_base + (mB_idx & 7);
    float* dstA = scratch + (((size_t) (bi * n_q + qrA) * (size_t) heads + (size_t) hA) * (size_t) n_splits + (size_t) sp) * stride;
    float* dstB = scratch + (((size_t) (bi * n_q + qrB) * (size_t) heads + (size_t) hB) * (size_t) n_splits + (size_t) sp) * stride;
#pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        const int d = dt * 8 + 2 * t_lane;
        *reinterpret_cast<float2*>(dstA + d) = make_float2(O[dt][0], O[dt][1]);
        *reinterpret_cast<float2*>(dstB + d) = make_float2(O[dt][2], O[dt][3]);
    }
    if (t_lane == 0) {
        dstA[256] = mA_nat; dstA[257] = lA;
        dstB[256] = mB_nat; dstB[257] = lB;
    }
}

__global__ void __launch_bounds__(128, 2)
gqa_trunk_opt_mma_splitk_kernel(const float* __restrict__ q, DflyQsaKvView kv,
                                const int32_t* __restrict__ sel_ids, const int32_t* __restrict__ n_ctx_dev,
                                const float* __restrict__ k_loc, const float* __restrict__ v_loc,
                                int s_loc_active, int heads, int kv_heads, int n_splits,
                                float scale, float* __restrict__ scratch) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    MmaTrunkSmem& sm = *reinterpret_cast<MmaTrunkSmem*>(smem_raw);
    const int g = heads / kv_heads;
    const int groups_per_kv = g / 8;
    const int bx = (int) blockIdx.x;
    const int kv_h = bx / groups_per_kv;
    const int sub_g = bx - kv_h * groups_per_kv;
    const int h_base = kv_h * g + sub_g * 8;
    gqa_trunk_mma_splitk_stage(sm, q, kv, sel_ids, *n_ctx_dev, k_loc, v_loc, 8, s_loc_active,
                               0, 8, kv_h, h_base, heads, kv_heads, (int) blockIdx.z, n_splits, scale, scratch);
}

__global__ void __launch_bounds__(128, 2)
gqa_batch_mma_splitk_kernel(const float* __restrict__ q, const DflyQsaKvView* __restrict__ kv_views,
                            const int32_t* const* __restrict__ sel_ptrs, const int32_t* __restrict__ n_ctx_arr,
                            const float* __restrict__ k_loc, const float* __restrict__ v_loc,
                            int loc_stride, int s_loc_active, int n_q, int heads, int kv_heads, int n_splits,
                            float scale, float* __restrict__ scratch) {
    extern __shared__ __align__(16) uint8_t smem_raw[];
    MmaTrunkSmem& sm = *reinterpret_cast<MmaTrunkSmem*>(smem_raw);
    __shared__ DflyQsaKvView sm_kv;
    __shared__ const int32_t* sm_sel;
    __shared__ int sm_n_ctx;
    const int bi = (int) blockIdx.y;
    if (threadIdx.x == 0) {
        sm_kv = kv_views[bi];
        sm_sel = sel_ptrs[bi];
        sm_n_ctx = n_ctx_arr[bi];
    }
    __syncthreads();
    const int g = heads / kv_heads;
    const int groups_per_kv = g / 8;
    const int bx = (int) blockIdx.x;
    const int kv_h = bx / groups_per_kv;
    const int sub_g = bx - kv_h * groups_per_kv;
    const int h_base = kv_h * g + sub_g * 8;
    gqa_trunk_mma_splitk_stage(sm, q, sm_kv, sm_sel, sm_n_ctx, k_loc, v_loc, loc_stride, s_loc_active,
                               bi, n_q, kv_h, h_base, heads, kv_heads, (int) blockIdx.z, n_splits, scale, scratch);
}

// Fast Blackwell n_q=1 head sparse GQA split-K kernel (FP16 KV, G=8):
// 256 threads = 8 warps (1 warp per Q head), 2-stage cp.async.cg SMEM KV tile (TILE_K=8, 16 KiB SMEM -> 4 CTAs/SM),
// reading each sparse KV cell ONCE from L2/DRAM for all 8 GQA heads (8x fewer loads vs scalar split-K).
__device__ __forceinline__ void
gqa_head_cpasync_stage(const float* __restrict__ q,
                       const DflyQsaKvView& kv,
                       const int32_t* __restrict__ sel_ids,
                       int n_ctx,
                       const float* __restrict__ k_loc,
                       const float* __restrict__ v_loc,
                       int s_loc_active,
                       int heads, int kv_heads, int sp, int n_splits,
                       float scale, float* __restrict__ scratch,
                       int kv_h, int h0) {
    constexpr int TILE_K = 8;
    __shared__ __align__(16) uint4 sk[2][TILE_K][32];
    __shared__ __align__(16) uint4 sv[2][TILE_K][32];
    __shared__ uint8_t svalid[2][TILE_K];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = h0 + warp;
    const int d0 = lane * 8;

    const float4 qa = __ldg(reinterpret_cast<const float4*>(q + (size_t) h * 256ull + d0));
    const float4 qb = __ldg(reinterpret_cast<const float4*>(q + (size_t) h * 256ull + d0 + 4));
    constexpr float kLog2e = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;
    const float qs = scale * kLog2e;
    const float q0 = qa.x * qs, q1 = qa.y * qs, q2 = qa.z * qs, q3 = qa.w * qs;
    const float q4 = qb.x * qs, q5 = qb.y * qs, q6 = qb.z * qs, q7 = qb.w * qs;

    const int chunk = (n_ctx + n_splits - 1) / n_splits;
    const int s0 = sp * chunk;
    const int s1 = min(n_ctx, s0 + chunk);
    const int count = max(0, s1 - s0);
    const int n_tiles = (count + TILE_K - 1) / TILE_K;

    auto issue = [&](int t_idx, int stage) {
        const int j = s0 + t_idx * TILE_K + warp;
        long long prow = -1;
        if (j < s1 && sel_ids != nullptr) {
            const int cell = __ldg(sel_ids + j);
            if (cell >= 0) {
                const int page_idx = cell / kv.page_size;
                const int off = cell - page_idx * kv.page_size;
                const long long phys = (long long) __ldg(kv.page_table + page_idx);
                if (phys >= 0) prow = (phys * (long long) kv_heads + (long long) kv_h) * (long long) kv.page_size + off;
            }
        }
        if (lane == 0) svalid[stage][warp] = (prow >= 0) ? 1u : 0u;
        const uint4* kp = (prow >= 0) ? reinterpret_cast<const uint4*>(kv.k_pool + prow * 256ll) : nullptr;
        const uint4* vp = (prow >= 0) ? reinterpret_cast<const uint4*>(kv.v_pool + prow * 256ll) : nullptr;
        dfly_cp_async_cg_16(&sk[stage][warp][lane], kp + lane, prow >= 0);
        dfly_cp_async_cg_16(&sv[stage][warp][lane], vp + lane, prow >= 0);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float m = -INFINITY, l = 0.0f;

    if (n_tiles > 0) issue(0, 0);
    for (int t = 0; t < n_tiles; ++t) {
        const int cur = t & 1;
        if (t + 1 < n_tiles) {
            issue(t + 1, cur ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();
        const int lim = min(TILE_K, s1 - (s0 + t * TILE_K));
        for (int tk = 0; tk < lim; ++tk) {
            if (!svalid[cur][tk]) continue;
            const uint4 kw = sk[cur][tk][lane];
            const uint4 vw = sv[cur][tk][lane];
            const __half2* kh = reinterpret_cast<const __half2*>(&kw);
            const __half2* vh = reinterpret_cast<const __half2*>(&vw);
            const float2 k0 = __half22float2(kh[0]);
            const float2 k1 = __half22float2(kh[1]);
            const float2 k2 = __half22float2(kh[2]);
            const float2 k3 = __half22float2(kh[3]);
            const float dot = q0 * k0.x + q1 * k0.y + q2 * k1.x + q3 * k1.y +
                              q4 * k2.x + q5 * k2.y + q6 * k3.x + q7 * k3.y;
            const float sc = warp_sum(dot);
            const float nm = fmaxf(m, sc);
            const float alpha = (m == -INFINITY) ? 0.0f : exp2f(m - nm);
            const float p = exp2f(sc - nm);
            const float2 v0 = __half22float2(vh[0]);
            const float2 v1 = __half22float2(vh[1]);
            const float2 v2 = __half22float2(vh[2]);
            const float2 v3 = __half22float2(vh[3]);
            acc0 = acc0 * alpha + p * v0.x; acc1 = acc1 * alpha + p * v0.y;
            acc2 = acc2 * alpha + p * v1.x; acc3 = acc3 * alpha + p * v1.y;
            acc4 = acc4 * alpha + p * v2.x; acc5 = acc5 * alpha + p * v2.y;
            acc6 = acc6 * alpha + p * v3.x; acc7 = acc7 * alpha + p * v3.y;
            l = l * alpha + p;
            m = nm;
        }
        __syncthreads();
    }

    if (sp == n_splits - 1) {
        for (int rl = 0; rl < s_loc_active; ++rl) {
            const size_t base = ((size_t) rl * (size_t) kv_heads + (size_t) kv_h) * 256ull + d0;
            const float4 ka = __ldg(reinterpret_cast<const float4*>(k_loc + base));
            const float4 kb = __ldg(reinterpret_cast<const float4*>(k_loc + base + 4));
            const float4 va = __ldg(reinterpret_cast<const float4*>(v_loc + base));
            const float4 vb = __ldg(reinterpret_cast<const float4*>(v_loc + base + 4));
            const float dot = q0 * ka.x + q1 * ka.y + q2 * ka.z + q3 * ka.w +
                              q4 * kb.x + q5 * kb.y + q6 * kb.z + q7 * kb.w;
            const float sc = warp_sum(dot);
            const float nm = fmaxf(m, sc);
            const float alpha = (m == -INFINITY) ? 0.0f : exp2f(m - nm);
            const float p = exp2f(sc - nm);
            acc0 = acc0 * alpha + p * va.x; acc1 = acc1 * alpha + p * va.y;
            acc2 = acc2 * alpha + p * va.z; acc3 = acc3 * alpha + p * va.w;
            acc4 = acc4 * alpha + p * vb.x; acc5 = acc5 * alpha + p * vb.y;
            acc6 = acc6 * alpha + p * vb.z; acc7 = acc7 * alpha + p * vb.w;
            l = l * alpha + p;
            m = nm;
        }
    }

    constexpr size_t stride = static_cast<size_t>(kDflyQsaTrunkOptScratchStride);
    float* dst = scratch + ((size_t) h * (size_t) n_splits + (size_t) sp) * stride;
    *reinterpret_cast<float4*>(dst + d0) = make_float4(acc0, acc1, acc2, acc3);
    *reinterpret_cast<float4*>(dst + d0 + 4) = make_float4(acc4, acc5, acc6, acc7);
    if (lane == 0) {
        dst[256] = (m == -INFINITY) ? -INFINITY : (m * kLn2);
        dst[257] = l;
    }
}

__global__ void __launch_bounds__(256, 4)
gqa_head_opt_cpasync_splitk_kernel(const float* __restrict__ q,
                                   DflyQsaKvView kv,
                                   const int32_t* __restrict__ sel_ids,
                                   const int32_t* __restrict__ n_ctx_dev,
                                   const float* __restrict__ k_loc,
                                   const float* __restrict__ v_loc,
                                   int s_loc_active,
                                   int heads, int kv_heads, int n_splits,
                                   float scale, float* __restrict__ scratch) {
    const int n_ctx = max(0, __ldg(n_ctx_dev));
    const int g = heads / kv_heads;
    const int g_groups = g / 8;
    const int kv_h = (int) blockIdx.x / g_groups;
    const int h0 = kv_h * g + ((int) blockIdx.x % g_groups) * 8;
    const int sp = (int) blockIdx.z;
    gqa_head_cpasync_stage(q, kv, sel_ids, n_ctx, k_loc, v_loc, s_loc_active,
                           heads, kv_heads, sp, n_splits, scale, scratch, kv_h, h0);
}

__global__ void __launch_bounds__(256, 4)
gqa_head_batch_cpasync_splitk_kernel(const float* __restrict__ q,
                                     const DflyQsaKvView* __restrict__ kv_views,
                                     const int32_t* const* __restrict__ sel_ptrs,
                                     const int32_t* __restrict__ n_ctx_dev,
                                     const float* __restrict__ k_loc,
                                     const float* __restrict__ v_loc,
                                     int loc_stride, int s_loc_active,
                                     int heads, int kv_heads, int n_splits,
                                     float scale, float* __restrict__ scratch) {
    const int b = (int) blockIdx.y;
    const int sp = (int) blockIdx.z;
    const int g = heads / kv_heads;
    const int g_groups = g / 8;
    const int kv_h = (int) blockIdx.x / g_groups;
    const int h0 = kv_h * g + ((int) blockIdx.x % g_groups) * 8;
    const DflyQsaKvView kv = kv_views[b];
    const int32_t* sel = sel_ptrs[b];
    const int n_ctx = max(0, __ldg(n_ctx_dev + b));
    const float* q_b = q + (size_t) b * (size_t) heads * 256ull;
    const float* k_loc_b = k_loc + (size_t) b * (size_t) loc_stride * (size_t) kv_heads * 256ull;
    const float* v_loc_b = v_loc + (size_t) b * (size_t) loc_stride * (size_t) kv_heads * 256ull;
    constexpr size_t stride = static_cast<size_t>(kDflyQsaTrunkOptScratchStride);
    float* scratch_b = scratch + (size_t) b * (size_t) heads * (size_t) n_splits * stride;
    gqa_head_cpasync_stage(q_b, kv, sel, n_ctx, k_loc_b, v_loc_b, s_loc_active,
                           heads, kv_heads, sp, n_splits, scale, scratch_b, kv_h, h0);
}

void ensure_mma_trunk_smem() {
    static bool set[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    if (!set[dev]) {
        const int sz = (int) sizeof(MmaTrunkSmem);
        const bool ok1 = cudaFuncSetAttribute(gqa_trunk_opt_mma_splitk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sz) == cudaSuccess;
        const bool ok2 = cudaFuncSetAttribute(gqa_batch_mma_splitk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sz) == cudaSuccess;
        if (!ok1 || !ok2) (void) cudaGetLastError();
        set[dev] = ok1 && ok2;
    }
}

int gqa_device_sm_count() {
    static int sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 82;
    }
    if (sms[dev] == 0) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && v > 0) {
            sms[dev] = v;
        } else {
            (void) cudaGetLastError();
            sms[dev] = 82;
        }
    }
    return sms[dev];
}

// Fast 8-warp parallel deterministic split-K merge across n_splits in ascending split order: grid (heads, n_q), 256 threads/CTA.
__global__ void __launch_bounds__(256)
gqa_trunk_opt_merge_kernel(const float* __restrict__ scratch, int heads, int n_splits, float* __restrict__ out) {
    __shared__ float sm_acc[8][256];
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];

    const int h = (int) blockIdx.x;
    const int r = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 8;
    constexpr size_t stride = static_cast<size_t>(kDflyQsaTrunkOptScratchStride);
    const float* base = scratch + ((size_t) r * (size_t) heads + (size_t) h) * (size_t) n_splits * stride;

    const int chunk = (n_splits + 7) >> 3;
    const int sp_beg = warp * chunk;
    const int sp_end = (sp_beg + chunk < n_splits) ? (sp_beg + chunk) : n_splits;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int sp = sp_beg; sp < sp_end; ++sp) {
        const float* src = base + (size_t) sp * stride;
        const float ms = src[256];
        const float ls = src[257];
        if (ls <= 0.0f) continue;
        const float4 a0 = *reinterpret_cast<const float4*>(src + d0);
        const float4 a1 = *reinterpret_cast<const float4*>(src + d0 + 4);
        const float new_m = fmaxf(m, ms);
        const float a_prev = (m == -INFINITY) ? 0.0f : expf(m - new_m);
        const float a_cur = expf(ms - new_m);
        acc[0] = acc[0] * a_prev + a0.x * a_cur;
        acc[1] = acc[1] * a_prev + a0.y * a_cur;
        acc[2] = acc[2] * a_prev + a0.z * a_cur;
        acc[3] = acc[3] * a_prev + a0.w * a_cur;
        acc[4] = acc[4] * a_prev + a1.x * a_cur;
        acc[5] = acc[5] * a_prev + a1.y * a_cur;
        acc[6] = acc[6] * a_prev + a1.z * a_cur;
        acc[7] = acc[7] * a_prev + a1.w * a_cur;
        l = l * a_prev + ls * a_cur;
        m = new_m;
    }

    *reinterpret_cast<float4*>(&sm_acc[warp][d0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(&sm_acc[warp][d0 + 4]) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    __syncthreads();

    if (warp == 0) {
        float fm = -INFINITY;
        float fl = 0.0f;
        float fa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float ls = sm_l[w];
            if (ls <= 0.0f) continue;
            const float ms = sm_m[w];
            const float4 a0 = *reinterpret_cast<const float4*>(&sm_acc[w][d0]);
            const float4 a1 = *reinterpret_cast<const float4*>(&sm_acc[w][d0 + 4]);
            const float new_m = fmaxf(fm, ms);
            const float a_prev = (fm == -INFINITY) ? 0.0f : expf(fm - new_m);
            const float a_cur = expf(ms - new_m);
            fa[0] = fa[0] * a_prev + a0.x * a_cur;
            fa[1] = fa[1] * a_prev + a0.y * a_cur;
            fa[2] = fa[2] * a_prev + a0.z * a_cur;
            fa[3] = fa[3] * a_prev + a0.w * a_cur;
            fa[4] = fa[4] * a_prev + a1.x * a_cur;
            fa[5] = fa[5] * a_prev + a1.y * a_cur;
            fa[6] = fa[6] * a_prev + a1.z * a_cur;
            fa[7] = fa[7] * a_prev + a1.w * a_cur;
            fl = fl * a_prev + ls * a_cur;
            fm = new_m;
        }
        const float inv_l = fl > 0.0f ? (1.0f / fl) : 0.0f;
        float* dst = out + ((size_t) r * (size_t) heads + (size_t) h) * 256ull + d0;
        *reinterpret_cast<float4*>(dst) = make_float4(fa[0] * inv_l, fa[1] * inv_l, fa[2] * inv_l, fa[3] * inv_l);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(fa[4] * inv_l, fa[5] * inv_l, fa[6] * inv_l, fa[7] * inv_l);
    }
}

__global__ void __launch_bounds__(256)
prep_pos_mask_kernel(const int32_t* __restrict__ base_pos_dev, const float* __restrict__ mask_emb,
                     int32_t* __restrict__ pos_q_out, int32_t* __restrict__ pos_k_out,
                     float* __restrict__ x_out, int S, int NH, int NKV, int E) {
    const int bx = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (bx == 0) {
        const int32_t bp = *base_pos_dev;
        const int tot_q = S * NH;
        for (int i = tid; i < tot_q; i += 256) pos_q_out[i] = bp + (i / NH);
        const int tot_k = S * NKV;
        for (int i = tid; i < tot_k; i += 256) pos_k_out[i] = bp + (i / NKV);
        return;
    }
    const int r = bx;   // 1 .. S-1
    float* dst = x_out + (size_t) r * (size_t) E;
    const int vec_e = E >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(mask_emb);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < vec_e; i += 256) dst4[i] = src4[i];
}

__global__ void __launch_bounds__(256)
hc_norm_concat_kernel(const float* __restrict__ h_norm_row, const float* __restrict__ pe,
                      const float* __restrict__ embed_norm_w, float* __restrict__ cat_out,
                      int E, float eps) {
    __shared__ float wsum[8];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < E; i += 256) {
        const float v = pe[i];
        ss += v * v;
        cat_out[i] = h_norm_row[i];
    }
    ss = warp_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? wsum[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) wsum[0] = rsqrtf(tot / (float) E + eps);
    }
    __syncthreads();
    const float rinv = wsum[0];
    for (int i = tid; i < E; i += 256) {
        cat_out[E + i] = pe[i] * rinv * embed_norm_w[i];
    }
}

__global__ void __launch_bounds__(256)
hc_norm_concat_pack_kernel(const float* __restrict__ h_norm_row, const float* __restrict__ pe,
                           const float* __restrict__ embed_norm_w, uint16_t* __restrict__ act_out,
                           int E, float eps) {
    __shared__ float wsum[8];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float ss = 0.0f;
    for (int i = tid; i < E; i += 256) {
        const float v = pe[i];
        ss += v * v;
        act_out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(h_norm_row[i]));
    }
    ss = warp_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? wsum[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) wsum[0] = rsqrtf(tot / (float) E + eps);
    }
    __syncthreads();
    const float rinv = wsum[0];
    for (int i = tid; i < E; i += 256) {
        act_out[E + i] = __bfloat16_as_ushort(__float2bfloat16_rn(pe[i] * rinv * embed_norm_w[i]));
    }
}

__global__ void __launch_bounds__(256)
add3_conf_cond_pack_kernel(const float* __restrict__ z_row, const float* __restrict__ hc_down,
                           const float* __restrict__ hc_o, float* __restrict__ hc_h_out,
                           uint16_t* __restrict__ act_bf16_out, DflyQ81Block* __restrict__ xq_q81_out,
                           const float* __restrict__ w, const float* __restrict__ b, int cols,
                           float* __restrict__ out_prob, int32_t* __restrict__ made_dev,
                           float conf_clip, float cum_clip_arg, const float* __restrict__ cum_clip_dev,
                           int step_idx, const int32_t* __restrict__ want_dev,
                           cudaGraphConditionalHandle lm_handle, cudaGraphConditionalHandle next_step_handle,
                           int has_next) {
    __shared__ float wsum[8];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float s = 0.0f;
    for (int i = tid; i < cols; i += 256) {
        const float h = z_row[i] + hc_down[i] + hc_o[i];
        hc_h_out[i] = h;
        if (act_bf16_out != nullptr) act_bf16_out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
        if (xq_q81_out != nullptr) {
            const float amax = warp_max(fabsf(h));
            const float bsum = warp_sum(h);
            const float d = q8_1_finite(amax / 127.0f);
            const int blk = i >> 5;
            xq_q81_out[blk].qs[lane] = q8_1_quant(h, d, amax);
            if (lane == 0) xq_q81_out[blk].ds = q8_1_ds(d, bsum);
        }
        s += h * w[i];
    }
    s = warp_sum(s);
    if (lane == 0) wsum[warp] = s;
    __syncthreads();
    if (tid == 0) {
        const float cum_clip = (cum_clip_dev != nullptr) ? *cum_clip_dev : cum_clip_arg;
        float tot = b[0];
        for (int i = 0; i < 8; ++i) tot += wsum[i];
        const float prob = 1.0f / (1.0f + expf(-tot));
        out_prob[0] = prob;
        float cum = dfly2_qsa_corr_surv_step(1.0f, prob, 0);
        float exp_prev = 1.0f;
        if (step_idx > 0) {
            const float* probs_base = out_prob - step_idx;
            float s_acc = 1.0f;
            for (int i = 0; i < step_idx; ++i) {
                s_acc = dfly2_qsa_corr_surv_step(s_acc, probs_base[i], i);
                exp_prev += s_acc;
            }
            cum = dfly2_qsa_corr_surv_step(s_acc, prob, step_idx);
        }
        bool cum_ok = true;
        if (cum_clip > 0.0f) {
            cum_ok = (cum >= cum_clip);
        } else if (cum_clip < 0.0f) {
            const float rc = -cum_clip;
            const float thresh = rc * exp_prev / (1.0f + rc * (float) step_idx);
            cum_ok = (cum >= thresh);
        }
        const bool keep = isfinite(prob) &&
                          (conf_clip <= 0.0f || prob >= conf_clip) &&
                          cum_ok;
        const unsigned int v = keep ? 1u : 0u;
        if (step_idx == 0) {
            made_dev[0] = (int32_t) v;
        } else {
            made_dev[0] += (int32_t) v;
        }
        cudaGraphSetConditional(lm_handle, v);
        if (has_next) {
            const unsigned int cont = (keep && (step_idx + 1 < want_dev[0])) ? 1u : 0u;
            cudaGraphSetConditional(next_step_handle, cont);
        }
    }
}

__global__ void __launch_bounds__(256)
conf_cond_kernel(const float* __restrict__ x, const float* __restrict__ w,
                 const float* __restrict__ b, int cols, float* __restrict__ out_prob,
                 int32_t* __restrict__ made_dev, float conf_clip, float cum_clip, int step_idx,
                 const int32_t* __restrict__ want_dev,
                 cudaGraphConditionalHandle lm_handle, cudaGraphConditionalHandle next_step_handle,
                 int has_next) {
    __shared__ float wsum[8];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float s = 0.0f;
    for (int i = tid; i < cols; i += 256) s += x[i] * w[i];
    s = warp_sum(s);
    if (lane == 0) wsum[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = b[0];
        for (int i = 0; i < 8; ++i) tot += wsum[i];
        const float prob = 1.0f / (1.0f + expf(-tot));
        out_prob[0] = prob;
        float cum = dfly2_qsa_corr_surv_step(1.0f, prob, 0);
        float exp_prev = 1.0f;
        if (step_idx > 0) {
            const float* probs_base = out_prob - step_idx;
            float s_acc = 1.0f;
            for (int i = 0; i < step_idx; ++i) {
                s_acc = dfly2_qsa_corr_surv_step(s_acc, probs_base[i], i);
                exp_prev += s_acc;
            }
            cum = dfly2_qsa_corr_surv_step(s_acc, prob, step_idx);
        }
        // Negative cum_clip encodes expected-rate marginal row cost rc = -cum_clip:
        // keep slot j iff (exp_prev + cum) / (1 + rc*(j+1)) >= exp_prev / (1 + rc*j)
        // <=> cum >= rc * exp_prev / (1 + rc * j).
        bool cum_ok = true;
        if (cum_clip > 0.0f) {
            cum_ok = (cum >= cum_clip);
        } else if (cum_clip < 0.0f) {
            const float rc = -cum_clip;
            const float thresh = rc * exp_prev / (1.0f + rc * (float) step_idx);
            cum_ok = (cum >= thresh);
        }
        const bool keep = isfinite(prob) &&
                          (conf_clip <= 0.0f || prob >= conf_clip) &&
                          cum_ok;
        const unsigned int v = keep ? 1u : 0u;
        if (step_idx == 0) {
            made_dev[0] = (int32_t) v;
        } else {
            made_dev[0] += (int32_t) v;
        }
        cudaGraphSetConditional(lm_handle, v);
        if (has_next) {
            const unsigned int v_next = (keep && (step_idx + 1 < *want_dev)) ? 1u : 0u;
            cudaGraphSetConditional(next_step_handle, v_next);
        }
    }
}

__global__ void __launch_bounds__(256)
capture_row_kernel(const float* __restrict__ src_hidden, float* __restrict__ dst_hidden, int E,
                   const int32_t* __restrict__ sel0, const int32_t* __restrict__ sel1,
                   const int32_t* __restrict__ sel2, const int32_t* __restrict__ sel3,
                   const int32_t* __restrict__ sel4, int32_t* __restrict__ dst_sel,
                   int cap, int width) {
    const int bx = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    if (bx == 0) {
        if ((((reinterpret_cast<uintptr_t>(src_hidden) | reinterpret_cast<uintptr_t>(dst_hidden)) & 15u) == 0u)) {
            const int vec = E >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src_hidden);
            float4* d4 = reinterpret_cast<float4*>(dst_hidden);
            for (int i = tid; i < vec; i += 256) d4[i] = s4[i];
            for (int i = (vec << 2) + tid; i < E; i += 256) dst_hidden[i] = src_hidden[i];
        } else {
            for (int i = tid; i < E; i += 256) dst_hidden[i] = src_hidden[i];
        }
        return;
    }
    const int layer = bx - 1;
    const int32_t* src = (layer == 0) ? sel0 : (layer == 1) ? sel1 : (layer == 2) ? sel2 : (layer == 3) ? sel3 : sel4;
    int32_t* dst = dst_sel + (size_t) layer * (size_t) cap;
    if ((((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u)) {
        const int vec = width >> 2;
        const int4* s4 = reinterpret_cast<const int4*>(src);
        int4* d4 = reinterpret_cast<int4*>(dst);
        for (int i = tid; i < vec; i += 256) d4[i] = s4[i];
        for (int i = (vec << 2) + tid; i < width; i += 256) dst[i] = src[i];
    } else {
        for (int i = tid; i < width; i += 256) dst[i] = src[i];
    }
}

__device__ __forceinline__ void capture_rows_batch_stage(const DflyQsaCaptureBatchArgs& a, int bx, int item, int tid) {
    if (item >= a.count) return;
    const int vr = a.ver_row[item];
    if (bx == 0) {
        const float* src_h = a.src_hidden_base + (size_t) vr * (size_t) a.E;
        float* dst_h = a.dst_hidden[item];
        if ((((reinterpret_cast<uintptr_t>(src_h) | reinterpret_cast<uintptr_t>(dst_h)) & 15u) == 0u)) {
            const int vec = a.E >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src_h);
            float4* d4 = reinterpret_cast<float4*>(dst_h);
            for (int i = tid; i < vec; i += 256) d4[i] = s4[i];
            for (int i = (vec << 2) + tid; i < a.E; i += 256) dst_h[i] = src_h[i];
        } else {
            for (int i = tid; i < a.E; i += 256) dst_h[i] = src_h[i];
        }
        return;
    }
    const int width = a.width[item];
    if (width <= 0) return;
    const int layer = bx - 1;
    const int32_t* src = a.sel_base[layer] + (size_t) vr * (size_t) a.cap;
    int32_t* dst = a.dst_sel[item] + (size_t) layer * (size_t) a.cap;
    if ((((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u)) {
        const int vec = width >> 2;
        const int4* s4 = reinterpret_cast<const int4*>(src);
        int4* d4 = reinterpret_cast<int4*>(dst);
        for (int i = tid; i < vec; i += 256) d4[i] = s4[i];
        for (int i = (vec << 2) + tid; i < width; i += 256) dst[i] = src[i];
    } else {
        for (int i = tid; i < width; i += 256) dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256)
capture_rows_batch_kernel(DflyQsaCaptureBatchArgs a) {
    capture_rows_batch_stage(a, (int) blockIdx.x, (int) blockIdx.y, (int) threadIdx.x);
}

__device__ void conf_sigmoid_stage(const float* __restrict__ x, const float* __restrict__ w,
                                   const float* __restrict__ b, int cols, float* __restrict__ out_prob) {
    __shared__ float wsum[8];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float s = 0.0f;
    for (int i = tid; i < cols; i += (int) blockDim.x) s += x[i] * w[i];
    s = warp_sum(s);
    if (lane == 0) wsum[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = b[0];
        const int nw = (int) blockDim.x >> 5;
        for (int i = 0; i < nw; ++i) tot += wsum[i];
        out_prob[0] = 1.0f / (1.0f + expf(-tot));
    }
}

__global__ void __launch_bounds__(256)
conf_sigmoid_kernel(const float* __restrict__ x, const float* __restrict__ w,
                    const float* __restrict__ b, int cols, float* __restrict__ out_prob) {
    conf_sigmoid_stage(x, w, b, cols, out_prob);
}

__global__ void dfly2_pack_q4_kernel(const uint8_t* src, uint8_t* dst, int blocks) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < blocks) dfly2_q4_block(src + size_t(b) * 34, dst + size_t(b) * 18);
}

// Single-block deterministic argmax (lowest id wins ties): 1024 threads cover 248,320 logits in ~242 steps.
__device__ void argmax_f32_stage(const float* __restrict__ logits, int n_vocab, int32_t* __restrict__ out_id) {
    __shared__ float sval[32];
    __shared__ int32_t sidx[32];
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -INFINITY;
    int32_t best_i = 0;
    if (((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u) && ((n_vocab & 3) == 0)) {
        const float4* v4 = reinterpret_cast<const float4*>(logits);
        const int n4 = n_vocab >> 2;
        for (int i = tid; i < n4; i += (int) blockDim.x) {
            const float4 q = __ldg(v4 + i);
            const int32_t base = i << 2;
            if (q.x > best_v || (q.x == best_v && base < best_i)) { best_v = q.x; best_i = base; }
            if (q.y > best_v || (q.y == best_v && base + 1 < best_i)) { best_v = q.y; best_i = base + 1; }
            if (q.z > best_v || (q.z == best_v && base + 2 < best_i)) { best_v = q.z; best_i = base + 2; }
            if (q.w > best_v || (q.w == best_v && base + 3 < best_i)) { best_v = q.w; best_i = base + 3; }
        }
    } else {
        for (int i = tid; i < n_vocab; i += (int) blockDim.x) {
            const float v = logits[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sval[warp] = best_v;
        sidx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) blockDim.x >> 5;
        float v = lane < nw ? sval[lane] : -INFINITY;
        int32_t idx = lane < nw ? sidx[lane] : 0;
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, m);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, idx, m);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_id[0] = idx;
    }
}

__global__ void __launch_bounds__(1024)
argmax_f32_kernel(const float* __restrict__ logits, int n_vocab, int32_t* __restrict__ out_id) {
    argmax_f32_stage(logits, n_vocab, out_id);
}

// Fused trunk Q split + Q RMSNorm + Q RoPE and K RMSNorm + K RoPE (hd=256, n_rot=64).
// Grid: (rows * (heads + kv_heads)), Block: 256 (1 thread per hd channel).
__global__ void __launch_bounds__(256)
qk_norm_rope_kernel(const float* __restrict__ q_raw, float* __restrict__ q_out, const float* __restrict__ q_norm,
                    float* __restrict__ k_io, const float* __restrict__ k_norm,
                    int rows, int heads, int kv_heads, float eps,
                    float theta_scale, float freq_scale, float corr_low, float corr_high,
                    float ext_factor, float mscale, const int32_t* __restrict__ pos_q,
                    const int32_t* __restrict__ pos_k, const int32_t* __restrict__ mtab) {
    __shared__ float wsum[8];
    __shared__ float norm_buf[256];
    const int total_q = rows * heads;
    const int bx = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    const bool is_q = bx < total_q;
    const float* src = is_q ? (q_raw + (size_t) bx * 512ull) : (k_io + (size_t) (bx - total_q) * 256ull);
    const float* gamma = is_q ? q_norm : k_norm;
    const float x = src[d];
    float ss = warp_sum(x * x);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? wsum[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) wsum[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    const float xn = wsum[0] * x * gamma[d];
    norm_buf[d] = xn;
    __syncthreads();

    float out_v = xn;
    if (d < 64) {
        const int pair = d < 32 ? d : (d - 32);
        const int pos = is_q ? pos_q[bx] : pos_k[bx - total_q];
        const float theta_extrap = (float) mrope_pos(mtab, pos, pair) * powf(theta_scale, (float) pair);
        float c, s;
        rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        const float a = norm_buf[pair];
        const float b = norm_buf[pair + 32];
        out_v = (d < 32) ? (a * c - b * s) : (a * s + b * c);
    }
    float* dst = is_q ? (q_out + (size_t) bx * 256ull) : (k_io + (size_t) (bx - total_q) * 256ull);
    dst[d] = out_v;
}

__global__ void __launch_bounds__(256)
norm_rope_inplace_kernel(float* __restrict__ x_io, const float* __restrict__ gamma, float eps,
                         float theta_scale, float freq_scale, float corr_low, float corr_high,
                         float ext_factor, float mscale, const int32_t* __restrict__ pos,
                         const int32_t* __restrict__ mtab, int pos_div, int pos_add) {
    __shared__ float wsum[8];
    __shared__ float norm_buf[256];
    const int bx = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    float* row = x_io + (size_t) bx * 256ull;
    const float x = row[d];
    float ss = warp_sum(x * x);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? wsum[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) wsum[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    const float xn = wsum[0] * x * gamma[d];
    norm_buf[d] = xn;
    __syncthreads();

    float out_v = xn;
    if (d < 64) {
        const int pair = d < 32 ? d : (d - 32);
        const int p = (pos_div > 0) ? (pos[bx / pos_div] + pos_add) : pos[bx];
        const float theta_extrap = (float) mrope_pos(mtab, p, pair) * powf(theta_scale, (float) pair);
        float c, s;
        rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        const float a = norm_buf[pair];
        const float b = norm_buf[pair + 32];
        out_v = (d < 32) ? (a * c - b * s) : (a * s + b * c);
    }
    row[d] = out_v;
}

// ---- Batched multi-stream DFly2-QSA kernels (B <= 16 concurrent streams) ----

__global__ void __launch_bounds__(256)
prep_pos_mask_batch_kernel(const int32_t* __restrict__ base_pos_dev, const float* __restrict__ mask_emb,
                           int32_t* __restrict__ pos_q_out, int32_t* __restrict__ pos_k_out,
                           float* __restrict__ x_out, int B, int S, int NH, int NKV, int E) {
    const int b = (int) blockIdx.y;
    const int r = (int) blockIdx.x;  // 0 = pos fill, 1..S-1 = mask broadcast
    const int tid = (int) threadIdx.x;
    if (r == 0) {
        const int32_t bp = base_pos_dev[b];
        int32_t* pq = pos_q_out + (size_t) b * (size_t) S * (size_t) NH;
        const int tot_q = S * NH;
        for (int i = tid; i < tot_q; i += 256) pq[i] = bp + (i / NH);
        int32_t* pk = pos_k_out + (size_t) b * (size_t) S * (size_t) NKV;
        const int tot_k = S * NKV;
        for (int i = tid; i < tot_k; i += 256) pk[i] = bp + (i / NKV);
        return;
    }
    float* dst = x_out + ((size_t) b * (size_t) S + (size_t) r) * (size_t) E;
    const int vec_e = E >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(mask_emb);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < vec_e; i += 256) dst4[i] = src4[i];
}

__global__ void __launch_bounds__(256)
gate_add_batch_kernel(const float* __restrict__ emb0, const float* __restrict__ fused,
                      const float* __restrict__ gate, int S, int E, float* __restrict__ x_out) {
    const int b = (int) blockIdx.y;
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= E) return;
    const size_t src_off = (size_t) b * (size_t) E + (size_t) i;
    const size_t dst_off = (size_t) b * (size_t) S * (size_t) E + (size_t) i;
    x_out[dst_off] = emb0[src_off] + gate[i] * fused[src_off];
}

__global__ void __launch_bounds__(256)
gather_ptrs_f32_kernel(const float* const* __restrict__ src_ptrs, float* __restrict__ dst, int E) {
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float* src = src_ptrs[b];
    float* out = dst + (size_t) b * (size_t) E;
    const int vec = E >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(out);
    for (int i = tid; i < vec; i += 256) d4[i] = s4[i];
}

template <bool KV_INT8, int Q_ROWS, int HEADS_PER_CTA>
__global__ void __launch_bounds__(HEADS_PER_CTA * 32, Q_ROWS >= 4 ? 2 : 4)
gqa_batch_splitk_kernel(const float* __restrict__ q, const DflyQsaKvView* __restrict__ kv_views,
                        const int32_t* const* __restrict__ sel_ptrs, const int32_t* __restrict__ n_ctx_arr,
                        const float* __restrict__ k_loc, const float* __restrict__ v_loc,
                        int loc_stride, int s_loc_active, int n_q, int heads, int kv_heads, int n_splits,
                        float scale, float* __restrict__ scratch) {
    constexpr int kThreads = HEADS_PER_CTA * 32;
    constexpr bool kPackQ16 = (Q_ROWS >= 4);
    constexpr int kTileK = kTrunkOptTileK;
    __shared__ TrunkOptTileSmem<KV_INT8, kTileK> sm;
    __shared__ DflyQsaKvView sm_kv;
    __shared__ const int32_t* sm_sel_ids;
    __shared__ int sm_n_ctx;

    const int q_blocks_per_b = n_q / Q_ROWS;
    const int by = (int) blockIdx.y;
    const int b = by / q_blocks_per_b;
    const int r0_local = (by - b * q_blocks_per_b) * Q_ROWS;
    const int r0_global = b * n_q + r0_local;

    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        sm_kv = kv_views[b];
        sm_sel_ids = sel_ptrs[b];
        sm_n_ctx = n_ctx_arr[b];
    }
    __syncthreads();
    const DflyQsaKvView& kv = sm_kv;
    const int32_t* sel_ids = sm_sel_ids;
    const int n_ctx = sm_n_ctx;

    const int g = heads / kv_heads;
    const int groups_per_kv = g / HEADS_PER_CTA;
    const int bx = (int) blockIdx.x;
    const int kv_h = bx / groups_per_kv;
    const int sub_g = bx - kv_h * groups_per_kv;
    const int sp = (int) blockIdx.z;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = kv_h * g + sub_g * HEADS_PER_CTA + warp;
    const int d0 = lane * 8;
    const int grp = lane >> 3;

    uint4 qh_reg[kPackQ16 ? Q_ROWS : 1];
    float qr[kPackQ16 ? 1 : Q_ROWS][8];
    float m_reg[Q_ROWS];
    float l_reg[Q_ROWS];
    float acc[Q_ROWS][8];
#pragma unroll
    for (int qi = 0; qi < Q_ROWS; ++qi) {
        const float* q_row = q + ((size_t) (r0_global + qi) * (size_t) heads + (size_t) h) * 256ull + d0;
        const float4 qa = __ldg(reinterpret_cast<const float4*>(q_row));
        const float4 qb = __ldg(reinterpret_cast<const float4*>(q_row + 4));
        if constexpr (kPackQ16) {
            qh_reg[qi] = make_uint4(hw_u32_from_f32x2(qa.x, qa.y), hw_u32_from_f32x2(qa.z, qa.w),
                                    hw_u32_from_f32x2(qb.x, qb.y), hw_u32_from_f32x2(qb.z, qb.w));
        } else {
            qr[qi][0] = qa.x; qr[qi][1] = qa.y; qr[qi][2] = qa.z; qr[qi][3] = qa.w;
            qr[qi][4] = qb.x; qr[qi][5] = qb.y; qr[qi][6] = qb.z; qr[qi][7] = qb.w;
        }
        m_reg[qi] = -INFINITY;
        l_reg[qi] = 0.0f;
#pragma unroll
        for (int u = 0; u < 8; ++u) acc[qi][u] = 0.0f;
    }

    auto q_dot = [&](int qi, float k0, float k1, float k2, float k3, float k4, float k5, float k6, float k7) -> float {
        if constexpr (kPackQ16) {
            const uint4 qv = qh_reg[qi];
            const float2 q0 = hw_f32x2_from_u32(qv.x), q1 = hw_f32x2_from_u32(qv.y);
            const float2 q2 = hw_f32x2_from_u32(qv.z), q3 = hw_f32x2_from_u32(qv.w);
            return q0.x * k0 + q0.y * k1 + q1.x * k2 + q1.y * k3
                 + q2.x * k4 + q2.y * k5 + q3.x * k6 + q3.y * k7;
        } else {
            return qr[qi][0] * k0 + qr[qi][1] * k1 + qr[qi][2] * k2 + qr[qi][3] * k3
                 + qr[qi][4] * k4 + qr[qi][5] * k5 + qr[qi][6] * k6 + qr[qi][7] * k7;
        }
    };

    const int eff_ctx = n_ctx > 0 ? n_ctx : 0;
    const int chunk = (eff_ctx + n_splits - 1) / n_splits;
    const int c_beg = sp * chunk;
    const int c_end = (c_beg + chunk < eff_ctx) ? (c_beg + chunk) : eff_ctx;
    constexpr int kVecPerRow = TrunkOptTileSmem<KV_INT8>::kRowBytes / 16;

    for (int c_tile = c_beg; c_tile < c_end; c_tile += kTileK) {
        const int n_tile = (c_end - c_tile < kTileK) ? (c_end - c_tile) : kTileK;
        if (tid < kTileK) {
            long long phys_row = -1;
            if (tid < n_tile) {
                const int cell = __ldg(sel_ids + c_tile + tid);
                if (cell >= 0) {
                    const int page_idx = cell / kv.page_size;
                    const int off = cell - page_idx * kv.page_size;
                    const long long phys = (long long) __ldg(kv.page_table + page_idx);
                    if (phys >= 0) phys_row = (phys * kv_heads + kv_h) * kv.page_size + off;
                }
            }
            sm.row[tid] = phys_row;
        }
        __syncthreads();

        const int total_vecs = n_tile * kVecPerRow;
        for (int i = tid; i < total_vecs; i += kThreads) {
            const int c = i / kVecPerRow;
            const int j = i - c * kVecPerRow;
            const long long phys_row = sm.row[c];
            if (phys_row >= 0) {
                if constexpr (KV_INT8) {
                    *reinterpret_cast<uint4*>(&sm.k[c][j * 16]) =
                        __ldg(reinterpret_cast<const uint4*>(kv.k_q + phys_row * 256ll + j * 16));
                    *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) =
                        __ldg(reinterpret_cast<const uint4*>(kv.v_q + phys_row * 256ll + j * 16));
                } else {
                    *reinterpret_cast<uint4*>(&sm.k[c][j * 16]) =
                        __ldg(reinterpret_cast<const uint4*>(kv.k_pool + phys_row * 256ll + j * 8));
                    *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) =
                        __ldg(reinterpret_cast<const uint4*>(kv.v_pool + phys_row * 256ll + j * 8));
                }
            }
        }
        if constexpr (KV_INT8) {
            if (tid < 2 * n_tile) {
                const bool is_v = tid >= n_tile;
                const int c = is_v ? (tid - n_tile) : tid;
                const long long phys_row = sm.row[c];
                if (phys_row >= 0) {
                    if (!is_v) {
                        *reinterpret_cast<uint2*>(&sm.ks[c][0]) =
                            __ldg(reinterpret_cast<const uint2*>(kv.k_scale + phys_row * 4ll));
                    } else {
                        *reinterpret_cast<uint2*>(&sm.vs[c][0]) =
                            __ldg(reinterpret_cast<const uint2*>(kv.v_scale + phys_row * 4ll));
                    }
                }
            }
        }
        __syncthreads();

        for (int t = 0; t < n_tile; ++t) {
            if (sm.row[t] < 0) continue;
            if constexpr (KV_INT8) {
                const float ks_s = hw_f32_from_f16(sm.ks[t][grp]);
                const float vs_s = hw_f32_from_f16(sm.vs[t][grp]);
                const uint2 kr = *reinterpret_cast<const uint2*>(&sm.k[t][d0]);
                const uint2 vr = *reinterpret_cast<const uint2*>(&sm.v[t][d0]);
                const float k0 = (float) (int8_t) (kr.x & 0xffu), k1 = (float) (int8_t) ((kr.x >> 8) & 0xffu);
                const float k2 = (float) (int8_t) ((kr.x >> 16) & 0xffu), k3 = (float) (int8_t) ((kr.x >> 24) & 0xffu);
                const float k4 = (float) (int8_t) (kr.y & 0xffu), k5 = (float) (int8_t) ((kr.y >> 8) & 0xffu);
                const float k6 = (float) (int8_t) ((kr.y >> 16) & 0xffu), k7 = (float) (int8_t) ((kr.y >> 24) & 0xffu);
                const float v0 = (float) (int8_t) (vr.x & 0xffu), v1 = (float) (int8_t) ((vr.x >> 8) & 0xffu);
                const float v2 = (float) (int8_t) ((vr.x >> 16) & 0xffu), v3 = (float) (int8_t) ((vr.x >> 24) & 0xffu);
                const float v4 = (float) (int8_t) (vr.y & 0xffu), v5 = (float) (int8_t) ((vr.y >> 8) & 0xffu);
                const float v6 = (float) (int8_t) ((vr.y >> 16) & 0xffu), v7 = (float) (int8_t) ((vr.y >> 24) & 0xffu);
#pragma unroll
                for (int qi = 0; qi < Q_ROWS; ++qi) {
                    const float dot = q_dot(qi, k0, k1, k2, k3, k4, k5, k6, k7) * ks_s;
                    const float s = warp_sum(dot) * scale;
                    const float new_m = fmaxf(m_reg[qi], s);
                    const float alpha = (m_reg[qi] == -INFINITY) ? 0.0f : __expf(m_reg[qi] - new_m);
                    const float p = __expf(s - new_m);
                    l_reg[qi] = l_reg[qi] * alpha + p;
                    m_reg[qi] = new_m;
                    const float pv = vs_s * p;
                    acc[qi][0] = acc[qi][0]*alpha + pv*v0; acc[qi][1] = acc[qi][1]*alpha + pv*v1;
                    acc[qi][2] = acc[qi][2]*alpha + pv*v2; acc[qi][3] = acc[qi][3]*alpha + pv*v3;
                    acc[qi][4] = acc[qi][4]*alpha + pv*v4; acc[qi][5] = acc[qi][5]*alpha + pv*v5;
                    acc[qi][6] = acc[qi][6]*alpha + pv*v6; acc[qi][7] = acc[qi][7]*alpha + pv*v7;
                }
            } else {
                const uint4 kr = *reinterpret_cast<const uint4*>(&sm.k[t][d0 * 2]);
                const uint4 vr = *reinterpret_cast<const uint4*>(&sm.v[t][d0 * 2]);
                const float2 k0 = hw_f32x2_from_u32(kr.x), k1 = hw_f32x2_from_u32(kr.y);
                const float2 k2 = hw_f32x2_from_u32(kr.z), k3 = hw_f32x2_from_u32(kr.w);
                const float2 v0 = hw_f32x2_from_u32(vr.x), v1 = hw_f32x2_from_u32(vr.y);
                const float2 v2 = hw_f32x2_from_u32(vr.z), v3 = hw_f32x2_from_u32(vr.w);
#pragma unroll
                for (int qi = 0; qi < Q_ROWS; ++qi) {
                    const float dot = q_dot(qi, k0.x, k0.y, k1.x, k1.y, k2.x, k2.y, k3.x, k3.y);
                    const float s = warp_sum(dot) * scale;
                    const float new_m = fmaxf(m_reg[qi], s);
                    const float alpha = (m_reg[qi] == -INFINITY) ? 0.0f : __expf(m_reg[qi] - new_m);
                    const float p = __expf(s - new_m);
                    l_reg[qi] = l_reg[qi] * alpha + p;
                    m_reg[qi] = new_m;
                    acc[qi][0] = acc[qi][0]*alpha + p*v0.x; acc[qi][1] = acc[qi][1]*alpha + p*v0.y;
                    acc[qi][2] = acc[qi][2]*alpha + p*v1.x; acc[qi][3] = acc[qi][3]*alpha + p*v1.y;
                    acc[qi][4] = acc[qi][4]*alpha + p*v2.x; acc[qi][5] = acc[qi][5]*alpha + p*v2.y;
                    acc[qi][6] = acc[qi][6]*alpha + p*v3.x; acc[qi][7] = acc[qi][7]*alpha + p*v3.y;
                }
            }
        }
        __syncthreads();
    }

    if (sp == n_splits - 1) {
        const size_t b_loc_base = (size_t) b * (size_t) loc_stride;
        for (int rl = 0; rl < s_loc_active; ++rl) {
            const size_t base = ((b_loc_base + (size_t) rl) * (size_t) kv_heads + (size_t) kv_h) * 256ull + d0;
            const float4 ka = __ldg(reinterpret_cast<const float4*>(k_loc + base));
            const float4 kb = __ldg(reinterpret_cast<const float4*>(k_loc + base + 4));
            const float4 va = __ldg(reinterpret_cast<const float4*>(v_loc + base));
            const float4 vb = __ldg(reinterpret_cast<const float4*>(v_loc + base + 4));
#pragma unroll
            for (int qi = 0; qi < Q_ROWS; ++qi) {
                const float dot = q_dot(qi, ka.x, ka.y, ka.z, ka.w, kb.x, kb.y, kb.z, kb.w);
                const float s = warp_sum(dot) * scale;
                const float new_m = fmaxf(m_reg[qi], s);
                const float alpha = (m_reg[qi] == -INFINITY) ? 0.0f : __expf(m_reg[qi] - new_m);
                const float p = __expf(s - new_m);
                acc[qi][0] = acc[qi][0]*alpha + p*va.x; acc[qi][1] = acc[qi][1]*alpha + p*va.y;
                acc[qi][2] = acc[qi][2]*alpha + p*va.z; acc[qi][3] = acc[qi][3]*alpha + p*va.w;
                acc[qi][4] = acc[qi][4]*alpha + p*vb.x; acc[qi][5] = acc[qi][5]*alpha + p*vb.y;
                acc[qi][6] = acc[qi][6]*alpha + p*vb.z; acc[qi][7] = acc[qi][7]*alpha + p*vb.w;
                l_reg[qi] = l_reg[qi] * alpha + p;
                m_reg[qi] = new_m;
            }
        }
    }

    constexpr size_t stride = static_cast<size_t>(kDflyQsaTrunkOptScratchStride);
#pragma unroll
    for (int qi = 0; qi < Q_ROWS; ++qi) {
        float* dst = scratch + (((size_t) (r0_global + qi) * (size_t) heads + (size_t) h) * (size_t) n_splits + (size_t) sp) * stride;
        *reinterpret_cast<float4*>(dst + d0) = make_float4(acc[qi][0], acc[qi][1], acc[qi][2], acc[qi][3]);
        *reinterpret_cast<float4*>(dst + d0 + 4) = make_float4(acc[qi][4], acc[qi][5], acc[qi][6], acc[qi][7]);
        if (lane == 0) {
            dst[256] = m_reg[qi];
            dst[257] = l_reg[qi];
        }
    }
}

__global__ void __launch_bounds__(256)
hc_norm_concat_batch_kernel(const float* __restrict__ h_norm, const float* __restrict__ pe,
                            const float* __restrict__ embed_norm_w, float* __restrict__ cat_out,
                            int S, int slot_r, int E, float eps) {
    __shared__ float wsum[8];
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* h_row = h_norm + ((size_t) b * (size_t) S + (size_t) slot_r) * (size_t) E;
    const float* pe_row = pe + (size_t) b * (size_t) E;
    float* dst = cat_out + (size_t) b * (size_t) (2 * E);
    float ss = 0.0f;
    for (int i = tid; i < E; i += 256) {
        const float v = pe_row[i];
        ss += v * v;
        dst[i] = h_row[i];
    }
    ss = warp_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? wsum[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) wsum[0] = rsqrtf(tot / (float) E + eps);
    }
    __syncthreads();
    const float rinv = wsum[0];
    for (int i = tid; i < E; i += 256) dst[E + i] = pe_row[i] * rinv * embed_norm_w[i];
}

__global__ void __launch_bounds__(256)
hc_norm_concat_pack_batch_kernel(const float* __restrict__ h_norm, const float* __restrict__ pe,
                                 const float* __restrict__ embed_norm_w, uint16_t* __restrict__ act_out,
                                 int S, int slot_r, int E, float eps) {
    __shared__ float wsum[8];
    const int b = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* h_row = h_norm + ((size_t) b * (size_t) S + (size_t) slot_r) * (size_t) E;
    const float* pe_row = pe + (size_t) b * (size_t) E;
    uint16_t* dst = act_out + (size_t) b * (size_t) (2 * E);
    float ss = 0.0f;
    for (int i = tid; i < E; i += 256) {
        const float v = pe_row[i];
        ss += v * v;
        dst[i] = __bfloat16_as_ushort(__float2bfloat16_rn(h_row[i]));
    }
    ss = warp_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? wsum[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) wsum[0] = rsqrtf(tot / (float) E + eps);
    }
    __syncthreads();
    const float rinv = wsum[0];
    for (int i = tid; i < E; i += 256) {
        dst[E + i] = __bfloat16_as_ushort(__float2bfloat16_rn(pe_row[i] * rinv * embed_norm_w[i]));
    }
}

__global__ void __launch_bounds__(256)
add3_conf_q81_batch_kernel(const float* __restrict__ z, const float* __restrict__ hc_down,
                           const float* __restrict__ hc_o, float* __restrict__ hc_h_out,
                           DflyQ81Block* __restrict__ xq_q81_out, const float* __restrict__ w,
                           const float* __restrict__ b_bias, int S, int slot_r, int E,
                           float* __restrict__ out_prob) {
    __shared__ float wsum[8];
    const int bi = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* z_row = z + ((size_t) bi * (size_t) S + (size_t) slot_r) * (size_t) E;
    const float* d_row = hc_down + (size_t) bi * (size_t) E;
    const float* o_row = hc_o + (size_t) bi * (size_t) E;
    float* h_dst = hc_h_out + (size_t) bi * (size_t) E;
    DflyQ81Block* q_dst = xq_q81_out ? (xq_q81_out + (size_t) bi * (size_t) (E >> 5)) : nullptr;
    float s = 0.0f;
    for (int i = tid; i < E; i += 256) {
        const float h = z_row[i] + d_row[i] + o_row[i];
        h_dst[i] = h;
        if (q_dst != nullptr) {
            const float amax = warp_max(fabsf(h));
            const float bsum = warp_sum(h);
            const float d = q8_1_finite(amax / 127.0f);
            const int blk = i >> 5;
            q_dst[blk].qs[lane] = q8_1_quant(h, d, amax);
            if (lane == 0) q_dst[blk].ds = q8_1_ds(d, bsum);
        }
        s += h * w[i];
    }
    s = warp_sum(s);
    if (lane == 0) wsum[warp] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = b_bias[0];
        for (int i = 0; i < 8; ++i) tot += wsum[i];
        out_prob[bi] = 1.0f / (1.0f + expf(-tot));
    }
}

__global__ void __launch_bounds__(256)
add3_batch_kernel(const float* __restrict__ z, const float* __restrict__ hc_down,
                  const float* __restrict__ hc_o, float* __restrict__ out,
                  int S, int slot_r, int E) {
    const int b = (int) blockIdx.y;
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= E) return;
    const size_t z_off = ((size_t) b * (size_t) S + (size_t) slot_r) * (size_t) E + (size_t) i;
    const size_t b_off = (size_t) b * (size_t) E + (size_t) i;
    out[b_off] = z[z_off] + hc_down[b_off] + hc_o[b_off];
}

__global__ void __launch_bounds__(256)
conf_batch_kernel(const float* __restrict__ x, const float* __restrict__ w,
                  const float* __restrict__ b_bias, int E, float* __restrict__ out_prob) {
    const int bi = (int) blockIdx.x;
    conf_sigmoid_stage(x + (size_t) bi * (size_t) E, w, b_bias, E, out_prob + bi);
}

__global__ void __launch_bounds__(1024)
argmax_f32_batch_kernel(const float* __restrict__ logits, int n_vocab, int32_t* __restrict__ out_ids) {
    const int bi = (int) blockIdx.x;
    argmax_f32_stage(logits + (size_t) bi * (size_t) n_vocab, n_vocab, out_ids + bi);
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt dfly2-qsa", "%s: %s", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dfly2-qsa CUDA error: ") + what + ": " + cudaGetErrorString(e));
    }
}

}  // namespace

void dfly2_qsa_gate_add(const float* base, const float* fused, const float* gate,
                        int cols, float valid_scale, float* out, void* stream) {
    if (cols <= 0) return;
    gate_add_kernel<<<(cols + 255) / 256, 256, 0, (cudaStream_t) stream>>>(base, fused, gate, cols, valid_scale, out);
    check_cuda("gate_add");
}

void dfly2_qsa_split_q(const float* q_raw, float* q_out, int rows, int heads, int hd, void* stream) {
    const int total_heads = rows * heads;
    if (total_heads <= 0 || hd <= 0) return;
    split_q_kernel<<<total_heads, 256, 0, (cudaStream_t) stream>>>(q_raw, q_out, total_heads, hd);
    check_cuda("split_q");
}

void dfly2_qsa_add3(const float* a, const float* b, const float* c, float* out, int n, void* stream) {
    if (n <= 0) return;
    add3_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(a, b, c, out, n);
    check_cuda("add3");
}

void dfly2_qsa_gqa_attn(const float* q, const DflyQsaKvView& kv, const int32_t* sel_ids, int n_ctx,
                        const float* k_loc, const float* v_loc, int s_loc_active,
                        int n_q, int heads, int kv_heads, int hd, float scale,
                        float* scratch, float* out, void* stream) {
    if (hd != 256 || heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0 || n_q <= 0 || s_loc_active <= 0) {
        throw std::invalid_argument("dfly2_qsa_gqa_attn: invalid geometry (requires hd=256 and valid GQA heads)");
    }
    if (n_ctx < 0) n_ctx = 0;
    if (n_q == 1 && n_ctx >= 64 && scratch != nullptr) {
        gqa_splitk_kernel<<<dim3((unsigned) heads, kAttnSplits), kAttnThreads, 0, (cudaStream_t) stream>>>(
            q, kv, sel_ids, n_ctx, k_loc, v_loc, s_loc_active, heads, kv_heads, hd, scale, scratch);
        check_cuda("gqa_splitk");
        gqa_splitk_merge_kernel<<<(unsigned) heads, kAttnThreads, 0, (cudaStream_t) stream>>>(
            scratch, heads, hd, out);
        check_cuda("gqa_splitk_merge");
    } else {
        gqa_block_kernel<<<dim3((unsigned) heads, (unsigned) n_q), kAttnThreads, 0, (cudaStream_t) stream>>>(
            q, kv, sel_ids, n_ctx, k_loc, v_loc, s_loc_active, heads, kv_heads, hd, scale, out);
        check_cuda("gqa_block");
    }
}

DflyQsaTrunkDispatch dfly2_qsa_gqa_attn_trunk_opt(const float* q, const DflyQsaKvView& kv, const int32_t* sel_ids, int n_ctx,
                                                  const float* k_loc, const float* v_loc, int s_loc_active,
                                                  int n_q, int heads, int kv_heads, int hd, float scale,
                                                  float* scratch, int64_t scratch_floats, float* out, void* stream,
                                                  bool causal_head) {
    if (hd != 256 || heads <= 0 || kv_heads <= 0 || (heads % kv_heads) != 0 || n_q <= 0 || s_loc_active <= 0) {
        throw std::invalid_argument("dfly2_qsa_gqa_attn_trunk_opt: invalid geometry (requires hd=256 and valid GQA heads)");
    }
    if (n_ctx < 0) n_ctx = 0;
    DflyQsaTrunkDispatch disp =
        dfly2_qsa_classify_trunk_dispatch(true, n_q, n_ctx, heads, kv_heads, hd, scratch, scratch_floats, causal_head);
    if (disp == DflyQsaTrunkDispatch::OptSplitK &&
        !dfly2_qsa_trunk_opt_inputs_aligned(q, kv, k_loc, v_loc, scratch)) {
        disp = DflyQsaTrunkDispatch::FallbackUnalignedScratch;
    }
    // Safe fallback to frozen gqa_block_kernel whenever geometry, alignment, scratch capacity, or empty target context does not fit.
    if (disp != DflyQsaTrunkDispatch::OptSplitK) {
        gqa_block_kernel<<<dim3((unsigned) heads, (unsigned) n_q), kAttnThreads, 0, (cudaStream_t) stream>>>(
            q, kv, sel_ids, n_ctx, k_loc, v_loc, s_loc_active, heads, kv_heads, hd, scale, out);
        check_cuda("gqa_block_fallback");
        return disp;
    }
    const int n_splits = causal_head ? kDflyQsaHeadOptSplits : kDflyQsaTrunkOptSplits;
    const int g = heads / kv_heads;
    const bool use_h8 = (g % 8) == 0;
    const bool use_q2 = use_h8 && !causal_head && (n_q >= 2) && ((n_q % 2) == 0);
    const cudaStream_t st = (cudaStream_t) stream;
    if (use_q2) {
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) (n_q / 2), (unsigned) n_splits);
        if (kv.kv_int8) {
            gqa_trunk_opt_splitk_kernel<true, 2, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, n_ctx, nullptr, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        } else {
            gqa_trunk_opt_splitk_kernel<false, 2, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, n_ctx, nullptr, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        }
    } else if (use_h8) {
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) n_q, (unsigned) n_splits);
        if (kv.kv_int8) {
            gqa_trunk_opt_splitk_kernel<true, 1, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, n_ctx, nullptr, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        } else {
            gqa_trunk_opt_splitk_kernel<false, 1, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, n_ctx, nullptr, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        }
    } else {
        const dim3 grid((unsigned) (kv_heads * (g / 4)), (unsigned) n_q, (unsigned) n_splits);
        if (kv.kv_int8) {
            gqa_trunk_opt_splitk_kernel<true, 1, 4><<<grid, 128, 0, st>>>(
                q, kv, sel_ids, n_ctx, nullptr, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        } else {
            gqa_trunk_opt_splitk_kernel<false, 1, 4><<<grid, 128, 0, st>>>(
                q, kv, sel_ids, n_ctx, nullptr, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        }
    }
    check_cuda("gqa_trunk_opt_splitk");
    gqa_trunk_opt_merge_kernel<<<dim3((unsigned) heads, (unsigned) n_q), 256, 0, st>>>(
        scratch, heads, n_splits, out);
    check_cuda("gqa_trunk_opt_merge");
    return DflyQsaTrunkDispatch::OptSplitK;
}

void dfly2_qsa_gqa_attn_opt_dev(const float* q, const DflyQsaKvView& kv, const int32_t* sel_ids,
                                const int32_t* n_ctx_dev, const float* k_loc, const float* v_loc,
                                int s_loc_active, int n_q, int heads, int kv_heads, int hd, float scale,
                                int n_splits, float* scratch, float* out, void* stream) {
    (void) hd;
    const int g = heads / kv_heads;
    const bool use_h8 = (g % 8) == 0;
    const bool use_mma = use_h8 && !kv.kv_int8 && (n_q == 8) && (s_loc_active <= 16);
    const bool use_q4 = use_h8 && (n_q >= 4) && ((n_q % 4) == 0);
    const bool use_q2 = use_h8 && (n_q >= 2) && ((n_q % 2) == 0);
    const cudaStream_t st = (cudaStream_t) stream;
    if (use_mma) {
        ensure_mma_trunk_smem();
        const dim3 grid((unsigned) (kv_heads * (g / 8)), 1u, (unsigned) n_splits);
        gqa_trunk_opt_mma_splitk_kernel<<<grid, 128, sizeof(MmaTrunkSmem), st>>>(
            q, kv, sel_ids, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
    } else if (use_q4) {
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) (n_q / 4), (unsigned) n_splits);
        if (kv.kv_int8) {
            gqa_trunk_opt_splitk_kernel<true, 4, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, 0, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        } else {
            gqa_trunk_opt_splitk_kernel<false, 4, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, 0, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        }
    } else if (use_q2) {
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) (n_q / 2), (unsigned) n_splits);
        if (kv.kv_int8) {
            gqa_trunk_opt_splitk_kernel<true, 2, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, 0, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        } else {
            gqa_trunk_opt_splitk_kernel<false, 2, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, 0, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        }
    } else if (use_h8) {
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) n_q, (unsigned) n_splits);
        if (kv.kv_int8) {
            gqa_trunk_opt_splitk_kernel<true, 1, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, 0, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        } else if (n_q == 1) {
            gqa_head_opt_cpasync_splitk_kernel<<<grid, 256, 0, st>>>(
                q, kv, sel_ids, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        } else {
            gqa_trunk_opt_splitk_kernel<false, 1, 8><<<grid, 256, 0, st>>>(
                q, kv, sel_ids, 0, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        }
    } else {
        const dim3 grid((unsigned) (kv_heads * (g / 4)), (unsigned) n_q, (unsigned) n_splits);
        if (kv.kv_int8) {
            gqa_trunk_opt_splitk_kernel<true, 1, 4><<<grid, 128, 0, st>>>(
                q, kv, sel_ids, 0, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        } else {
            gqa_trunk_opt_splitk_kernel<false, 1, 4><<<grid, 128, 0, st>>>(
                q, kv, sel_ids, 0, n_ctx_dev, k_loc, v_loc, s_loc_active, heads, kv_heads, n_splits, scale, scratch);
        }
    }
    check_cuda("gqa_trunk_opt_splitk_dev");
    gqa_trunk_opt_merge_kernel<<<dim3((unsigned) heads, (unsigned) n_q), 256, 0, st>>>(
        scratch, heads, n_splits, out);
    check_cuda("gqa_trunk_opt_merge_dev");
}

void dfly2_qsa_prep_pos_mask(const int32_t* base_pos_dev, const float* mask_emb,
                             int32_t* pos_q_out, int32_t* pos_k_out, float* x_out,
                             int S, int NH, int NKV, int E, void* stream) {
    prep_pos_mask_kernel<<<(unsigned) S, 256, 0, (cudaStream_t) stream>>>(
        base_pos_dev, mask_emb, pos_q_out, pos_k_out, x_out, S, NH, NKV, E);
    check_cuda("prep_pos_mask");
}

void dfly2_qsa_hc_norm_concat(const float* h_norm_row, const float* pe, const float* embed_norm_w,
                              float* cat_out, int E, float eps, void* stream) {
    hc_norm_concat_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        h_norm_row, pe, embed_norm_w, cat_out, E, eps);
    check_cuda("hc_norm_concat");
}

void dfly2_qsa_hc_norm_concat_pack(const float* h_norm_row, const float* pe, const float* embed_norm_w,
                                   void* act_bf16_out, int E, float eps, void* stream) {
    hc_norm_concat_pack_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        h_norm_row, pe, embed_norm_w, static_cast<uint16_t*>(act_bf16_out), E, eps);
    check_cuda("hc_norm_concat_pack");
}

void dfly2_qsa_conf_cond(const float* x, const float* w, const float* b, int cols,
                         float* out_prob, int32_t* made_dev, float conf_clip, int step_idx,
                         const int32_t* want_dev, uint64_t lm_handle, uint64_t next_step_handle,
                         bool has_next, void* stream, float cum_clip) {
    conf_cond_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        x, w, b, cols, out_prob, made_dev, conf_clip, cum_clip, step_idx, want_dev,
        static_cast<cudaGraphConditionalHandle>(lm_handle),
        static_cast<cudaGraphConditionalHandle>(next_step_handle),
        has_next ? 1 : 0);
    check_cuda("conf_cond");
}

void dfly2_qsa_add3_conf_cond_pack(const float* z_row, const float* hc_down, const float* hc_o,
                                   float* hc_h_out, void* act_bf16_out,
                                   const float* w, const float* b, int cols,
                                   float* out_prob, int32_t* made_dev, float conf_clip, int step_idx,
                                   const int32_t* want_dev, uint64_t lm_handle, uint64_t next_step_handle,
                                   bool has_next, void* stream, float cum_clip,
                                   const float* cum_clip_dev, void* xq_q81_out) {
    add3_conf_cond_pack_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        z_row, hc_down, hc_o, hc_h_out, static_cast<uint16_t*>(act_bf16_out),
        static_cast<DflyQ81Block*>(xq_q81_out),
        w, b, cols, out_prob, made_dev, conf_clip, cum_clip, cum_clip_dev, step_idx, want_dev,
        static_cast<cudaGraphConditionalHandle>(lm_handle),
        static_cast<cudaGraphConditionalHandle>(next_step_handle),
        has_next ? 1 : 0);
    check_cuda("add3_conf_cond_pack");
}

void dfly2_qsa_capture_row(const float* src_hidden, float* dst_hidden, int E,
                           const int32_t* sel0, const int32_t* sel1, const int32_t* sel2,
                           const int32_t* sel3, const int32_t* sel4,
                           int32_t* dst_sel, int cap, int width, void* stream) {
    const unsigned blocks = width > 0 ? 6u : 1u;
    capture_row_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        src_hidden, dst_hidden, E, sel0, sel1, sel2, sel3, sel4, dst_sel, cap, width);
    check_cuda("capture_row");
}

void dfly2_qsa_capture_rows_batch(const DflyQsaCaptureBatchArgs& args, void* stream) {
    if (args.count <= 0) return;
    capture_rows_batch_kernel<<<dim3(6u, (unsigned) args.count), 256, 0, (cudaStream_t) stream>>>(args);
    check_cuda("capture_rows_batch");
}

void dfly2_qsa_conf_sigmoid(const float* x, const float* w, const float* b, int cols, float* out_prob, void* stream) {
    if (cols <= 0) return;
    conf_sigmoid_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x, w, b, cols, out_prob);
    check_cuda("conf_sigmoid");
}

void dfly2_qsa_pack_q4(const void* src, void* dst, int blocks, void* stream) {
    dfly2_pack_q4_kernel<<<(blocks + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst), blocks);
    check_cuda("pack_q4");
}

void dfly2_qsa_argmax_f32(const float* logits, int n_vocab, int32_t* out_id, void* stream) {
    if (n_vocab <= 0) return;
    argmax_f32_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, out_id);
    check_cuda("argmax_f32");
}

void dfly2_qsa_qk_norm_rope(const float* q_raw, float* q_out, const float* q_norm,
                            float* k_io, const float* k_norm,
                            int rows, int heads, int kv_heads, int hd, int n_rot,
                            float eps, const int32_t* pos_q, const int32_t* pos_k, void* stream) {
    (void) hd;
    const RopeScaling& sc = rope_scaling();
    const float theta_scale = powf((float) sc.freq_base, -2.0f / (float) n_rot);
    const RopeKernelArgs ka = sc.kernel_args(n_rot);
    const int blocks = rows * (heads + kv_heads);
    qk_norm_rope_kernel<<<(unsigned) blocks, 256, 0, (cudaStream_t) stream>>>(
        q_raw, q_out, q_norm, k_io, k_norm, rows, heads, kv_heads, eps,
        theta_scale, ka.freq_scale, ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor,
        pos_q, pos_k, mrope_table());
    check_cuda("qk_norm_rope");
}

void dfly2_qsa_norm_rope_inplace(float* x_io, const float* norm_w, int rows, int hd, int n_rot,
                                 float eps, const int32_t* pos, void* stream,
                                 int pos_div, int pos_add) {
    (void) hd;
    const RopeScaling& sc = rope_scaling();
    const float theta_scale = powf((float) sc.freq_base, -2.0f / (float) n_rot);
    const RopeKernelArgs ka = sc.kernel_args(n_rot);
    norm_rope_inplace_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x_io, norm_w, eps, theta_scale, ka.freq_scale, ka.corr_low, ka.corr_high, ka.ext_factor, ka.attn_factor,
        pos, mrope_table(), pos_div, pos_add);
    check_cuda("norm_rope_inplace");
}

void dfly2_qsa_prep_pos_mask_batch(const int32_t* base_pos_dev, const float* mask_emb,
                                   int32_t* pos_q_out, int32_t* pos_k_out, float* x_out,
                                   int B, int S, int NH, int NKV, int E, void* stream) {
    prep_pos_mask_batch_kernel<<<dim3((unsigned) S, (unsigned) B), 256, 0, (cudaStream_t) stream>>>(
        base_pos_dev, mask_emb, pos_q_out, pos_k_out, x_out, B, S, NH, NKV, E);
    check_cuda("prep_pos_mask_batch");
}

void dfly2_qsa_gate_add_batch(const float* emb0, const float* fused, const float* gate,
                              int B, int S, int E, float* x_out, void* stream) {
    gate_add_batch_kernel<<<dim3((unsigned) ((E + 255) / 256), (unsigned) B), 256, 0, (cudaStream_t) stream>>>(
        emb0, fused, gate, S, E, x_out);
    check_cuda("gate_add_batch");
}

void dfly2_qsa_gather_ptrs_f32(const float* const* src_ptrs, float* dst, int B, int E, void* stream) {
    gather_ptrs_f32_kernel<<<(unsigned) B, 256, 0, (cudaStream_t) stream>>>(src_ptrs, dst, E);
    check_cuda("gather_ptrs_f32");
}

void dfly2_qsa_gqa_attn_batch_dev(const float* q, const DflyQsaKvView* kv_views_dev,
                                  const int32_t* const* sel_ptrs_dev, const int32_t* n_ctx_dev,
                                  const float* k_loc, const float* v_loc, int loc_stride,
                                  int s_loc_active, int B, int n_q, int heads, int kv_heads, int hd,
                                  float scale, int n_splits, float* scratch, float* out, void* stream) {
    (void) hd;
    const int g = heads / kv_heads;
    const bool use_q4 = (g % 8) == 0 && n_q >= 4 && (n_q % 4) == 0;
    const bool use_q2 = (g % 8) == 0 && n_q >= 2 && (n_q % 2) == 0;
    const cudaStream_t st = (cudaStream_t) stream;
    // Assume homogeneous kv_int8 across slots (same session KV format); FP16 default here, checked at caller if INT8.
    // Note: pass kv_int8 via n_splits sign bit if negative? Better: read kv_views_dev[0] is device ptr, so caller
    // passes positive n_splits for FP16 and negative (-n_splits) for INT8!
    const bool is_int8 = n_splits < 0;
    const int sp = is_int8 ? -n_splits : n_splits;
    const bool use_mma = (g % 8) == 0 && !is_int8 && n_q == 8 && s_loc_active <= 16;
    if (use_mma) {
        ensure_mma_trunk_smem();
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) B, (unsigned) sp);
        gqa_batch_mma_splitk_kernel<<<grid, 128, sizeof(MmaTrunkSmem), st>>>(
            q, kv_views_dev, sel_ptrs_dev, n_ctx_dev, k_loc, v_loc, loc_stride, s_loc_active,
            n_q, heads, kv_heads, sp, scale, scratch);
    } else if (use_q4) {
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) (B * (n_q / 4)), (unsigned) sp);
        if (is_int8) {
            gqa_batch_splitk_kernel<true, 4, 8><<<grid, 256, 0, st>>>(
                q, kv_views_dev, sel_ptrs_dev, n_ctx_dev, k_loc, v_loc, loc_stride, s_loc_active,
                n_q, heads, kv_heads, sp, scale, scratch);
        } else {
            gqa_batch_splitk_kernel<false, 4, 8><<<grid, 256, 0, st>>>(
                q, kv_views_dev, sel_ptrs_dev, n_ctx_dev, k_loc, v_loc, loc_stride, s_loc_active,
                n_q, heads, kv_heads, sp, scale, scratch);
        }
    } else if (use_q2) {
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) (B * (n_q / 2)), (unsigned) sp);
        if (is_int8) {
            gqa_batch_splitk_kernel<true, 2, 8><<<grid, 256, 0, st>>>(
                q, kv_views_dev, sel_ptrs_dev, n_ctx_dev, k_loc, v_loc, loc_stride, s_loc_active,
                n_q, heads, kv_heads, sp, scale, scratch);
        } else {
            gqa_batch_splitk_kernel<false, 2, 8><<<grid, 256, 0, st>>>(
                q, kv_views_dev, sel_ptrs_dev, n_ctx_dev, k_loc, v_loc, loc_stride, s_loc_active,
                n_q, heads, kv_heads, sp, scale, scratch);
        }
    } else {
        const dim3 grid((unsigned) (kv_heads * (g / 8)), (unsigned) (B * n_q), (unsigned) sp);
        if (is_int8) {
            gqa_batch_splitk_kernel<true, 1, 8><<<grid, 256, 0, st>>>(
                q, kv_views_dev, sel_ptrs_dev, n_ctx_dev, k_loc, v_loc, loc_stride, s_loc_active,
                n_q, heads, kv_heads, sp, scale, scratch);
        } else if (n_q == 1) {
            gqa_head_batch_cpasync_splitk_kernel<<<grid, 256, 0, st>>>(
                q, kv_views_dev, sel_ptrs_dev, n_ctx_dev, k_loc, v_loc, loc_stride, s_loc_active,
                heads, kv_heads, sp, scale, scratch);
        } else {
            gqa_batch_splitk_kernel<false, 1, 8><<<grid, 256, 0, st>>>(
                q, kv_views_dev, sel_ptrs_dev, n_ctx_dev, k_loc, v_loc, loc_stride, s_loc_active,
                n_q, heads, kv_heads, sp, scale, scratch);
        }
    }
    check_cuda("gqa_batch_splitk");
    gqa_trunk_opt_merge_kernel<<<dim3((unsigned) heads, (unsigned) (B * n_q)), 256, 0, st>>>(
        scratch, heads, sp, out);
    check_cuda("gqa_batch_merge");
}

void dfly2_qsa_hc_norm_concat_batch(const float* h_norm, const float* pe, const float* embed_norm_w,
                                    float* cat_out, int B, int S, int slot_r, int E, float eps, void* stream) {
    hc_norm_concat_batch_kernel<<<(unsigned) B, 256, 0, (cudaStream_t) stream>>>(
        h_norm, pe, embed_norm_w, cat_out, S, slot_r, E, eps);
    check_cuda("hc_norm_concat_batch");
}

void dfly2_qsa_hc_norm_concat_pack_batch(const float* h_norm, const float* pe, const float* embed_norm_w,
                                         void* act_bf16_out, int B, int S, int slot_r, int E, float eps, void* stream) {
    hc_norm_concat_pack_batch_kernel<<<(unsigned) B, 256, 0, (cudaStream_t) stream>>>(
        h_norm, pe, embed_norm_w, static_cast<uint16_t*>(act_bf16_out), S, slot_r, E, eps);
    check_cuda("hc_norm_concat_pack_batch");
}

void dfly2_qsa_add3_batch(const float* z, const float* hc_down, const float* hc_o, float* out,
                          int B, int S, int slot_r, int E, void* stream) {
    add3_batch_kernel<<<dim3((unsigned) ((E + 255) / 256), (unsigned) B), 256, 0, (cudaStream_t) stream>>>(
        z, hc_down, hc_o, out, S, slot_r, E);
    check_cuda("add3_batch");
}

void dfly2_qsa_add3_conf_q81_batch(const float* z, const float* hc_down, const float* hc_o, float* hc_h_out,
                                   void* xq_q81_out, const float* w, const float* b_bias,
                                   int B, int S, int slot_r, int E, float* out_prob, void* stream) {
    add3_conf_q81_batch_kernel<<<(unsigned) B, 256, 0, (cudaStream_t) stream>>>(
        z, hc_down, hc_o, hc_h_out, static_cast<DflyQ81Block*>(xq_q81_out), w, b_bias, S, slot_r, E, out_prob);
    check_cuda("add3_conf_q81_batch");
}

void dfly2_qsa_conf_batch(const float* x, const float* w, const float* b, int B, int E,
                          float* out_prob, void* stream) {
    conf_batch_kernel<<<(unsigned) B, 256, 0, (cudaStream_t) stream>>>(x, w, b, E, out_prob);
    check_cuda("conf_batch");
}

void dfly2_qsa_argmax_f32_batch(const float* logits, int B, int n_vocab, int32_t* out_ids, void* stream) {
    if (B <= 0 || n_vocab <= 0) return;
    argmax_f32_batch_kernel<<<(unsigned) B, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, out_ids);
    check_cuda("argmax_f32_batch");
}

int dfly2_qsa_opt_trunk_splits(int batch_size, int max_splits) {
    const int sms = gqa_device_sm_count();
    const int b = batch_size > 0 ? batch_size : 1;
    const int target_ctas = (b == 1) ? sms : (2 * sms);
    int sp = target_ctas / (2 * b);
    if (sp < 1) sp = 1;
    if (sp > max_splits) sp = max_splits;
    return sp;
}

int dfly2_qsa_opt_head_splits(int batch_size, int max_splits) {
    const int sms = gqa_device_sm_count();
    const int b = batch_size > 0 ? batch_size : 1;
    const int target_ctas = (b == 1) ? sms : (4 * sms);
    int sp = target_ctas / (2 * b);
    if (sp < 1) sp = 1;
    if (sp > max_splits) sp = max_splits;
    return sp;
}

int dfly2_qsa_device_sm_count() {
    return gqa_device_sm_count();
}

}  // namespace basalt::kernels
