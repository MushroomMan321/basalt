// src/kernels/cuda/q80_screen.cu - see include/basalt/kernels/q80_screen.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose one-column Q8_0 arithmetic the exact rows repeat.
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int WARP = 32;

struct Q80B {
    __half d;
    int8_t qs[32];
};
struct Q81B {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && sizeof(Q81B) == 36);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, WARP);
    return x;
}

// A Q8_0 word of a block's codes (the blocks are 2-byte aligned).
__device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// One thread per 32-weight group: the group's Q8_0 values fitted into the copy.
template <int N_IN>
__global__ void q80_screen_pack_kernel(const Q80B* __restrict__ head, int64_t n_rows, uint4* __restrict__ wq,
                                       uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * NB) return;
    const int64_t row = i / NB;
    const int g = (int) (i % NB);
    const Q80B* b = head + (size_t) row * NB + g;
    const float d = __half2float(b->d);
    float w[32];
    for (int l = 0; l < 32; ++l) w[l] = d * (float) b->qs[l];
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

template <int N_IN>
__global__ void __launch_bounds__(128) q80_screen_score_kernel(const uint4* __restrict__ wq,
                                                               const uint32_t* __restrict__ sc,
                                                               const px::X81* __restrict__ x, int n_rows,
                                                               float2* __restrict__ cand, float2* __restrict__ part) {
    __shared__ px::ScoreShared<N_IN> sh;
    px::score_tile<N_IN, false>(sh, (int) blockIdx.x, wq, sc, x, n_rows, nullptr, cand, part);
}

// Batched 2-bit screen scoring: reads the 2-bit screen weights ONCE across B (2..4) activations!
template <int N_IN, int B>
__global__ void __launch_bounds__(128) q80_screen_score_batch_kernel(const uint4* __restrict__ wq,
                                                                     const uint32_t* __restrict__ sc,
                                                                     const px::X81* __restrict__ x_batch,
                                                                     int n_rows, int n_tiles,
                                                                     size_t slot_stride_f2,
                                                                     float2* __restrict__ scratch_f2) {
    constexpr int NB = N_IN / 32;
    constexpr int kNw4 = N_IN / 64;
    constexpr int NW = kNw4 / 4;
    __shared__ int xi[B][N_IN / 4];
    __shared__ float xs[B][NB], xdd[B][NB];
    __shared__ float red[4][32];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tile = (int) blockIdx.x;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    pdl_wait();
#pragma unroll
    for (int b = 0; b < B; ++b) {
        const px::X81* xb = x_batch + (size_t) b * NB;
        for (int i = tid; i < N_IN / 4; i += 128) xi[b][i] = reinterpret_cast<const int*>(xb[i / 8].qs)[i % 8];
        if (tid < NB) {
            const int* q = reinterpret_cast<const int*>(xb[tid].qs);
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum = DP4A(0x01010101, q[i], sum);
            const float d8 = __low2float(xb[tid].ds);
            xdd[b][tid] = d8;
            xs[b][tid] = d8 * (float) sum;
        }
    }
    __syncthreads();

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                int P = 0;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint32_t v = ww[2 * h + c];
                    const int4 x0 = *reinterpret_cast<const int4*>(&xi[b][g * 8 + c * 4]);
                    P = DP4A((int) (v & 0x03030303u), x0.x, P);
                    P = DP4A((int) ((v >> 2) & 0x03030303u), x0.y, P);
                    P = DP4A((int) ((v >> 4) & 0x03030303u), x0.z, P);
                    P = DP4A((int) ((v >> 6) & 0x03030303u), x0.w, P);
                }
                acc[b] += sg * (xdd[b][g] * (float) P - 1.5f * xs[b][g]);
            }
        }
    }

    const int row = tile * 32 + lane;
#pragma unroll
    for (int b = 0; b < B; ++b) {
        red[warp][lane] = acc[b];
        __syncthreads();
        if (warp == 0) {
            float v = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
            if (row >= n_rows) v = __int_as_float(0xff800000);
            float m = v;
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            float e = v > __int_as_float(0xff800000) ? __expf(v - m) : 0.0f;
#pragma unroll
            for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
            float2* cand = scratch_f2 + (size_t) b * slot_stride_f2;
            float2* part = cand + (size_t) n_tiles * px::kPer;
            if (lane == 0) part[tile] = make_float2(m, e);
            for (int k = 0; k < px::kPer; ++k) {
                float bv = v;
                int bi = lane;
#pragma unroll
                for (int o = 16; o; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
                if (lane == bi) v = __int_as_float(0xff800000);
            }
        }
        if (b + 1 < B) __syncthreads();
    }
}

// Dynamic-SMEM single-weight-pass 2-bit screen scoring for B = 9..16 activations.
template <int N_IN, int B_MAX>
__global__ void __launch_bounds__(128, 1) q80_screen_score_batch_dyn_kernel(
    const uint4* __restrict__ wq,
    const uint32_t* __restrict__ sc,
    const px::X81* __restrict__ x_batch,
    int n_rows, int n_tiles, int batch_n,
    size_t slot_stride_f2,
    float2* __restrict__ scratch_f2) {
    constexpr int NB = N_IN / 32;
    constexpr int kNw4 = N_IN / 64;
    constexpr int NW = kNw4 / 4;
    constexpr int kXiRow = N_IN / 4;
    extern __shared__ int smem_dyn[];
    int* xi = smem_dyn;                                             // [batch_n][N_IN / 4]
    float* xs = reinterpret_cast<float*>(xi + batch_n * kXiRow);    // [batch_n][NB]
    float* xdd = xs + batch_n * NB;                                 // [batch_n][NB]
    float* red = xdd + batch_n * NB;                                // [4][32]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tile = (int) blockIdx.x;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
    uint4 w[NW];
    uint32_t s[NW];
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        w[j] = __ldcs(wq + base + (size_t) j * 32);
        s[j] = __ldcs(sc + base + (size_t) j * 32);
    }
    pdl_wait();
    for (int b = 0; b < batch_n; ++b) {
        const px::X81* xb = x_batch + (size_t) b * NB;
        int* xi_b = xi + b * kXiRow;
        for (int i = tid; i < kXiRow; i += 128) xi_b[i] = reinterpret_cast<const int*>(xb[i / 8].qs)[i % 8];
        if (tid < NB) {
            const int* q = reinterpret_cast<const int*>(xb[tid].qs);
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum = DP4A(0x01010101, q[i], sum);
            const float d8 = __low2float(xb[tid].ds);
            xdd[b * NB + tid] = d8;
            xs[b * NB + tid] = d8 * (float) sum;
        }
    }
    __syncthreads();

    float acc[B_MAX];
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int w4 = warp * NW + j;
        const uint32_t ww[4] = {w[j].x, w[j].y, w[j].z, w[j].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (s[j] >> 16) : (s[j] & 0xffff))));
            for (int b = 0; b < batch_n; ++b) {
                int P = 0;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint32_t v = ww[2 * h + c];
                    const int4 x0 = *reinterpret_cast<const int4*>(&xi[b * kXiRow + g * 8 + c * 4]);
                    P = DP4A((int) (v & 0x03030303u), x0.x, P);
                    P = DP4A((int) ((v >> 2) & 0x03030303u), x0.y, P);
                    P = DP4A((int) ((v >> 4) & 0x03030303u), x0.z, P);
                    P = DP4A((int) ((v >> 6) & 0x03030303u), x0.w, P);
                }
                acc[b] += sg * (xdd[b * NB + g] * (float) P - 1.5f * xs[b * NB + g]);
            }
        }
    }

    const int row = tile * 32 + lane;
    for (int b = 0; b < batch_n; ++b) {
        red[warp * 32 + lane] = acc[b];
        __syncthreads();
        if (warp == 0) {
            float v = red[lane] + red[32 + lane] + red[64 + lane] + red[96 + lane];
            if (row >= n_rows) v = __int_as_float(0xff800000);
            float m = v;
#pragma unroll
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            float e = v > __int_as_float(0xff800000) ? __expf(v - m) : 0.0f;
#pragma unroll
            for (int o = 16; o; o >>= 1) e += __shfl_xor_sync(0xffffffffu, e, o);
            float2* cand = scratch_f2 + (size_t) b * slot_stride_f2;
            float2* part = cand + (size_t) n_tiles * px::kPer;
            if (lane == 0) part[tile] = make_float2(m, e);
            for (int k = 0; k < px::kPer; ++k) {
                float bv = v;
                int bi = lane;
#pragma unroll
                for (int o = 16; o; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) cand[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
                if (lane == bi) v = __int_as_float(0xff800000);
            }
        }
        if (b + 1 < batch_n) __syncthreads();
    }
}

// ---- one row by one warp, in native_mmvq's order
//
// native_mmvq's one-column Q8_0 kernel for rows of 32 blocks or more runs a row on four warps: thread t takes blocks
// t / 4 + 32 p (p = 0, 1, ...) at words 2 (t % 4), +1, summing in p order; warp 0 adds the other warps' sums in warp
// order before the xor tree.  Lane L stands for its threads L + 32 v (v = 0..3).
template <int NB>
struct Q80Row {
    static constexpr int NP = (NB + 31) / 32;
    int v0[4][NP], v1[4][NP];
    float d[4][NP];
};

template <int NB>
__device__ __forceinline__ void q80_row_load(const Q80B* __restrict__ w, int lane, Q80Row<NB>& r) {
    const int kqs = 2 * (lane % 4);
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int p = 0; p < Q80Row<NB>::NP; ++p) {
            const int kbx = 8 * v + lane / 4 + 32 * p;
            if (kbx < NB) {
                r.v0[v][p] = q80_word(w[kbx].qs, kqs);
                r.v1[v][p] = q80_word(w[kbx].qs, kqs + 1);
                r.d[v][p] = __half2float(w[kbx].d);
            }
        }
}

// xe: per q8_1 block b and word pair p (0..3), {q[2p], q[2p + 1], the block's scale as float}
template <int NB>
__device__ __forceinline__ float q80_row_dot(const Q80Row<NB>& r, const int4* __restrict__ xe, int lane) {
    float s[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        s[v] = 0.0f;
#pragma unroll
        for (int p = 0; p < Q80Row<NB>::NP; ++p) {
            const int kbx = 8 * v + lane / 4 + 32 * p;
            if (kbx < NB) {
                const int4 e = xe[kbx * 4 + lane % 4];
                int sumi = 0;
                sumi = DP4A(r.v0[v][p], e.x, sumi);
                sumi = DP4A(r.v1[v][p], e.y, sumi);
                s[v] += r.d[v][p] * __int_as_float(e.z) * float(sumi);
            }
        }
    }
    float t = s[0];
#pragma unroll
    for (int v = 1; v < 4; ++v) t += s[v];
    return warp_sum(t);
}

// One block: the rows near the best approximate score are scored exactly (a warp per row, two rows in flight), the
// exact best is the pick.
template <int N_IN>
__global__ void __launch_bounds__(512) q80_screen_final_kernel(const Q80B* __restrict__ head,
                                                               const Q81B* __restrict__ x, int n_tiles,
                                                               const float2* __restrict__ cand,
                                                               const float2* __restrict__ part,
                                                               int32_t* __restrict__ out_id,
                                                               float* __restrict__ out_logit,
                                                               float* __restrict__ out_prob) {
    constexpr int NB = N_IN / 32;
    static_assert(NB >= 32, "the one-column layout of rows of 32 blocks or more");
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    const int n = px::collect<false, false>(f, n_tiles, nullptr, cand, out_id, nullptr);
    if (n == 0) {
        if (tid == 0) {
            if (out_logit) *out_logit = __int_as_float(0xff800000);
            if (out_prob) *out_prob = 1.0f;
        }
        return;
    }
    Q80Row<NB> cur, nxt;
    if (warp < n) q80_row_load<NB>(head + (size_t) f.list[warp] * NB, lane, cur);
    for (int c = warp; c < n; c += 16) {
        if (c + 16 < n) q80_row_load<NB>(head + (size_t) f.list[c + 16] * NB, lane, nxt);
        const float y = q80_row_dot<NB>(cur, xe, lane);
        if (lane == 0) f.ex[c] = y;
        cur = nxt;
    }
    __syncthreads();
    if (out_prob != nullptr) {
        px::pick_block<false>(f, n, n_tiles, nullptr, part, out_id, out_prob);
        if (out_logit && tid == 0) {
            float best = __int_as_float(0xff800000);
            const int32_t picked = *out_id;
            for (int c = 0; c < n; ++c)
                if (f.list[c] == picked) { best = f.ex[c]; break; }
            *out_logit = best;
        }
        return;
    }
    if (warp != 0) return;
    px::pick<false, false>(f, n, n_tiles, nullptr, nullptr, out_id, nullptr);
    if (out_logit && lane == 0) {
        float best = __int_as_float(0xff800000);
        const int32_t picked = *out_id;
        for (int c = 0; c < n; ++c)
            if (f.list[c] == picked) { best = f.ex[c]; break; }
        *out_logit = best;
    }
}

template <int N_IN>
__global__ void __launch_bounds__(512) q80_screen_final_batch_kernel(const Q80B* __restrict__ head,
                                                                     const Q81B* __restrict__ x_batch, int n_tiles,
                                                                     size_t slot_stride_f2,
                                                                     const float2* __restrict__ scratch_f2,
                                                                     int32_t* __restrict__ out_ids,
                                                                     float* __restrict__ out_logits,
                                                                     float* __restrict__ out_probs) {
    constexpr int NB = N_IN / 32;
    const int b = (int) blockIdx.x;
    const Q81B* x = x_batch + (size_t) b * NB;
    const float2* cand = scratch_f2 + (size_t) b * slot_stride_f2;
    const float2* part = cand + (size_t) n_tiles * px::kPer;
    int32_t* out_id = out_ids + b;
    float* out_logit = out_logits ? (out_logits + b) : nullptr;
    float* out_prob = out_probs ? (out_probs + b) : nullptr;

    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ px::Final f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    const int n = px::collect<false, false>(f, n_tiles, nullptr, cand, out_id, nullptr);
    if (n == 0) {
        if (tid == 0) {
            if (out_logit) *out_logit = __int_as_float(0xff800000);
            if (out_prob) *out_prob = 1.0f;
        }
        return;
    }
    Q80Row<NB> cur, nxt;
    if (warp < n) q80_row_load<NB>(head + (size_t) f.list[warp] * NB, lane, cur);
    for (int c = warp; c < n; c += 16) {
        if (c + 16 < n) q80_row_load<NB>(head + (size_t) f.list[c + 16] * NB, lane, nxt);
        const float y = q80_row_dot<NB>(cur, xe, lane);
        if (lane == 0) f.ex[c] = y;
        cur = nxt;
    }
    __syncthreads();
    if (out_prob != nullptr) {
        px::pick_block<false>(f, n, n_tiles, nullptr, part, out_id, out_prob);
        if (out_logit && tid == 0) {
            float best = __int_as_float(0xff800000);
            const int32_t picked = *out_id;
            for (int c = 0; c < n; ++c)
                if (f.list[c] == picked) { best = f.ex[c]; break; }
            *out_logit = best;
        }
        return;
    }
    if (warp != 0) return;
    px::pick<false, false>(f, n, n_tiles, nullptr, nullptr, out_id, nullptr);
    if (out_logit && lane == 0) {
        float best = __int_as_float(0xff800000);
        const int32_t picked = *out_id;
        for (int c = 0; c < n; ++c)
            if (f.list[c] == picked) { best = f.ex[c]; break; }
        *out_logit = best;
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check_width(int n_in, const char* what) {
    if (!q80_screen_supported(n_in)) {
        basalt::log::error("basalt", "%s: no screen for rows of %d values", what, n_in);
        std::exit(1);
    }
}

}  // namespace

bool q80_screen_supported(int n_in) noexcept { return n_in == 3072; }

size_t q80_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t q80_screen_scratch_bytes(int64_t n_rows) { return px::scratch_bytes(n_rows); }

void q80_screen_pack(const void* head_q8_0, int n_in, int64_t n_rows, void* screen, void* stream) {
    check_width(n_in, "q80_screen_pack");
    const cudaStream_t s = (cudaStream_t) stream;
    cudaMemsetAsync(screen, 0, px::bytes(n_rows, n_in), s);   // the last tile's rows past n_rows score as zeros
    const int64_t total = n_rows * (n_in / 32);
    q80_screen_pack_kernel<3072><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
        (const Q80B*) head_q8_0, n_rows, (uint4*) screen, px::scales(screen, n_rows, n_in));
    check("q80_screen_pack");
}

void q80_screen_top1(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                     void* scratch, int32_t* out_id, void* stream, float* out_logit, float* out_prob) {
    check_width(n_in, "q80_screen_top1");
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(n_rows);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * px::kPer;
    launch_pdl(q80_screen_score_kernel<3072>, dim3((unsigned) tiles), dim3(128), 0, s, (const uint4*) screen,
               (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in), (const px::X81*) x_q8_1,
               (int) n_rows, cand, part);
    launch_pdl(q80_screen_final_kernel<3072>, dim3(1), dim3(512), 0, s, (const Q80B*) head_q8_0, (const Q81B*) x_q8_1,
               tiles, (const float2*) cand, (const float2*) part, out_id, out_logit, out_prob);
    check("q80_screen_top1");
}

void q80_screen_top1_batch(const void* screen, const void* head_q8_0, const void* x_q8_1_batch, int n_in,
                           int64_t n_rows, int batch_n, void* scratch, int32_t* out_ids, void* stream,
                           float* out_logits, float* out_probs) {
    if (batch_n <= 0) return;
    if (batch_n == 1) {
        q80_screen_top1(screen, head_q8_0, x_q8_1_batch, n_in, n_rows, scratch, out_ids, stream, out_logits, out_probs);
        return;
    }
    check_width(n_in, "q80_screen_top1_batch");
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(n_rows);
    const size_t slot_stride_f2 = px::scratch_bytes(n_rows) / sizeof(float2);
    float2* scratch_f2 = (float2*) scratch;
    const uint4* wq = (const uint4*) screen;
    const uint32_t* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in);
    const px::X81* xb = (const px::X81*) x_q8_1_batch;

    if (batch_n == 2) {
        launch_pdl(q80_screen_score_batch_kernel<3072, 2>, dim3((unsigned) tiles), dim3(128), 0, s,
                   wq, sc, xb, (int) n_rows, tiles, slot_stride_f2, scratch_f2);
    } else if (batch_n == 3) {
        launch_pdl(q80_screen_score_batch_kernel<3072, 3>, dim3((unsigned) tiles), dim3(128), 0, s,
                   wq, sc, xb, (int) n_rows, tiles, slot_stride_f2, scratch_f2);
    } else if (batch_n == 4) {
        launch_pdl(q80_screen_score_batch_kernel<3072, 4>, dim3((unsigned) tiles), dim3(128), 0, s,
                   wq, sc, xb, (int) n_rows, tiles, slot_stride_f2, scratch_f2);
    } else if (batch_n == 5) {
        launch_pdl(q80_screen_score_batch_kernel<3072, 5>, dim3((unsigned) tiles), dim3(128), 0, s,
                   wq, sc, xb, (int) n_rows, tiles, slot_stride_f2, scratch_f2);
    } else if (batch_n == 6) {
        launch_pdl(q80_screen_score_batch_kernel<3072, 6>, dim3((unsigned) tiles), dim3(128), 0, s,
                   wq, sc, xb, (int) n_rows, tiles, slot_stride_f2, scratch_f2);
    } else if (batch_n == 7) {
        launch_pdl(q80_screen_score_batch_kernel<3072, 7>, dim3((unsigned) tiles), dim3(128), 0, s,
                   wq, sc, xb, (int) n_rows, tiles, slot_stride_f2, scratch_f2);
    } else if (batch_n == 8) {
        launch_pdl(q80_screen_score_batch_kernel<3072, 8>, dim3((unsigned) tiles), dim3(128), 0, s,
                   wq, sc, xb, (int) n_rows, tiles, slot_stride_f2, scratch_f2);
    } else if (batch_n <= 16) {
        const size_t smem_b = (size_t) batch_n * ((size_t) (3072 / 4) * sizeof(int) + 2u * (3072 / 32) * sizeof(float)) +
                              128u * sizeof(float);
        static bool dyn_attr_set = false;
        if (!dyn_attr_set) {
            constexpr size_t kMaxSmem = 16u * ((3072u / 4u) * sizeof(int) + 2u * (3072u / 32u) * sizeof(float)) +
                                        128u * sizeof(float);
            cudaFuncSetAttribute(q80_screen_score_batch_dyn_kernel<3072, 16>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kMaxSmem);
            dyn_attr_set = true;
        }
        launch_pdl(q80_screen_score_batch_dyn_kernel<3072, 16>, dim3((unsigned) tiles), dim3(128), smem_b, s,
                   wq, sc, xb, (int) n_rows, tiles, batch_n, slot_stride_f2, scratch_f2);
    } else {
        const size_t row_bytes = (size_t) (n_in / 32) * sizeof(Q81B);
        for (int i = 0; i < batch_n; ++i) {
            q80_screen_top1(screen, head_q8_0, (const uint8_t*) x_q8_1_batch + (size_t) i * row_bytes, n_in, n_rows,
                            scratch, out_ids + i, stream, out_logits ? (out_logits + i) : nullptr,
                            out_probs ? (out_probs + i) : nullptr);
        }
        return;
    }
    launch_pdl(q80_screen_final_batch_kernel<3072>, dim3((unsigned) batch_n), dim3(512), 0, s,
               (const Q80B*) head_q8_0, (const Q81B*) x_q8_1_batch, tiles, slot_stride_f2,
               (const float2*) scratch_f2, out_ids, out_logits, out_probs);
    check("q80_screen_top1_batch");
}

}  // namespace basalt::kernels
