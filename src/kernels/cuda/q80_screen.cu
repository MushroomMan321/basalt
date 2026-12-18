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

#include <algorithm>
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

template <int N_IN, bool CACHE_L2>
__global__ void __launch_bounds__(128) q80_screen_score_kernel(const uint4* __restrict__ wq,
                                                               const uint32_t* __restrict__ sc,
                                                               const px::X81* __restrict__ x, int n_rows,
                                                               float2* __restrict__ cand, float2* __restrict__ part) {
    __shared__ px::ScoreShared<N_IN> sh;
    px::score_tile<N_IN, false, CACHE_L2, false>(sh, (int) blockIdx.x, wq, sc, x, n_rows, nullptr, cand, part);
}

// Batched 2-bit screen scoring for small batches (B <= 8): 256 threads = 8 warps with 2-batch interleaved DP4A ILP,
// pre-scaled xs, single-step weight prefetch, and 8-warp parallel reduction (all B <= 8 reduced in one pass).
template <int N_IN, int B_MAX, bool CACHE_L2>
__device__ __forceinline__ void q80_screen_score_batch_stage(int tile, const uint4* __restrict__ wq,
                                                             const uint32_t* __restrict__ sc,
                                                             const px::X81* __restrict__ x, int B, int n_rows,
                                                             int n_tiles, float2* __restrict__ cand) {
    constexpr int kNw4 = px::nw4(N_IN), kNW = kNw4 / 8, kNB = N_IN / 32;
    extern __shared__ __align__(16) uint8_t sm_raw[];
    int* xi = reinterpret_cast<int*>(sm_raw);                         // [B][N_IN / 4]
    float* xs = reinterpret_cast<float*>(xi + B * (N_IN / 4));        // [B][kNB]
    float* xdd = xs + B * kNB;                                        // [B][kNB]

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t) tile * kNw4 + warp * kNW) * 32 + lane;
    uint4 w_cur = CACHE_L2 ? __ldg(wq + base) : __ldcs(wq + base);
    uint32_t s_cur = CACHE_L2 ? __ldg(sc + base) : __ldcs(sc + base);

    pdl_wait();
    const int total_xi = B * (N_IN / 4);
    for (int i = tid; i < total_xi; i += 256) {
        const int b = i / (N_IN / 4);
        const int loc = i - b * (N_IN / 4);
        xi[i] = reinterpret_cast<const int*>(x[b * kNB + (loc >> 3)].qs)[loc & 7];
    }
    const int total_nb = B * kNB;
    for (int i = tid; i < total_nb; i += 256) {
        const int b = i / kNB;
        const int g = i - b * kNB;
        const int* q = reinterpret_cast<const int*>(x[b * kNB + g].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[b * kNB + g].ds);
        xdd[i] = d8;
        xs[i] = -1.5f * d8 * (float) sum;
    }
    __syncthreads();

    float acc[B_MAX];
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

#pragma unroll 1
    for (int j = 0; j < kNW; ++j) {
        uint4 w_nxt;
        uint32_t s_nxt;
        if (j + 1 < kNW) {
            w_nxt = CACHE_L2 ? __ldg(wq + base + (size_t) (j + 1) * 32) : __ldcs(wq + base + (size_t) (j + 1) * 32);
            s_nxt = CACHE_L2 ? __ldg(sc + base + (size_t) (j + 1) * 32) : __ldcs(sc + base + (size_t) (j + 1) * 32);
        }
        const int w4 = warp * kNW + j;
        const uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
        const float2 sg2 = __half22float2(*reinterpret_cast<const __half2*>(&s_cur));
        const float sg_arr[2] = {sg2.x, sg2.y};

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            const uint32_t va = ww[2 * h];
            const uint32_t vb = ww[2 * h + 1];
            const int m0 = (int) (va & 0x03030303u);
            const int m1 = (int) ((va >> 2) & 0x03030303u);
            const int m2 = (int) ((va >> 4) & 0x03030303u);
            const int m3 = (int) ((va >> 6) & 0x03030303u);
            const int n0 = (int) (vb & 0x03030303u);
            const int n1 = (int) ((vb >> 2) & 0x03030303u);
            const int n2 = (int) ((vb >> 4) & 0x03030303u);
            const int n3 = (int) ((vb >> 6) & 0x03030303u);
            const float sg = sg_arr[h];

#pragma unroll
            for (int b = 0; b < B_MAX; b += 2) {
                if (b + 1 < B) {
                    const int xo0 = b * (N_IN / 4) + (g << 3);
                    const int xo1 = (b + 1) * (N_IN / 4) + (g << 3);
                    const int4 xa0 = *reinterpret_cast<const int4*>(&xi[xo0]);
                    const int4 xb0 = *reinterpret_cast<const int4*>(&xi[xo0 + 4]);
                    const int4 xa1 = *reinterpret_cast<const int4*>(&xi[xo1]);
                    const int4 xb1 = *reinterpret_cast<const int4*>(&xi[xo1 + 4]);
                    int P0 = 0, P1 = 0;
                    P0 = DP4A(m0, xa0.x, P0); P1 = DP4A(m0, xa1.x, P1);
                    P0 = DP4A(m1, xa0.y, P0); P1 = DP4A(m1, xa1.y, P1);
                    P0 = DP4A(m2, xa0.z, P0); P1 = DP4A(m2, xa1.z, P1);
                    P0 = DP4A(m3, xa0.w, P0); P1 = DP4A(m3, xa1.w, P1);
                    P0 = DP4A(n0, xb0.x, P0); P1 = DP4A(n0, xb1.x, P1);
                    P0 = DP4A(n1, xb0.y, P0); P1 = DP4A(n1, xb1.y, P1);
                    P0 = DP4A(n2, xb0.z, P0); P1 = DP4A(n2, xb1.z, P1);
                    P0 = DP4A(n3, xb0.w, P0); P1 = DP4A(n3, xb1.w, P1);
                    const int bg0 = b * kNB + g, bg1 = (b + 1) * kNB + g;
                    acc[b]     = fmaf(sg, fmaf(xdd[bg0], (float) P0, xs[bg0]), acc[b]);
                    acc[b + 1] = fmaf(sg, fmaf(xdd[bg1], (float) P1, xs[bg1]), acc[b + 1]);
                } else if (b < B) {
                    const int xo0 = b * (N_IN / 4) + (g << 3);
                    const int4 xa0 = *reinterpret_cast<const int4*>(&xi[xo0]);
                    const int4 xb0 = *reinterpret_cast<const int4*>(&xi[xo0 + 4]);
                    int P0 = 0;
                    P0 = DP4A(m0, xa0.x, P0); P0 = DP4A(m1, xa0.y, P0);
                    P0 = DP4A(m2, xa0.z, P0); P0 = DP4A(m3, xa0.w, P0);
                    P0 = DP4A(n0, xb0.x, P0); P0 = DP4A(n1, xb0.y, P0);
                    P0 = DP4A(n2, xb0.z, P0); P0 = DP4A(n3, xb0.w, P0);
                    const int bg0 = b * kNB + g;
                    acc[b] = fmaf(sg, fmaf(xdd[bg0], (float) P0, xs[bg0]), acc[b]);
                }
            }
        }
        w_cur = w_nxt;
        s_cur = s_nxt;
    }

    __syncthreads();
    float* red = reinterpret_cast<float*>(sm_raw);  // [B][8][32], reuses xi storage
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b >= B) break;
        red[(b << 8) + (warp << 5) + lane] = acc[b];
    }
    __syncthreads();

    const int row = tile * 32 + lane;
    if (warp < B) {
        const float* rb = red + (warp << 8);
        float v = (row < n_rows)
            ? (((rb[lane] + rb[32 + lane]) + (rb[64 + lane] + rb[96 + lane])) +
               ((rb[128 + lane] + rb[160 + lane]) + (rb[192 + lane] + rb[224 + lane])))
            : __int_as_float(0xff800000);
        float2* dst = cand + ((size_t) warp * (size_t) n_tiles + (size_t) tile) * px::kPer;
#pragma unroll
        for (int k = 0; k < px::kPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) dst[k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = __int_as_float(0xff800000);
        }
    }
}

template <int N_IN, int B_MAX, bool CACHE_L2>
__global__ void __launch_bounds__(256) q80_screen_score_batch_kernel(const uint4* __restrict__ wq,
                                                                     const uint32_t* __restrict__ sc,
                                                                     const px::X81* __restrict__ x, int B, int n_rows,
                                                                     int n_tiles, float2* __restrict__ cand) {
    q80_screen_score_batch_stage<N_IN, B_MAX, CACHE_L2>((int) blockIdx.x, wq, sc, x, B, n_rows, n_tiles, cand);
}

// Batched 2-bit screen scoring using INT8 Tensor Core mma.m16n8k32 (one warp = one 32-row tile, chunked K in SMEM).
// Zero inter-warp reduction, 4x fewer activation loads across 4 tiles/CTA, bit-identical integer dot products to DP4A.
__device__ __forceinline__ void q80_screen_mma_s8_m16n8k32(int d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                           uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#else
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
    d[0] = d[1] = d[2] = d[3] = 0;
#endif
}

template <int N_IN, int NT, int NW_CTA, int K_CHUNK, bool CACHE_L2>
__device__ __forceinline__ void q80_screen_score_batch_mma_stage(int cta_idx, const uint4* __restrict__ wq,
                                                                 const uint32_t* __restrict__ sc,
                                                                 const px::X81* __restrict__ x, int B, int n_rows,
                                                                 int n_tiles, float2* __restrict__ cand) {
    constexpr int kNw4 = px::nw4(N_IN), kNB = N_IN / 32;
    constexpr int B_PAD = NT * 8;
    constexpr int kChunks = kNB / K_CHUNK;
    constexpr int kW4PerChunk = K_CHUNK / 2;
    constexpr int kThreads = NW_CTA * 32;

    union Smem {
        struct {
            uint2 xq[K_CHUNK][NT][32];
            float xdd[K_CHUNK][B_PAD];
            float xs[K_CHUNK][B_PAD];
        } comp;
        float out[NW_CTA][32];
    };
    __shared__ Smem sm;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g_m = lane >> 2, t_m = lane & 3;
    const int tile = cta_idx * NW_CTA + warp;
    const bool valid_tile = (tile < n_tiles);

    float acc0[NT][4], acc1[NT][4];
#pragma unroll
    for (int ct = 0; ct < NT; ++ct) {
        acc0[ct][0] = acc0[ct][1] = acc0[ct][2] = acc0[ct][3] = 0.0f;
        acc1[ct][0] = acc1[ct][1] = acc1[ct][2] = acc1[ct][3] = 0.0f;
    }

    const int sh = 2 * t_m;
    const size_t tile_base = (size_t) (valid_tile ? tile : 0) * kNw4 * 32 + lane;

    for (int ch = 0; ch < kChunks; ++ch) {
        const int g0 = ch * K_CHUNK;
        const int w4_0 = ch * kW4PerChunk;
        uint4 w_cur = CACHE_L2 ? __ldg(wq + tile_base + (size_t) w4_0 * 32) : __ldcs(wq + tile_base + (size_t) w4_0 * 32);
        uint32_t s_cur = CACHE_L2 ? __ldg(sc + tile_base + (size_t) w4_0 * 32) : __ldcs(sc + tile_base + (size_t) w4_0 * 32);

        if (ch == 0) pdl_wait();
        else __syncthreads();

        constexpr int kXTotal = K_CHUNK * NT * 32;
        for (int idx = tid; idx < kXTotal; idx += kThreads) {
            const int ilane = idx & 31, grp_ct = idx >> 5, ct = grp_ct % NT, lgrp = grp_ct / NT;
            const int ig = ilane >> 2, it = ilane & 3, col = ct * 8 + ig;
            if (col < B) {
                const uint32_t* q = reinterpret_cast<const uint32_t*>(x[(size_t) col * kNB + (g0 + lgrp)].qs);
                sm.comp.xq[lgrp][ct][ilane] = make_uint2(q[it], q[4 + it]);
            } else {
                sm.comp.xq[lgrp][ct][ilane] = make_uint2(0u, 0u);
            }
        }
        constexpr int kSTotal = K_CHUNK * B_PAD;
        for (int idx = tid; idx < kSTotal; idx += kThreads) {
            const int col = idx & (B_PAD - 1), lgrp = idx / B_PAD;
            if (col < B) {
                const px::X81& xb = x[(size_t) col * kNB + (g0 + lgrp)];
                const int* q = reinterpret_cast<const int*>(xb.qs);
                int sum = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) sum = DP4A(0x01010101, q[k], sum);
                const float d8 = __low2float(xb.ds);
                sm.comp.xdd[lgrp][col] = d8;
                sm.comp.xs[lgrp][col] = -1.5f * d8 * (float) sum;
            } else {
                sm.comp.xdd[lgrp][col] = 0.0f;
                sm.comp.xs[lgrp][col] = 0.0f;
            }
        }
        __syncthreads();

        if (valid_tile) {
#pragma unroll 1
            for (int j = 0; j < kW4PerChunk; ++j) {
                uint4 w_nxt;
                uint32_t s_nxt;
                if (j + 1 < kW4PerChunk) {
                    const size_t off = tile_base + (size_t) (w4_0 + j + 1) * 32;
                    w_nxt = CACHE_L2 ? __ldg(wq + off) : __ldcs(wq + off);
                    s_nxt = CACHE_L2 ? __ldg(sc + off) : __ldcs(sc + off);
                }
                const uint32_t ww[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                const float2 sg2 = __half22float2(*reinterpret_cast<const __half2*>(&s_cur));
                const float sg_arr[2] = {sg2.x, sg2.y};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lgrp = 2 * j + h;
                    const uint32_t va = ww[2 * h], vb = ww[2 * h + 1];
                    const float sg = sg_arr[h];
                    const uint32_t a0_lo = (__shfl_sync(0xffffffffu, va, g_m)      >> sh) & 0x03030303u;
                    const uint32_t a1_lo = (__shfl_sync(0xffffffffu, va, g_m + 8)  >> sh) & 0x03030303u;
                    const uint32_t a2_lo = (__shfl_sync(0xffffffffu, vb, g_m)      >> sh) & 0x03030303u;
                    const uint32_t a3_lo = (__shfl_sync(0xffffffffu, vb, g_m + 8)  >> sh) & 0x03030303u;
                    const float sg_0 = __shfl_sync(0xffffffffu, sg, g_m);
                    const float sg_8 = __shfl_sync(0xffffffffu, sg, g_m + 8);
                    const uint32_t a0_hi = (__shfl_sync(0xffffffffu, va, g_m + 16) >> sh) & 0x03030303u;
                    const uint32_t a1_hi = (__shfl_sync(0xffffffffu, va, g_m + 24) >> sh) & 0x03030303u;
                    const uint32_t a2_hi = (__shfl_sync(0xffffffffu, vb, g_m + 16) >> sh) & 0x03030303u;
                    const uint32_t a3_hi = (__shfl_sync(0xffffffffu, vb, g_m + 24) >> sh) & 0x03030303u;
                    const float sg_16 = __shfl_sync(0xffffffffu, sg, g_m + 16);
                    const float sg_24 = __shfl_sync(0xffffffffu, sg, g_m + 24);
#pragma unroll
                    for (int ct = 0; ct < NT; ++ct) {
                        const uint2 bq = sm.comp.xq[lgrp][ct][lane];
                        int d0[4], d1[4];
                        q80_screen_mma_s8_m16n8k32(d0, a0_lo, a1_lo, a2_lo, a3_lo, bq.x, bq.y);
                        q80_screen_mma_s8_m16n8k32(d1, a0_hi, a1_hi, a2_hi, a3_hi, bq.x, bq.y);
                        const int c0 = ct * 8 + 2 * t_m;
                        const float xd0 = sm.comp.xdd[lgrp][c0], xd1 = sm.comp.xdd[lgrp][c0 + 1];
                        const float xs0 = sm.comp.xs[lgrp][c0],  xs1 = sm.comp.xs[lgrp][c0 + 1];
                        acc0[ct][0] = fmaf(sg_0,  fmaf(xd0, (float) d0[0], xs0), acc0[ct][0]);
                        acc0[ct][1] = fmaf(sg_0,  fmaf(xd1, (float) d0[1], xs1), acc0[ct][1]);
                        acc0[ct][2] = fmaf(sg_8,  fmaf(xd0, (float) d0[2], xs0), acc0[ct][2]);
                        acc0[ct][3] = fmaf(sg_8,  fmaf(xd1, (float) d0[3], xs1), acc0[ct][3]);
                        acc1[ct][0] = fmaf(sg_16, fmaf(xd0, (float) d1[0], xs0), acc1[ct][0]);
                        acc1[ct][1] = fmaf(sg_16, fmaf(xd1, (float) d1[1], xs1), acc1[ct][1]);
                        acc1[ct][2] = fmaf(sg_24, fmaf(xd0, (float) d1[2], xs0), acc1[ct][2]);
                        acc1[ct][3] = fmaf(sg_24, fmaf(xd1, (float) d1[3], xs1), acc1[ct][3]);
                    }
                }
                w_cur = w_nxt;
                s_cur = s_nxt;
            }
        }
    }

    __syncthreads();
    if (!valid_tile) return;

    const int row = tile * 32 + lane;
#pragma unroll
    for (int ct = 0; ct < NT; ++ct) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int col_a = ct * 8 + 2 * p;
            if (col_a < B) {
                if (t_m == p) {
                    sm.out[warp][g_m]      = acc0[ct][0];
                    sm.out[warp][g_m + 8]  = acc0[ct][2];
                    sm.out[warp][g_m + 16] = acc1[ct][0];
                    sm.out[warp][g_m + 24] = acc1[ct][2];
                }
                __syncwarp();
                float v = (row < n_rows) ? sm.out[warp][lane] : __int_as_float(0xff800000);
                float2* dst = cand + ((size_t) col_a * (size_t) n_tiles + (size_t) tile) * px::kPer;
#pragma unroll
                for (int k = 0; k < px::kPer; ++k) {
                    float bv = v;
                    int bi = lane;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) dst[k] = make_float2(bv, __int_as_float(tile * 32 + bi));
                    if (lane == bi) v = __int_as_float(0xff800000);
                }
                __syncwarp();
            }
            const int col_b = col_a + 1;
            if (col_b < B) {
                if (t_m == p) {
                    sm.out[warp][g_m]      = acc0[ct][1];
                    sm.out[warp][g_m + 8]  = acc0[ct][3];
                    sm.out[warp][g_m + 16] = acc1[ct][1];
                    sm.out[warp][g_m + 24] = acc1[ct][3];
                }
                __syncwarp();
                float v = (row < n_rows) ? sm.out[warp][lane] : __int_as_float(0xff800000);
                float2* dst = cand + ((size_t) col_b * (size_t) n_tiles + (size_t) tile) * px::kPer;
#pragma unroll
                for (int k = 0; k < px::kPer; ++k) {
                    float bv = v;
                    int bi = lane;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                    }
                    if (lane == 0) dst[k] = make_float2(bv, __int_as_float(tile * 32 + bi));
                    if (lane == bi) v = __int_as_float(0xff800000);
                }
                __syncwarp();
            }
        }
    }
}

template <int N_IN, int NT, int NW_CTA, int K_CHUNK, bool CACHE_L2>
__global__ void __launch_bounds__(NW_CTA * 32, 2)
q80_screen_score_batch_mma_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                  const px::X81* __restrict__ x, int B, int n_rows, int n_tiles,
                                  float2* __restrict__ cand) {
    q80_screen_score_batch_mma_stage<N_IN, NT, NW_CTA, K_CHUNK, CACHE_L2>(
        (int) blockIdx.x, wq, sc, x, B, n_rows, n_tiles, cand);
}

// Batched 2-bit screen scoring for larger batches (B > 16): stages one 32-row weight tile once into SMEM before
// pdl_wait and scores pairs of activation rows so the 2-bit weights are read from global memory only once for all B.
template <int N_IN, bool CACHE_L2>
__device__ void q80_screen_score_batch_smem_stage(int tile, const uint4* __restrict__ wq,
                                                  const uint32_t* __restrict__ sc,
                                                  const px::X81* __restrict__ x, int batch, int n_rows,
                                                  int n_tiles, float2* __restrict__ cand) {
    constexpr int kNw4 = px::nw4(N_IN), NW = kNw4 / 4, NB = N_IN / 32;
    __shared__ uint4 w_sh[4][NW][32];
    __shared__ uint32_t s_sh[4][NW][32];
    __shared__ px::ScoreShared<N_IN> sh[2];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const size_t base = ((size_t) tile * kNw4 + warp * NW) * 32 + lane;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        if constexpr (CACHE_L2) {
            w_sh[warp][j][lane] = __ldg(wq + base + (size_t) j * 32);
            s_sh[warp][j][lane] = __ldg(sc + base + (size_t) j * 32);
        } else {
            w_sh[warp][j][lane] = __ldcs(wq + base + (size_t) j * 32);
            s_sh[warp][j][lane] = __ldcs(sc + base + (size_t) j * 32);
        }
    }
    const int row = tile * 32 + lane;
    pdl_wait();

    auto load_act = [&](int s_idx, int b_idx) {
        const px::X81* xb = x + (size_t) b_idx * NB;
        for (int i = tid; i < N_IN / 4; i += 128)
            sh[s_idx].xi[i] = reinterpret_cast<const int*>(xb[i / 8].qs)[i % 8];
        if (tid < NB) {
            const int* q = reinterpret_cast<const int*>(xb[tid].qs);
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) sum = DP4A(0x01010101, q[i], sum);
            const float d8 = __low2float(xb[tid].ds);
            sh[s_idx].xdd[tid] = d8;
            sh[s_idx].xs[tid] = d8 * (float) sum;
        }
    };
    auto emit_top = [&](int s_idx, int b_idx) {
        float v = sh[s_idx].red[0][lane] + sh[s_idx].red[1][lane] + sh[s_idx].red[2][lane] + sh[s_idx].red[3][lane];
        if (row >= n_rows) v = __int_as_float(0xff800000);
        float2* out_c = cand + (size_t) b_idx * (size_t) n_tiles * px::kPer;
        for (int k = 0; k < px::kPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) out_c[tile * px::kPer + k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = __int_as_float(0xff800000);
        }
    };

    int b0 = 0;
    for (; b0 + 1 < batch; b0 += 2) {
        load_act(0, b0);
        load_act(1, b0 + 1);
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
        for (int j = 0; j < NW; ++j) {
            const uint4 wj = w_sh[warp][j][lane];
            const uint32_t sj = s_sh[warp][j][lane];
            const int w4 = warp * NW + j;
            const uint32_t ww[4] = {wj.x, wj.y, wj.z, wj.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (sj >> 16) : (sj & 0xffff))));
                int P0 = 0, P1 = 0;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint32_t v = ww[2 * h + c];
                    const int q0 = (int) (v & 0x03030303u);
                    const int q1 = (int) ((v >> 2) & 0x03030303u);
                    const int q2 = (int) ((v >> 4) & 0x03030303u);
                    const int q3 = (int) ((v >> 6) & 0x03030303u);
                    const int4 x0 = *reinterpret_cast<const int4*>(&sh[0].xi[g * 8 + c * 4]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&sh[1].xi[g * 8 + c * 4]);
                    P0 = DP4A(q0, x0.x, P0); P0 = DP4A(q1, x0.y, P0);
                    P0 = DP4A(q2, x0.z, P0); P0 = DP4A(q3, x0.w, P0);
                    P1 = DP4A(q0, x1.x, P1); P1 = DP4A(q1, x1.y, P1);
                    P1 = DP4A(q2, x1.z, P1); P1 = DP4A(q3, x1.w, P1);
                }
                acc0 += sg * (sh[0].xdd[g] * (float) P0 - 1.5f * sh[0].xs[g]);
                acc1 += sg * (sh[1].xdd[g] * (float) P1 - 1.5f * sh[1].xs[g]);
            }
        }
        sh[0].red[warp][lane] = acc0;
        sh[1].red[warp][lane] = acc1;
        __syncthreads();

        if (warp == 0) {
            emit_top(0, b0);
            emit_top(1, b0 + 1);
        }
        if (b0 + 2 < batch) __syncthreads();
    }
    if (b0 < batch) {
        load_act(0, b0);
        __syncthreads();
        float acc0 = 0.0f;
#pragma unroll 1
        for (int j = 0; j < NW; ++j) {
            const uint4 wj = w_sh[warp][j][lane];
            const uint32_t sj = s_sh[warp][j][lane];
            const int w4 = warp * NW + j;
            const uint32_t ww[4] = {wj.x, wj.y, wj.z, wj.w};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int g = 2 * w4 + h;
                const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (sj >> 16) : (sj & 0xffff))));
                int P0 = 0;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const uint32_t v = ww[2 * h + c];
                    const int4 x0 = *reinterpret_cast<const int4*>(&sh[0].xi[g * 8 + c * 4]);
                    P0 = DP4A((int) (v & 0x03030303u), x0.x, P0);
                    P0 = DP4A((int) ((v >> 2) & 0x03030303u), x0.y, P0);
                    P0 = DP4A((int) ((v >> 4) & 0x03030303u), x0.z, P0);
                    P0 = DP4A((int) ((v >> 6) & 0x03030303u), x0.w, P0);
                }
                acc0 += sg * (sh[0].xdd[g] * (float) P0 - 1.5f * sh[0].xs[g]);
            }
        }
        sh[0].red[warp][lane] = acc0;
        __syncthreads();
        if (warp == 0) emit_top(0, b0);
    }
}

template <int N_IN, bool CACHE_L2>
__global__ void __launch_bounds__(128, N_IN == 2048 ? 3 : 2)
q80_screen_score_batch_smem_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                   const px::X81* __restrict__ x, int batch, int n_rows, int n_tiles,
                                   float2* __restrict__ cand) {
    q80_screen_score_batch_smem_stage<N_IN, CACHE_L2>((int) blockIdx.x, wq, sc, x, batch, n_rows, n_tiles, cand);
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
                                                               int32_t* __restrict__ out_id, float* __restrict__ out_logit) {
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
        if (out_logit && tid == 0) *out_logit = __int_as_float(0xff800000);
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
                                                                     const float2* __restrict__ cand_batch,
                                                                     int32_t* __restrict__ out_ids,
                                                                     float* __restrict__ out_logits) {
    constexpr int NB = N_IN / 32;
    static_assert(NB >= 32, "the one-column layout of rows of 32 blocks or more");
    const int b = (int) blockIdx.x;
    const Q81B* x = x_batch + (size_t) b * NB;
    const float2* cand = cand_batch + (size_t) b * (size_t) n_tiles * px::kPer;
    int32_t* out_id = out_ids + b;
    float* out_logit = out_logits ? (out_logits + b) : nullptr;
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
        if (out_logit && tid == 0) *out_logit = __int_as_float(0xff800000);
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

size_t device_l2_bytes() {
    static size_t cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    if (cached[dev] == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0) {
            cached[dev] = (size_t) l2;
        } else {
            (void) cudaGetLastError();
        }
    }
    return cached[dev];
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

bool q80_screen_supported(int n_in) noexcept { return n_in == 2048 || n_in == 3072; }

size_t q80_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t q80_screen_scratch_bytes(int64_t n_rows) { return px::scratch_bytes(n_rows); }

size_t q80_screen_batch_scratch_bytes(int64_t n_rows, int batch) {
    const int b = batch > 1 ? batch : 1;
    const size_t cand_bytes = (size_t) b * (size_t) px::tiles(n_rows) * px::kPer * sizeof(float2);
    return std::max(cand_bytes, px::scratch_bytes(n_rows));
}

template <int N_IN>
static void screen_pack_impl(const void* head_q8_0, int64_t n_rows, void* screen, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    cudaMemsetAsync(screen, 0, px::bytes(n_rows, N_IN), s);   // the last tile's rows past n_rows score as zeros
    const int64_t total = n_rows * (N_IN / 32);
    q80_screen_pack_kernel<N_IN><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
        (const Q80B*) head_q8_0, n_rows, (uint4*) screen, px::scales(screen, n_rows, N_IN));
    check("q80_screen_pack");
}

void q80_screen_pack(const void* head_q8_0, int n_in, int64_t n_rows, void* screen, void* stream) {
    check_width(n_in, "q80_screen_pack");
    if (n_in == 2048) screen_pack_impl<2048>(head_q8_0, n_rows, screen, stream);
    else screen_pack_impl<3072>(head_q8_0, n_rows, screen, stream);
}

template <int N_IN>
static void screen_top1_impl(const void* screen, const void* head_q8_0, const void* x_q8_1, int64_t n_rows,
                     void* scratch, int32_t* out_id, void* stream, float* out_logit) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(n_rows);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * px::kPer;
    const bool cache_l2 = px::bytes(n_rows, N_IN) * 2 <= device_l2_bytes();
    if (cache_l2) {
        launch_pdl(q80_screen_score_kernel<N_IN, true>, dim3((unsigned) tiles), dim3(128), 0, s, (const uint4*) screen,
                   (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, N_IN), (const px::X81*) x_q8_1,
                   (int) n_rows, cand, part);
    } else {
        launch_pdl(q80_screen_score_kernel<N_IN, false>, dim3((unsigned) tiles), dim3(128), 0, s, (const uint4*) screen,
                   (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, N_IN), (const px::X81*) x_q8_1,
                   (int) n_rows, cand, part);
    }
    launch_pdl(q80_screen_final_kernel<N_IN>, dim3(1), dim3(512), 0, s, (const Q80B*) head_q8_0, (const Q81B*) x_q8_1,
               tiles, (const float2*) cand, out_id, out_logit);
    check("q80_screen_top1");
}

template <int N_IN, bool CACHE_L2>
static void launch_score_batch_impl(const uint4* wq, const uint32_t* sc, const px::X81* x, int batch, int n_rows,
                                    int tiles, float2* cand, cudaStream_t s) {
    constexpr int kNB = N_IN / 32;
    if (batch <= 4) {
        const size_t smem = (size_t) batch * ((size_t) (N_IN / 4) * sizeof(int) + 2 * (size_t) kNB * sizeof(float));
        launch_pdl(q80_screen_score_batch_kernel<N_IN, 4, CACHE_L2>, dim3((unsigned) tiles), dim3(256), smem, s,
                   wq, sc, x, batch, n_rows, tiles, cand);
    } else if (batch <= 8) {
        if constexpr (CACHE_L2 && (kNB % 16 == 0)) {
            launch_pdl(q80_screen_score_batch_mma_kernel<N_IN, 1, 4, 16, true>,
                       dim3((unsigned) ((tiles + 3) / 4)), dim3(128), 0, s,
                       wq, sc, x, batch, n_rows, tiles, cand);
        } else {
            const size_t smem = (size_t) batch * ((size_t) (N_IN / 4) * sizeof(int) + 2 * (size_t) kNB * sizeof(float));
            launch_pdl(q80_screen_score_batch_kernel<N_IN, 8, CACHE_L2>, dim3((unsigned) tiles), dim3(256), smem, s,
                       wq, sc, x, batch, n_rows, tiles, cand);
        }
    } else if (batch <= 16 && (kNB % 32 == 0)) {
        launch_pdl(q80_screen_score_batch_mma_kernel<N_IN, 2, 4, 32, CACHE_L2>,
                   dim3((unsigned) ((tiles + 3) / 4)), dim3(128), 0, s,
                   wq, sc, x, batch, n_rows, tiles, cand);
    } else {
        launch_pdl(q80_screen_score_batch_smem_kernel<N_IN, CACHE_L2>, dim3((unsigned) tiles), dim3(128), 0, s,
                   wq, sc, x, batch, n_rows, tiles, cand);
    }
}

template <int N_IN>
static void screen_top1_batch_impl(const void* screen, const void* head_q8_0, const void* x_q8_1, int64_t n_rows,
                                   int batch, void* scratch, int32_t* out_ids, void* stream, float* out_logits) {
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(n_rows);
    const auto* wq = (const uint4*) screen;
    const auto* sc = (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, N_IN);
    const auto* x = (const px::X81*) x_q8_1;
    auto* cand = (float2*) scratch;
    const bool cache_l2 = px::bytes(n_rows, N_IN) * 2 <= device_l2_bytes();
    if (cache_l2) {
        launch_score_batch_impl<N_IN, true>(wq, sc, x, batch, (int) n_rows, tiles, cand, s);
    } else {
        launch_score_batch_impl<N_IN, false>(wq, sc, x, batch, (int) n_rows, tiles, cand, s);
    }
    launch_pdl(q80_screen_final_batch_kernel<N_IN>, dim3((unsigned) batch), dim3(512), 0, s,
               (const Q80B*) head_q8_0, (const Q81B*) x_q8_1, tiles, (const float2*) cand, out_ids, out_logits);
    check("q80_screen_top1_batch");
}

void q80_screen_top1(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                     void* scratch, int32_t* out_id, void* stream, float* out_logit) {
    check_width(n_in, "q80_screen_top1");
    if (n_in == 2048) screen_top1_impl<2048>(screen, head_q8_0, x_q8_1, n_rows, scratch, out_id, stream, out_logit);
    else screen_top1_impl<3072>(screen, head_q8_0, x_q8_1, n_rows, scratch, out_id, stream, out_logit);
}

void q80_screen_top1_batch(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                           int batch, void* scratch, int32_t* out_ids, void* stream, float* out_logits) {
    if (batch <= 0) return;
    if (batch == 1) {
        q80_screen_top1(screen, head_q8_0, x_q8_1, n_in, n_rows, scratch, out_ids, stream, out_logits);
        return;
    }
    check_width(n_in, "q80_screen_top1_batch");
    if (n_in == 2048) screen_top1_batch_impl<2048>(screen, head_q8_0, x_q8_1, n_rows, batch, scratch, out_ids, stream, out_logits);
    else screen_top1_batch_impl<3072>(screen, head_q8_0, x_q8_1, n_rows, batch, scratch, out_ids, stream, out_logits);
}

}  // namespace basalt::kernels
