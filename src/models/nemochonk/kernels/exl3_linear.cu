// src/models/nemochonk/kernels/exl3_linear.cu - High-BW dense EXL3 linear GEMM (fused output FWHT_128 + svh +
// Clamped-ReLU^2 epilogue, K2=8 256-bit v8.u32 warp-shuffle path, K2=12 coalesced SMEM path, SM-aware deterministic
// ticketed Split-K) and BF16 prefill dequantizer for sm_120a / sm_121a.
//
// Trellis layout and mul1 codebook follow ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp; see THIRD_PARTY_LICENSES).
#include "models/nemochonk/kernels/exl3_linear.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "models/nemochonk/overlay.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::models::nemochonk {
namespace {

constexpr int kHad = kernels::cpu::kExl3Had;  // 128
constexpr uint32_t kMul1 = kernels::cpu::kExl3Mul1;
constexpr int kMaxSplits = 16;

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

__device__ __forceinline__ uint4 ld_v4_u32_ef(const void* ptr) {
    return __ldcs(static_cast<const uint4*>(ptr));
}

__host__ __device__ constexpr int step_end(int k2, int t) {
    return (k2 % 2 == 0) ? (t + 1) * (k2 / 2) : ((t + 1) / 2) * k2 + ((t % 2 == 0) ? (k2 / 2) : 0);
}

__device__ __forceinline__ float mul1_f32(uint32_t state) {
    const uint32_t s = __dp4a(state * kMul1, 0x01010101u, 0x6400u);
    return __half2float(__hfma(__ushort_as_half(static_cast<unsigned short>(s)),
                               __ushort_as_half(static_cast<unsigned short>(0x1eee)),
                               __ushort_as_half(static_cast<unsigned short>(0xc931))));
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void tile_frag(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * kMul1, 0x01010101u, 0x6400u);
    const __half2 k_inv = __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee));
    const __half2 k_bias = __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931));
    constexpr int kStep[4] = {0, 4, 2, 6};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
        const __half2 w = __hfma2(*reinterpret_cast<const __half2*>(&p), k_inv, k_bias);
        a[r] = *reinterpret_cast<const uint32_t*>(&w);
    }
}

__device__ __forceinline__ void states8_k2_8_from_pair(uint32_t w_cur, uint32_t w_prev, uint32_t (&st)[8]) {
    const uint32_t v0 = __funnelshift_r(w_cur, w_prev, 16);
    st[0] = (v0 >> 12) & 0xffffu;
    st[1] = (v0 >> 8) & 0xffffu;
    st[2] = (v0 >> 4) & 0xffffu;
    st[3] = v0 & 0xffffu;
    st[4] = (w_cur >> 12) & 0xffffu;
    st[5] = (w_cur >> 8) & 0xffffu;
    st[6] = (w_cur >> 4) & 0xffffu;
    st[7] = w_cur & 0xffffu;
}

template <int K2>
__device__ __forceinline__ uint64_t window64_ptr(const uint32_t* tile, int e) {
    constexpr int W = 4 * K2;
    const int hi = (e - 1) >> 5;
    const int s = ((hi + 1) << 5) - e;
    const int m1 = (hi == 0) ? (W - 1) : (hi - 1);
    const int m2 = (m1 == 0) ? (W - 1) : (m1 - 1);
    const uint64_t w = (static_cast<uint64_t>(tile[m1]) << 32) | tile[hi];
    return (w >> s) | ((static_cast<uint64_t>(tile[m2]) << 32) << (32 - s));
}

template <int K2>
__device__ __forceinline__ uint32_t window32_ptr(const uint32_t* tile, int e) {
    constexpr int W = 4 * K2;
    const int hi = (e - 1) >> 5;
    const int s = ((hi + 1) << 5) - e;
    const int m1 = (hi == 0) ? (W - 1) : (hi - 1);
    return __funnelshift_r(tile[hi], tile[m1], s);
}

template <int K2>
__device__ __forceinline__ void states8_generic(const uint32_t* tile, int lane, uint32_t (&st)[8]) {
    const int e0 = 4 * lane * K2;
    constexpr int kEnd[8] = {
        step_end(K2, 0), step_end(K2, 1), step_end(K2, 2), step_end(K2, 3),
        step_end(K2, 4), step_end(K2, 5), step_end(K2, 6), step_end(K2, 7),
    };
    if constexpr (kEnd[7] - kEnd[0] + 16 <= 32) {
        const uint32_t v = window32_ptr<K2>(tile, e0 + kEnd[7]);
#pragma unroll
        for (int i = 0; i < 8; ++i) st[i] = (v >> (kEnd[7] - kEnd[i])) & 0xffffu;
    } else if constexpr (kEnd[3] - kEnd[0] + 16 <= 32 && kEnd[7] - kEnd[4] + 16 <= 32) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t v = window32_ptr<K2>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) st[4 * g + i] = (v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & 0xffffu;
        }
    } else {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint64_t v = window64_ptr<K2>(tile, e0 + kEnd[4 * g + 3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                st[4 * g + i] = static_cast<uint32_t>(v >> (kEnd[4 * g + 3] - kEnd[4 * g + i])) & 0xffffu;
            }
        }
    }
}

__device__ __forceinline__ float fwht128_stage(float v, float* sm, int tx) {
#pragma unroll
    for (int len = 1; len < kHad; len <<= 1) {
        sm[tx] = v;
        __syncthreads();
        const float o = sm[tx ^ len];
        v = (tx & len) ? (o - v) : (v + o);
        __syncthreads();
    }
    return v * 0.08838834764831845f;
}

__device__ __forceinline__ float apply_clamped_relu2(float v, float s) {
    if (v <= 0.0f) return 0.0f;
    const float c = s * tanhf(v / s);
    return c * c;
}

struct ActRef {
    __half* hi;
    __half* lo;
    float* inv;
};

__device__ __forceinline__ int frag_pos(int i) {
    const int r = i & 15;
    const int t = (r & 7) >> 1;
    const int j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

__device__ __forceinline__ void exl3_dense_prep_stage(
    unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh,
    ActRef a, int K) {
    kernels::pdl_launch_dependents();
    const int b = static_cast<int>(bx);
    const int row = static_cast<int>(by);
    const int i = b * kHad + static_cast<int>(tx);
    const float v0 = __bfloat162float(x[static_cast<size_t>(row) * K + i]) * __half2float(suh[i]);
    const float v = fwht128_stage(v0, sm, static_cast<int>(tx));

    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? static_cast<int>((__float_as_uint(amax) >> 23) & 0xffu) - 126 : 0;
    const float s = live ? __uint_as_float(static_cast<uint32_t>(127 + 14 - ex) << 23) : 0.0f;
    const float scaled = v * s;
    const __half h = __float2half_rn(scaled);
    const size_t p = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(b) * kHad + frag_pos(static_cast<int>(tx));
    a.hi[p] = h;
    a.lo[p] = __float2half_rn(scaled - __half2float(h));
    if (tx == 0) {
        a.inv[static_cast<size_t>(row) * static_cast<size_t>(K / kHad) + b] =
            live ? __uint_as_float(static_cast<uint32_t>(127 + ex - 14) << 23) : 0.0f;
    }
}

__global__ void __launch_bounds__(kHad) exl3_dense_prep_kernel(
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh, ActRef a, int K) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    exl3_dense_prep_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, x, suh, a, K);
}

// Repack K2=8 trellis [N/16, K/128, 8 tiles, 32 lanes] -> [N/16, K/128, 32 lanes, 8 tiles] for single v8.u32 load.
__device__ __forceinline__ void exl3_k2_8_repack_stage(
    unsigned bx, unsigned tx, const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    const size_t base = static_cast<size_t>(bx) * 256u;
    const int tile_i = static_cast<int>(tx) >> 5;  // 0..7
    const int lane = static_cast<int>(tx) & 31;    // 0..31
    dst[base + lane * 8 + tile_i] = src[base + tile_i * 32 + lane];
}

__global__ void __launch_bounds__(256) exl3_k2_8_repack_kernel(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst) {
    exl3_k2_8_repack_stage(blockIdx.x, threadIdx.x, src, dst);
}

struct DenseGemmArgs {
    const uint32_t* trellis;
    const __half* svh;
    ActRef x;
    void* y;
    float* splitk;
    int32_t* tickets;
    int T;
    int N;
    int K;
    int ld_y;
    int k_splits;
    float clamp_relu2_scale;
};

// Decode one 128-input block (8 tiles) for band `band_idx` of a warp and issue MMA across 1 or 2 8-token groups.
template <int K2, int TOK_MODE>
__device__ __forceinline__ void run_block_k2(
    const uint32_t* __restrict__ band_base, int b, int lane,
    uint32_t* sm_warp_w,
    const uint2* __restrict__ xh0, const uint2* __restrict__ xl0,
    const uint2* __restrict__ xh1, const uint2* __restrict__ xl1,
    float s0_0, float s1_0, float s0_1, float s1_1,
    float (&rh0)[4], float (&rl0)[4], float (&rh1)[4], float (&rl1)[4]) {
    constexpr bool kNarrow = (TOK_MODE == 0);
    constexpr bool kTwoGrp = (TOK_MODE == 2);
    float dh0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dl0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dh1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dl1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if constexpr (K2 == 8) {
        // Repacked v8.u32 layout: one 256-bit load gets all 8 tiles for this lane; warp shuffle fetches neighbor word.
        const uint32_t* blk_ptr = band_base + static_cast<size_t>(b) * 256u + lane * 8;
        const u32x8 w = ld_v8_u32_ef(blk_ptr);
        const int prev_lane = (lane - 1) & 31;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t w_prev = __shfl_sync(0xffffffffu, w.v[i], prev_lane);
            uint32_t st[8], a[4];
            states8_k2_8_from_pair(w.v[i], w_prev, st);
            tile_frag(st, a);
            const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
            mma16816(dh0, a, h0.x, h0.y);
            if constexpr (!kNarrow) {
                const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                mma16816(dl0, a, l0.x, l0.y);
            }
            if constexpr (kTwoGrp) {
                const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                mma16816(dh1, a, h1.x, h1.y);
                mma16816(dl1, a, l1.x, l1.y);
            }
        }
    } else if constexpr (K2 == 12) {
        // Standard 6.0 bpw layout: 8 tiles = 384 uint32 = 12 uint32/lane -> 1x v8.u32 + 1x v4.u32 into SMEM.
        const uint32_t* tb = band_base + static_cast<size_t>(b) * 384u;
        const u32x8 lo8 = ld_v8_u32_ef(tb + lane * 8);
        const uint4 hi4 = ld_v4_u32_ef(tb + 256 + lane * 4);
#pragma unroll
        for (int j = 0; j < 8; ++j) sm_warp_w[lane * 8 + j] = lo8.v[j];
        sm_warp_w[256 + lane * 4 + 0] = hi4.x;
        sm_warp_w[256 + lane * 4 + 1] = hi4.y;
        sm_warp_w[256 + lane * 4 + 2] = hi4.z;
        sm_warp_w[256 + lane * 4 + 3] = hi4.w;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t st[8], a[4];
            states8_generic<12>(sm_warp_w + i * 48, lane, st);
            tile_frag(st, a);
            const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
            mma16816(dh0, a, h0.x, h0.y);
            if constexpr (!kNarrow) {
                const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                mma16816(dl0, a, l0.x, l0.y);
            }
            if constexpr (kTwoGrp) {
                const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                mma16816(dh1, a, h1.x, h1.y);
                mma16816(dl1, a, l1.x, l1.y);
            }
        }
        __syncthreads();
    } else {
        constexpr int W = 4 * K2;
        const uint32_t* tb = band_base + static_cast<size_t>(b) * (8u * W);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t st[8], a[4];
            states8_generic<K2>(tb + i * W, lane, st);
            tile_frag(st, a);
            const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
            mma16816(dh0, a, h0.x, h0.y);
            if constexpr (!kNarrow) {
                const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                mma16816(dl0, a, l0.x, l0.y);
            }
            if constexpr (kTwoGrp) {
                const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                mma16816(dh1, a, h1.x, h1.y);
                mma16816(dl1, a, l1.x, l1.y);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        rh0[j] = fmaf(dh0[j], (j & 1) ? s1_0 : s0_0, rh0[j]);
        if constexpr (!kNarrow) rl0[j] = fmaf(dl0[j], (j & 1) ? s1_0 : s0_0, rl0[j]);
        if constexpr (kTwoGrp) {
            rh1[j] = fmaf(dh1[j], (j & 1) ? s1_1 : s0_1, rh1[j]);
            rl1[j] = fmaf(dl1[j], (j & 1) ? s1_1 : s0_1, rl1[j]);
        }
    }
}

// Dense EXL3 stage: 128 threads (4 warps) own one 128-output Hadamard block `ob` (2 bands of 16 outputs per warp).
// TOK_MODE: 0 = T_chunk <= 4 (NARROW), 1 = 5..8 (WIDE), 2 = 9..16 (TWO_WIDE reusing weights across 16 tokens).
template <int K2, bool OUT_F32, int TOK_MODE>
__device__ void exl3_dense_gemm_stage(
    const DenseGemmArgs& a, unsigned bx, unsigned by, unsigned bz, unsigned tx,
    float* out_sm, uint32_t* w_sm, int* last_sm) {
    constexpr int W = 4 * K2;
    constexpr bool kNarrow = (TOK_MODE == 0);
    constexpr bool kTwoGrp = (TOK_MODE == 2);
    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int ob = static_cast<int>(bx);
    const int split_idx = static_cast<int>(by);
    const int t0 = static_cast<int>(bz) * 16;
    const int nc = min(16, a.T - t0);
    if (nc <= 0) return;

    const int nc0 = min(8, nc);
    const int nc1 = max(0, nc - 8);
    const int nb = a.K / kHad;
    const int b0 = split_idx * nb / a.k_splits;
    const int b1 = (split_idx + 1) * nb / a.k_splits;

    const int band0 = ob * 8 + warp * 2;
    const int band1 = band0 + 1;
    const size_t band_stride = static_cast<size_t>(a.K / 16) * W;
    const uint32_t* t_band0 = a.trellis + static_cast<size_t>(band0) * band_stride;
    const uint32_t* t_band1 = a.trellis + static_cast<size_t>(band1) * band_stride;

    kernels::pdl_wait();

    // Activation pointers for group 0 (tokens t0..t0+nc0-1) and optional group 1 (tokens t0+8..t0+nc-1)
    const int eb0 = kNarrow ? (gid & 3) : gid;
    const int ec0_0 = kNarrow ? ((2 * tig) & 3) : (2 * tig);
    const int ec1_0 = ec0_0 + 1;
    const size_t xrow0 = static_cast<size_t>(t0 + min(eb0, nc0 - 1)) * static_cast<size_t>(a.K);
    const uint2* __restrict__ xh0 = reinterpret_cast<const uint2*>(((kNarrow && gid >= 4) ? a.x.lo : a.x.hi) + xrow0) + tig;
    const uint2* __restrict__ xl0 = reinterpret_cast<const uint2*>(a.x.lo + xrow0) + tig;
    const float* __restrict__ inv0_0 = a.x.inv + static_cast<size_t>(t0 + min(ec0_0, nc0 - 1)) * static_cast<size_t>(nb);
    const float* __restrict__ inv1_0 = a.x.inv + static_cast<size_t>(t0 + min(ec1_0, nc0 - 1)) * static_cast<size_t>(nb);

    const int nc1_safe = max(1, nc1);
    const int row1_b = min(a.T - 1, t0 + 8 + min(gid, nc1_safe - 1));
    const int row1_c0 = min(a.T - 1, t0 + 8 + min(2 * tig, nc1_safe - 1));
    const int row1_c1 = min(a.T - 1, t0 + 8 + min(2 * tig + 1, nc1_safe - 1));
    const size_t xrow1 = static_cast<size_t>(row1_b) * static_cast<size_t>(a.K);
    const uint2* __restrict__ xh1 = reinterpret_cast<const uint2*>(a.x.hi + xrow1) + tig;
    const uint2* __restrict__ xl1 = reinterpret_cast<const uint2*>(a.x.lo + xrow1) + tig;
    const float* __restrict__ inv0_1 = a.x.inv + static_cast<size_t>(row1_c0) * static_cast<size_t>(nb);
    const float* __restrict__ inv1_1 = a.x.inv + static_cast<size_t>(row1_c1) * static_cast<size_t>(nb);

    // Accumulators for 2 bands x (1 or 2 groups)
    float b0_rh0[4] = {0.f, 0.f, 0.f, 0.f}, b0_rl0[4] = {0.f, 0.f, 0.f, 0.f};
    float b0_rh1[4] = {0.f, 0.f, 0.f, 0.f}, b0_rl1[4] = {0.f, 0.f, 0.f, 0.f};
    float b1_rh0[4] = {0.f, 0.f, 0.f, 0.f}, b1_rl0[4] = {0.f, 0.f, 0.f, 0.f};
    float b1_rh1[4] = {0.f, 0.f, 0.f, 0.f}, b1_rl1[4] = {0.f, 0.f, 0.f, 0.f};

    uint32_t* sm_warp_w = (K2 == 12) ? (w_sm + warp * 384) : nullptr;

#pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const float s0_0 = __ldg(inv0_0 + b);
        const float s1_0 = __ldg(inv1_0 + b);
        const float s0_1 = kTwoGrp ? __ldg(inv0_1 + b) : 0.0f;
        const float s1_1 = kTwoGrp ? __ldg(inv1_1 + b) : 0.0f;

        run_block_k2<K2, TOK_MODE>(
            t_band0, b, lane, sm_warp_w, xh0, xl0, xh1, xl1,
            s0_0, s1_0, s0_1, s1_1, b0_rh0, b0_rl0, b0_rh1, b0_rl1);
        run_block_k2<K2, TOK_MODE>(
            t_band1, b, lane, sm_warp_w, xh0, xl0, xh1, xl1,
            s0_0, s1_0, s0_1, s1_1, b1_rh0, b1_rl0, b1_rh1, b1_rl1);
    }

    // Combine hi + lo and deposit all 128 outputs per token into out_sm[c * 128 + o]
    auto finish_vec = [&](const float (&rh)[4], const float (&rl)[4], float (&run)[4]) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            run[j] = rh[j] + (kNarrow ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
        }
    };
    float b0_run0[4], b1_run0[4], b0_run1[4], b1_run1[4];
    finish_vec(b0_rh0, b0_rl0, b0_run0);
    finish_vec(b1_rh0, b1_rl0, b1_run0);
    if constexpr (kTwoGrp) {
        finish_vec(b0_rh1, b0_rl1, b0_run1);
        finish_vec(b1_rh1, b1_rl1, b1_run1);
    }

    // Ensure K2=12 weight SMEM reads are complete before reusing shared memory for out_sm
    __syncthreads();

    const int base_o0 = warp * 32;
    const int base_o1 = base_o0 + 16;
    if (!(kNarrow && tig >= 2)) {
        if (ec0_0 < nc0) {
            out_sm[ec0_0 * 128 + base_o0 + gid] = b0_run0[0];
            out_sm[ec0_0 * 128 + base_o0 + gid + 8] = b0_run0[2];
            out_sm[ec0_0 * 128 + base_o1 + gid] = b1_run0[0];
            out_sm[ec0_0 * 128 + base_o1 + gid + 8] = b1_run0[2];
        }
        if (ec1_0 < nc0) {
            out_sm[ec1_0 * 128 + base_o0 + gid] = b0_run0[1];
            out_sm[ec1_0 * 128 + base_o0 + gid + 8] = b0_run0[3];
            out_sm[ec1_0 * 128 + base_o1 + gid] = b1_run0[1];
            out_sm[ec1_0 * 128 + base_o1 + gid + 8] = b1_run0[3];
        }
    }
    if constexpr (kTwoGrp) {
        const int g1_c0 = 8 + 2 * tig;
        const int g1_c1 = g1_c0 + 1;
        if (g1_c0 < nc) {
            out_sm[g1_c0 * 128 + base_o0 + gid] = b0_run1[0];
            out_sm[g1_c0 * 128 + base_o0 + gid + 8] = b0_run1[2];
            out_sm[g1_c0 * 128 + base_o1 + gid] = b1_run1[0];
            out_sm[g1_c0 * 128 + base_o1 + gid + 8] = b1_run1[2];
        }
        if (g1_c1 < nc) {
            out_sm[g1_c1 * 128 + base_o0 + gid] = b0_run1[1];
            out_sm[g1_c1 * 128 + base_o0 + gid + 8] = b0_run1[3];
            out_sm[g1_c1 * 128 + base_o1 + gid] = b1_run1[1];
            out_sm[g1_c1 * 128 + base_o1 + gid + 8] = b1_run1[3];
        }
    }
    __syncthreads();

    const int n_ob = a.N / kHad;
    const int ticket_idx = static_cast<int>(bz) * n_ob + ob;
    const size_t split_stride = static_cast<size_t>(a.T) * static_cast<size_t>(a.N);

    if (a.k_splits > 1) {
        float* dst_split = a.splitk + static_cast<size_t>(split_idx) * split_stride;
        for (int c = 0; c < nc; ++c) {
            dst_split[static_cast<size_t>(t0 + c) * a.N + ob * kHad + tx] = out_sm[c * 128 + tx];
        }
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        __syncthreads();
        if (tx == 0) {
            int prev = 0;
            asm volatile("atom.acq_rel.gpu.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(a.tickets + ticket_idx) : "memory");
            const bool is_last = (prev + 1 == a.k_splits);
            if (is_last) a.tickets[ticket_idx] = 0;
            *last_sm = is_last ? 1 : 0;
        }
        __syncthreads();
        if (*last_sm == 0) return;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");

        // Last CTA sums all k_splits partials in strict canonical order s = 0..k_splits-1
        for (int c = 0; c < nc; ++c) {
            float acc = 0.0f;
            const size_t off = static_cast<size_t>(t0 + c) * a.N + ob * kHad + tx;
            for (int s = 0; s < a.k_splits; ++s) {
                acc += a.splitk[static_cast<size_t>(s) * split_stride + off];
            }
            out_sm[c * 128 + tx] = acc;
        }
        __syncthreads();
    }

    // Fused output epilogue: FWHT_128 + * svh + optional Clamped-ReLU^2 -> BF16 (with ld_y) or FP32
    const float sv = __half2float(a.svh[ob * kHad + tx]);
    float* fwht_buf = out_sm + 16 * 128;  // 128 scratch floats after out_sm[16][128]
    for (int c = 0; c < nc; ++c) {
        const float raw = out_sm[c * 128 + tx];
        float val = fwht128_stage(raw, fwht_buf, static_cast<int>(tx)) * sv;
        if constexpr (!OUT_F32) {
            if (a.clamp_relu2_scale > 0.0f) val = apply_clamped_relu2(val, a.clamp_relu2_scale);
            static_cast<__nv_bfloat16*>(a.y)[static_cast<size_t>(t0 + c) * a.ld_y + ob * kHad + tx] =
                __float2bfloat16_rn(val);
        } else {
            static_cast<float*>(a.y)[static_cast<size_t>(t0 + c) * a.ld_y + ob * kHad + tx] = val;
        }
    }
}

template <int K2, bool OUT_F32, int TOK_MODE>
__global__ void __launch_bounds__(kHad) exl3_dense_gemm_kernel(DenseGemmArgs a) {
    // Shared memory layout:
    //  - K2 == 12 uses 4 * 384 uint32 = 6144 B for weight loading, overlapped with out_sm[16*128 + 128] = 8704 B.
    __shared__ union {
        float out_sm[17 * kHad];
        uint32_t w_sm[K2 == 12 ? 4 * 384 : 1];
    } sm;
    __shared__ int last_sm;
    exl3_dense_gemm_stage<K2, OUT_F32, TOK_MODE>(
        a, blockIdx.x, blockIdx.y, blockIdx.z, threadIdx.x, sm.out_sm, sm.w_sm, &last_sm);
}

// Prefill BF16 dequantizer: 128 x 128 tile per CTA (exact analog of exl3_kernels.cu exl3_dequant_stage).
constexpr int kDqRow = kHad + 1;
constexpr int kDqHalf = kHad / 2;
constexpr int kDqT = 512;
constexpr size_t kDqSmem = static_cast<size_t>(kHad) * kDqRow * sizeof(float);

template <int N>
__device__ __forceinline__ void dq_bfly(float* v, int step = 1) {
#pragma unroll
    for (int h = 1; h < N; h <<= 1) {
#pragma unroll
        for (int m = 0; m < N; ++m) {
            if (!(m & h)) {
                const float a = v[m * step];
                const float c = v[(m + h) * step];
                v[m * step] = a + c;
                v[(m + h) * step] = a - c;
            }
        }
    }
}

template <int K2>
__device__ void exl3_dequant_bf16_stage(
    const uint32_t* __restrict__ w, const __half* __restrict__ suh, const __half* __restrict__ svh,
    __nv_bfloat16* __restrict__ dst, int K, int kb, int nb) {
    constexpr int W = 4 * K2;
    extern __shared__ float sm[];
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;
    const int kt_n = K / 16;
    const int r0 = (lane & 3) * 2;

    if constexpr (K2 == 8) {
        // Repacked v8.u32 layout: 8 output bands (n8 = 0..7) x 8 input tiles (kt = 0..7)
        // With 16 warps (512 threads), warps 0..7 each load one band n8 in a single v8.u32 load!
        if (warp < 8) {
            const int n8 = warp;
            const size_t band_idx = static_cast<size_t>(8 * nb + n8);
            const uint32_t* blk_ptr = w + (band_idx * static_cast<size_t>(K / kHad) + static_cast<size_t>(kb)) * 256u + lane * 8;
            const u32x8 words = ld_v8_u32_ef(blk_ptr);
            const int prev_lane = (lane - 1) & 31;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint32_t w_prev = __shfl_sync(0xffffffffu, words.v[kt], prev_lane);
                uint32_t st[8];
                states8_k2_8_from_pair(words.v[kt], w_prev, st);
                float* o = sm + (16 * n8 + (lane >> 2)) * kDqRow + 16 * kt + r0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float a = mul1_f32(st[2 * i]);
                    const float c = mul1_f32(st[2 * i + 1]);
                    float* e = o + (i >> 1) * 8 * kDqRow + (i & 1) * 8;
                    e[0] = a + c;
                    e[1] = a - c;
                }
            }
        }
    } else {
#pragma unroll 1
        for (int j = warp; j < 64; j += kDqT / 32) {
            const int kt = j & 7;
            const int n8 = j >> 3;
            uint32_t st[8];
            states8_generic<K2>(w + (static_cast<size_t>(8 * nb + n8) * kt_n + 8 * kb + kt) * W, lane, st);
            float* o = sm + (16 * n8 + (lane >> 2)) * kDqRow + 16 * kt + r0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = mul1_f32(st[2 * i]);
                const float c = mul1_f32(st[2 * i + 1]);
                float* e = o + (i >> 1) * 8 * kDqRow + (i & 1) * 8;
                e[0] = a + c;
                e[1] = a - c;
            }
        }
    }
    __syncthreads();
    {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = t + kDqT * u;
            const int g = idx >> 7;
            float* e = sm + (idx & 127) * kDqRow + (g & 1) + ((g >> 1) << 5);
            float v[16];
#pragma unroll
            for (int m = 0; m < 16; ++m) v[m] = e[2 * m];
            dq_bfly<16>(v);
#pragma unroll
            for (int m = 0; m < 16; ++m) e[2 * m] = v[m];
        }
    }
    __syncthreads();
    {
        float* e = sm + (t >> 5) * 8 * kDqRow + (t & 31);
        float v[32];
#pragma unroll
        for (int m = 0; m < 32; ++m) v[m] = e[(m & 7) * kDqRow + (m >> 3) * 32];
#pragma unroll
        for (int r = 0; r < 8; ++r) dq_bfly<4>(v + r, 8);
#pragma unroll
        for (int c = 0; c < 4; ++c) dq_bfly<8>(v + 8 * c);
#pragma unroll
        for (int m = 0; m < 32; ++m) e[(m & 7) * kDqRow + (m >> 3) * 32] = v[m];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = t + kDqT * i;
        const int k = idx & 127;
        const int j = idx >> 7;
        float v[16];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            v[m] = sm[(8 * m + j) * kDqRow + k];
            v[8 + m] = sm[(kDqHalf + 8 * m + j) * kDqRow + k];
        }
        dq_bfly<8>(v);
        dq_bfly<8>(v + 8);
        const int c = kb * kHad + k;
        const float sc = __half2float(suh[c]);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int r = nb * kHad + 8 * m + j;
            const float a = v[m];
            const float b = v[8 + m];
            const float v0 = (a + b) * 0.0078125f * sc * __half2float(svh[r]);
            const float v1 = (a - b) * 0.0078125f * sc * __half2float(svh[r + kDqHalf]);
            dst[static_cast<size_t>(r) * K + c] = __float2bfloat16_rn(v0);
            dst[static_cast<size_t>(r + kDqHalf) * K + c] = __float2bfloat16_rn(v1);
        }
    }
}

template <int K2>
__global__ void __launch_bounds__(kDqT) exl3_dequant_bf16_kernel(
    const uint32_t* __restrict__ w, const __half* __restrict__ suh, const __half* __restrict__ svh,
    __nv_bfloat16* __restrict__ dst, int K, int nkb) {
    const int idx = static_cast<int>(blockIdx.x);
    exl3_dequant_bf16_stage<K2>(w, suh, svh, dst, K, idx % nkb, idx / nkb);
}

__device__ __forceinline__ void copy_strided_cols_stage(
    unsigned idx, const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int T, int cols, int ld_dst, int dst_col_off) {
    const int total = T * cols;
    if (static_cast<int>(idx) >= total) return;
    const int t = static_cast<int>(idx) / cols;
    const int c = static_cast<int>(idx) - t * cols;
    dst[static_cast<size_t>(t) * ld_dst + dst_col_off + c] = src[idx];
}

__global__ void __launch_bounds__(256) copy_strided_cols_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int T, int cols, int ld_dst, int dst_col_off) {
    copy_strided_cols_stage(blockIdx.x * blockDim.x + threadIdx.x, src, dst, T, cols, ld_dst, dst_col_off);
}

size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }

int cached_sm_count() {
    static int sm_cache[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    if (sm_cache[dev] == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            sm_cache[dev] = sms;
        } else {
            sm_cache[dev] = 128;
        }
    }
    return sm_cache[dev];
}

// Deterministic SM-aware k_splits (depends ONLY on N, K, sm_count, and scratch capacity, NEVER on T).
int choose_k_splits(int N, int K, bool has_splitk_buf) {
    if (!has_splitk_buf) return 1;
    const int n_ob = N / kHad;
    const int nb = K / kHad;
    const int sms = cached_sm_count();
    if (n_ob >= 2 * sms || nb <= 1) return 1;
    const int max_s_by_mem = (N > 12288) ? 4 : (N > 6144 ? 8 : kMaxSplits);
    const int target_ctas = 2 * sms;
    int ks = (target_ctas + n_ob - 1) / n_ob;
    ks = std::min(ks, std::min(nb, max_s_by_mem));
    return std::max(1, ks);
}

template <int K2, bool OUT_F32>
void dispatch_dense_gemm_k2(const DenseGemmArgs& a, dim3 grid, cudaStream_t s) {
    const int tok_mode = (a.T <= 4) ? 0 : (a.T <= 8 ? 1 : 2);
    if (tok_mode == 0) {
        kernels::launch_pdl(exl3_dense_gemm_kernel<K2, OUT_F32, 0>, grid, dim3(kHad), 0, s, a);
    } else if (tok_mode == 1) {
        kernels::launch_pdl(exl3_dense_gemm_kernel<K2, OUT_F32, 1>, grid, dim3(kHad), 0, s, a);
    } else {
        kernels::launch_pdl(exl3_dense_gemm_kernel<K2, OUT_F32, 2>, grid, dim3(kHad), 0, s, a);
    }
}

template <bool OUT_F32>
void launch_exl3_dense_impl(
    const __nv_bfloat16* x_bf16, const void* w_dev, void* y_out,
    int k2, int T, int N, int K, int ld_y, float clamp_relu2_scale,
    void* act_scratch, float* splitk_scratch, int32_t* tickets_scratch, cudaStream_t s) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    const Exl3DevLayout L = exl3_dev_layout(k2, static_cast<uint64_t>(K), static_cast<uint64_t>(N));
    const uint8_t* base = static_cast<const uint8_t*>(w_dev);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(base);
    const __half* suh = reinterpret_cast<const __half*>(base + L.suh_off);
    const __half* svh = reinterpret_cast<const __half*>(base + L.svh_off);

    uint8_t* p = static_cast<uint8_t*>(act_scratch);
    const size_t hl_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(__half));
    const size_t inv_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K / kHad) * sizeof(float));
    ActRef act;
    act.hi = reinterpret_cast<__half*>(p);
    p += hl_bytes;
    act.lo = reinterpret_cast<__half*>(p);
    p += hl_bytes;
    act.inv = reinterpret_cast<float*>(p);
    (void) inv_bytes;

    const int n_ob = N / kHad;
    const int k_splits = choose_k_splits(N, K, splitk_scratch != nullptr && tickets_scratch != nullptr && !OUT_F32);
    const int z_blocks = (T + 15) / 16;

    exl3_dense_prep_kernel<<<dim3(static_cast<unsigned>(K / kHad), static_cast<unsigned>(T)), kHad, 0, s>>>(
        x_bf16, suh, act, K);

    kernels::PdlScope pdl(true);
    DenseGemmArgs args{
        trellis, svh, act, y_out, splitk_scratch, tickets_scratch,
        T, N, K, ld_y, k_splits, clamp_relu2_scale,
    };
    const dim3 grid(static_cast<unsigned>(n_ob), static_cast<unsigned>(k_splits), static_cast<unsigned>(z_blocks));
    switch (k2) {
        case 8: dispatch_dense_gemm_k2<8, OUT_F32>(args, grid, s); break;
        case 12: dispatch_dense_gemm_k2<12, OUT_F32>(args, grid, s); break;
        default:
            basalt::log::error("nemochonk", "exl3_dense_linear: unsupported bitrate k2=%d", k2);
            std::exit(1);
    }
}

template <int K2>
void set_dq_smem() {
    static bool done = false;
    if (done) return;
    (void) cudaFuncSetAttribute(
        reinterpret_cast<const void*>(exl3_dequant_bf16_kernel<K2>),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kDqSmem));
    done = true;
}

}  // namespace

size_t exl3_dense_act_scratch_bytes(int max_tokens, int max_K) noexcept {
    const size_t hl = align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(max_K) * sizeof(__half));
    const size_t inv = align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(max_K / kHad) * sizeof(float));
    return 2u * hl + inv;
}

void launch_exl3_k2_8_repack_v8(const uint32_t* src, uint32_t* dst, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const unsigned n_blocks = static_cast<unsigned>((N / 16) * (K / kHad));
    exl3_k2_8_repack_kernel<<<n_blocks, 256, 0, stream>>>(src, dst);
}

void launch_exl3_dense_linear_bf16(
    const __nv_bfloat16* x_bf16, const void* w_dev, __nv_bfloat16* y_bf16,
    int k2, int T, int N, int K, int ld_y, float clamp_relu2_scale,
    void* act_scratch, float* splitk_scratch, int32_t* tickets_scratch, cudaStream_t stream) {
    launch_exl3_dense_impl<false>(
        x_bf16, w_dev, y_bf16, k2, T, N, K, ld_y > 0 ? ld_y : N, clamp_relu2_scale,
        act_scratch, splitk_scratch, tickets_scratch, stream);
}

void launch_exl3_dense_linear_f32(
    const __nv_bfloat16* x_bf16, const void* w_dev, float* y_f32,
    int k2, int T, int N, int K,
    void* act_scratch, float* splitk_scratch, int32_t* tickets_scratch, cudaStream_t stream) {
    launch_exl3_dense_impl<true>(
        x_bf16, w_dev, y_f32, k2, T, N, K, N, 0.0f,
        act_scratch, splitk_scratch, tickets_scratch, stream);
}

void launch_exl3_dequant_to_bf16(const void* w_dev, __nv_bfloat16* w_bf16, int k2, int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const Exl3DevLayout L = exl3_dev_layout(k2, static_cast<uint64_t>(K), static_cast<uint64_t>(N));
    const uint8_t* base = static_cast<const uint8_t*>(w_dev);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(base);
    const __half* suh = reinterpret_cast<const __half*>(base + L.suh_off);
    const __half* svh = reinterpret_cast<const __half*>(base + L.svh_off);
    const int nkb = K / kHad;
    const int blocks = nkb * (N / kHad);
    switch (k2) {
        case 8:
            set_dq_smem<8>();
            exl3_dequant_bf16_kernel<8><<<static_cast<unsigned>(blocks), kDqT, kDqSmem, stream>>>(
                trellis, suh, svh, w_bf16, K, nkb);
            break;
        case 12:
            set_dq_smem<12>();
            exl3_dequant_bf16_kernel<12><<<static_cast<unsigned>(blocks), kDqT, kDqSmem, stream>>>(
                trellis, suh, svh, w_bf16, K, nkb);
            break;
        default:
            basalt::log::error("nemochonk", "exl3_dequant_to_bf16: unsupported bitrate k2=%d", k2);
            std::exit(1);
    }
}

void launch_copy_strided_cols_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst,
    int T, int cols, int ld_dst, int dst_col_off, cudaStream_t stream) {
    const int total = T * cols;
    if (total <= 0) return;
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    copy_strided_cols_bf16_kernel<<<grid, 256, 0, stream>>>(src, dst, T, cols, ld_dst, dst_col_off);
}

}  // namespace basalt::models::nemochonk
