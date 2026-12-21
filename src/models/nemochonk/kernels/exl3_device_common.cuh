// src/models/nemochonk/kernels/exl3_device_common.cuh - Shared device-only EXL3 trellis/MMA/FWHT128 helpers.
// Contains no __global__ kernels so multiple .cu translation units can share exact EXL3 math cleanly.
#pragma once

#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::nemochonk::exl3_dev {

inline constexpr int kHad = kernels::cpu::kExl3Had;  // 128
inline constexpr uint32_t kMul1 = kernels::cpu::kExl3Mul1;

struct u32x8 {
    uint32_t v[8];
};

struct ActRef {
    __half* hi;
    __half* lo;
    float* inv;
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

__device__ __forceinline__ void fwht128_warp_pair(float (&v)[4], int lane) {
    constexpr float kScale = 0.08838834764831845f;
    {
        const float a0 = v[0], b0 = v[1];
        v[0] = a0 + b0;
        v[1] = a0 - b0;
        const float a1 = v[2], b1 = v[3];
        v[2] = a1 + b1;
        v[3] = a1 - b1;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool neg = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], mask);
            v[k] = neg ? (o - v[k]) : (v[k] + o);
        }
    }
    {
        const float a0 = v[0], b0 = v[2];
        v[0] = a0 + b0;
        v[2] = a0 - b0;
        const float a1 = v[1], b1 = v[3];
        v[1] = a1 + b1;
        v[3] = a1 - b1;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= kScale;
}

__device__ __forceinline__ int frag_pos(int i) {
    const int r = i & 15;
    const int t = (r & 7) >> 1;
    const int j = (r & 1) + ((r >> 3) << 1);
    return (i & ~15) + 4 * t + j;
}

__device__ __forceinline__ float fwht128_stage(float v, float* sm256, int tx) {
    constexpr float kScale = 0.08838834764831845f;
    const int lane = tx & 31;
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, len);
        v = (lane & len) ? (o - v) : (v + o);
    }
    sm256[tx] = v;
    __syncthreads();
    const float o32 = sm256[tx ^ 32];
    v = (tx & 32) ? (o32 - v) : (v + o32);
    sm256[kHad + tx] = v;
    __syncthreads();
    const float o64 = sm256[kHad + (tx ^ 64)];
    v = (tx & 64) ? (o64 - v) : (v + o64);
    return v * kScale;
}

}  // namespace basalt::models::nemochonk::exl3_dev
