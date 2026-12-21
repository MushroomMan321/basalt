// src/models/nemochonk/kernels/exl3_lmhead_screen.cu - Lossless 2-stage 1-bit coarse -> exact EXL3 block-refine
// target LM head for 262,144-row EXL3 output.weight (sm_120a / sm_121a).
//
// Weight layout:
// - 1-bit sign weights packed in mma.m16n8k32 A-fragment order, paired across 2 consecutive 256-col groups (512 cols)
//   into contiguous 256-bit u32x8 words for Blackwell ld.global.L1::no_allocate.L2::evict_first.v8.u32 streaming.
// - Per-128-col L1-mean FP16 scales (__half2 per (r0, r1) pair, 24 groups/row for K=3072 -> 12.0 MiB).
// - Total shadow footprint for 262,144 x 3,072: 96.0 MiB bits + 12.0 MiB scales = 108.0 MiB.
#include "models/nemochonk/kernels/exl3_lmhead_screen.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "models/nemochonk/kernels/exl3_device_common.cuh"
#include "models/nemochonk/overlay.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cfloat>
#include <cstdlib>

namespace basalt::models::nemochonk {
namespace {

using namespace exl3_dev;

constexpr int kScaleGrp = 128;    // 128-col scale groups (aligned to kHad=128; 24 groups for K=3072)
constexpr int kBitChunk = 512;    // 512 cols per v8.u32 load (4 x 128-col scale groups; 6 chunks for K=3072)
constexpr int kMaxOb = 2048;
constexpr int kSmXStrideU2 = 36;  // 36 uint2 = 288 B/tok for 256 cols -> 0 SMEM bank conflicts on lds.64

size_t align256(size_t n) noexcept { return (n + 255u) & ~static_cast<size_t>(255u); }

size_t screen_bits_bytes(int N, int K) noexcept {
    const size_t n_ob = static_cast<size_t>(N / kHad);
    const size_t n_chunks = static_cast<size_t>(K / kBitChunk);
    return n_ob * 8u * n_chunks * 32u * sizeof(u32x8);
}

size_t screen_scales_bytes(int N, int K) noexcept {
    const size_t n_ob = static_cast<size_t>(N / kHad);
    const size_t n_sgrp = static_cast<size_t>(K / kScaleGrp);
    return n_ob * 8u * n_sgrp * 8u * sizeof(__half2);
}

// Expand 4 low bits into 4 signed int8 bytes: bit=1 -> +1 (0x01), bit=0 -> -1 (0xFF).
__device__ __forceinline__ uint32_t spread1_pm1(uint32_t b4) {
    const uint32_t m = ((b4 & 15u) * 0x00204081u) & 0x01010101u;
    return ~(m * 0xFEu);
}

__device__ __forceinline__ void mma_s8(
    int32_t (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t float_to_ordered(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

template <typename KernelT, typename... Args>
inline void launch_pdl_ex(KernelT kernel, dim3 grid, dim3 block, cudaStream_t s, Args... args) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    static const bool ok = kernels::pdl_kernel_ok(reinterpret_cast<const void*>(kernel));
    if (ok) {
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = s;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, args...);
        return;
    }
#endif
    kernel<<<grid, block, 0, s>>>(args...);
}

// -----------------------------------------------------------------------------
// 0. Load-time 1-bit (v8.u32 paired 512-col chunks) + per-128-col L1 scale packer
// -----------------------------------------------------------------------------
// Grid: dim3(n_ob_chunk, n_chunks), Block: dim3(256) (8 warps, 16 rows/warp).
__device__ void pack_screen_chunk_stage(
    unsigned bx, unsigned by, unsigned tx,
    const __nv_bfloat16* __restrict__ w_bf16,
    u32x8* __restrict__ dst_bits,
    __half2* __restrict__ dst_scales,
    int ob_offset, int K, int n_chunks) {
    const int local_ob = static_cast<int>(bx);
    const int ch = static_cast<int>(by);
    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    const int grp = lane >> 2;
    const int tig = lane & 3;

    const int local_r0 = local_ob * kHad + warp * 16 + grp;
    const int local_r1 = local_r0 + 8;
    const __nv_bfloat16* p0 = w_bf16 + static_cast<size_t>(local_r0) * K + ch * kBitChunk;
    const __nv_bfloat16* p1 = w_bf16 + static_cast<size_t>(local_r1) * K + ch * kBitChunk;

    const int global_ob = ob_offset + local_ob;
    const int n_sgrp = n_chunks * 4;
    const size_t base_w_ch = (static_cast<size_t>(global_ob) * 8u + static_cast<size_t>(warp)) * static_cast<size_t>(n_chunks) + static_cast<size_t>(ch);
    const size_t base_w_sg = (static_cast<size_t>(global_ob) * 8u + static_cast<size_t>(warp)) * static_cast<size_t>(n_sgrp) + static_cast<size_t>(ch * 4);

    u32x8 out_w{};
#pragma unroll
    for (int sg = 0; sg < 4; ++sg) {
        float abs0 = 0.0f;
        float abs1 = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int c_lo = sg * 128 + s * 32 + tig * 4;
            const int c_hi = c_lo + 16;
            uint32_t m16 = 0u;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float f00 = __bfloat162float(p0[c_lo + j]);
                const float f10 = __bfloat162float(p1[c_lo + j]);
                const float f01 = __bfloat162float(p0[c_hi + j]);
                const float f11 = __bfloat162float(p1[c_hi + j]);
                abs0 += fabsf(f00) + fabsf(f01);
                abs1 += fabsf(f10) + fabsf(f11);
                if (f00 >= 0.0f) m16 |= (1u << j);
                if (f10 >= 0.0f) m16 |= (1u << (4 + j));
                if (f01 >= 0.0f) m16 |= (1u << (8 + j));
                if (f11 >= 0.0f) m16 |= (1u << (12 + j));
            }
            const int w_idx = sg * 2 + (s >> 1);
            if ((s & 1) == 0) {
                out_w.v[w_idx] = m16;
            } else {
                out_w.v[w_idx] |= (m16 << 16);
            }
        }
        abs0 += __shfl_xor_sync(0xffffffffu, abs0, 1);
        abs0 += __shfl_xor_sync(0xffffffffu, abs0, 2);
        abs1 += __shfl_xor_sync(0xffffffffu, abs1, 1);
        abs1 += __shfl_xor_sync(0xffffffffu, abs1, 2);
        if (tig == 0) {
            constexpr float kInvSg = 1.0f / static_cast<float>(kScaleGrp);
            dst_scales[(base_w_sg + static_cast<size_t>(sg)) * 8u + static_cast<size_t>(grp)] =
                __floats2half2_rn(abs0 * kInvSg, abs1 * kInvSg);
        }
    }
    dst_bits[base_w_ch * 32u + static_cast<size_t>(lane)] = out_w;
}

__global__ void __launch_bounds__(256) exl3_lmhead_pack_screen_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    u32x8* __restrict__ dst_bits,
    __half2* __restrict__ dst_scales,
    int ob_offset, int K, int n_chunks) {
    pack_screen_chunk_stage(blockIdx.x, blockIdx.y, threadIdx.x, w_bf16, dst_bits, dst_scales, ob_offset, K, n_chunks);
}

// -----------------------------------------------------------------------------
// 1A. Activation per-128-col INT8 quantization into mma_s8 B-fragment uint2 order
//     Grid: dim3(n_sgrp, T), Block: dim3(128) (4 warps = 4 x 32-col slices)
// -----------------------------------------------------------------------------
__device__ void quant_act_bfrag_stage(
    unsigned bx, unsigned by, unsigned tx,
    float* sm_red,
    const __nv_bfloat16* __restrict__ x_bf16,
    uint2* __restrict__ x_q_u2,
    float* __restrict__ x_sc,
    int K, int n_sgrp) {
    kernels::pdl_launch_dependents();
    const int sg = static_cast<int>(bx);
    const int t = static_cast<int>(by);
    const int tid = static_cast<int>(tx);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* row = x_bf16 + static_cast<size_t>(t) * K + sg * kScaleGrp;
    const float v = __bfloat162float(row[tid]);
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) sm_red[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(sm_red[0], sm_red[1]), fmaxf(sm_red[2], sm_red[3]));
    const float sc = fmaxf(amax / 127.0f, 1e-12f);
    const float inv = 1.0f / sc;
    if (tid == 0) x_sc[t * n_sgrp + sg] = sc;

    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    const uint32_t b0 = __shfl_sync(0xffffffffu, qb, (lane & ~3) + 0);
    const uint32_t b1 = __shfl_sync(0xffffffffu, qb, (lane & ~3) + 1);
    const uint32_t b2 = __shfl_sync(0xffffffffu, qb, (lane & ~3) + 2);
    const uint32_t b3 = __shfl_sync(0xffffffffu, qb, (lane & ~3) + 3);
    const uint32_t word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    const uint32_t hi_word = __shfl_xor_sync(0xffffffffu, word, 16);
    if ((lane & 3) == 0 && lane < 16) {
        const int tig = lane >> 2;
        // 16 uint2 per 128-col scale group (4 slices * 4 tig)
        x_q_u2[(static_cast<size_t>(t) * n_sgrp + sg) * 16u + warp * 4 + tig] = make_uint2(word, hi_word);
    }
}

__global__ void __launch_bounds__(128) exl3_lmhead_quant_act_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint2* __restrict__ x_q_u2,
    float* __restrict__ x_sc,
    int K, int n_sgrp) {
    __shared__ float sm_red[4];
    quant_act_bfrag_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm_red, x_bf16, x_q_u2, x_sc, K, n_sgrp);
}

// -----------------------------------------------------------------------------
// 1B. 1-Bit Coarse Block-Max Screen (Blackwell 256-bit v8.u32 L2::evict_first,
//     per-128-col scales, 108 MiB total read, zero 262K write)
// -----------------------------------------------------------------------------
struct CoarseScreenArgs {
    const u32x8* w1b;
    const __half2* wsc;
    const uint2* x_q_u2;
    const float* x_sc;
    float* blk_max;  // [T, n_ob]
    int T;
    int n_ob;
    int n_chunks;    // K / 512 (6 for K=3072)
};

template <int NTG>
__device__ void coarse_block_max_stage(
    const CoarseScreenArgs& a, unsigned bx, unsigned bz, unsigned tx,
    uint2* sm_x, float* sm_xsc, float* sm_red) {
    constexpr int kMaxTChunk = NTG * 8;
    const int ob = static_cast<int>(bx);
    const int t0 = static_cast<int>(bz) * kMaxTChunk;
    const int nc = min(kMaxTChunk, a.T - t0);
    const int tid = static_cast<int>(tx);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tig = lane & 3;
    const int n_sgrp = a.n_chunks * 4;

    const size_t base_w_ch = (static_cast<size_t>(ob) * 8u + static_cast<size_t>(warp)) * static_cast<size_t>(a.n_chunks);
    const size_t base_w_sg = (static_cast<size_t>(ob) * 8u + static_cast<size_t>(warp)) * static_cast<size_t>(n_sgrp);
    const u32x8* wp = a.w1b + base_w_ch * 32u + static_cast<size_t>(lane);
    const __half2* sp = a.wsc + base_w_sg * 8u + static_cast<size_t>(grp);

    // Pre-PDL Blackwell 256-bit L2::evict_first weight prefetch for chunk 0!
    u32x8 w_cur{};
    if (a.n_chunks > 0) w_cur = ld_v8_u32_ef(wp);
    kernels::pdl_wait();
    if (nc <= 0) return;

    // Load one 256-col half-chunk (2 x 128-col scale groups = 32 uint2/tok) into SMEM.
    auto load_x_half = [&](int buf, int g256) {
        uint2* dst_b = sm_x + buf * kMaxTChunk * kSmXStrideU2;
        const int total_u2 = nc * 32;
        for (int idx = tid; idx < total_u2; idx += 256) {
            const int tc = idx >> 5;
            const int u = idx & 31;
            dst_b[tc * kSmXStrideU2 + u] = __ldg(a.x_q_u2 + (static_cast<size_t>(t0 + tc) * n_sgrp + g256 * 2) * 16u + u);
        }
        const int total_sc = nc * 2;
        if (tid < total_sc) {
            const int tc = tid >> 1;
            const int h = tid & 1;
            sm_xsc[buf * (kMaxTChunk * 2) + tid] = __ldg(a.x_sc + (t0 + tc) * n_sgrp + g256 * 2 + h);
        }
    };

    load_x_half(0, 0);
    __syncthreads();

    float f_acc[NTG][4];
#pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        f_acc[tg][0] = 0.0f; f_acc[tg][1] = 0.0f; f_acc[tg][2] = 0.0f; f_acc[tg][3] = 0.0f;
    }

    auto run_half_256 = [&](const uint32_t (&w4)[4], int sg_base, int buf) {
        const uint2* x_cur = sm_x + buf * kMaxTChunk * kSmXStrideU2;
        const float* xsc_cur = sm_xsc + buf * (kMaxTChunk * 2);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const float2 ws = __half22float2(__ldg(sp + static_cast<size_t>(sg_base + sub) * 8u));
            int32_t i_acc[NTG][4];
#pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                i_acc[tg][0] = 0; i_acc[tg][1] = 0; i_acc[tg][2] = 0; i_acc[tg][3] = 0;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t wpair = w4[sub * 2 + (s >> 1)];
                const uint32_t ms = (s & 1) ? (wpair >> 16) : wpair;
                const uint32_t av[4] = {
                    spread1_pm1(ms), spread1_pm1(ms >> 4), spread1_pm1(ms >> 8), spread1_pm1(ms >> 12),
                };
#pragma unroll
                for (int tg = 0; tg < NTG; ++tg) {
                    const int tok_b = tg * 8 + grp;
                    const uint2 bv = (tok_b < nc)
                        ? x_cur[tok_b * kSmXStrideU2 + (sub * 4 + s) * 4 + tig]
                        : make_uint2(0u, 0u);
                    mma_s8(i_acc[tg], av, bv.x, bv.y);
                }
            }
#pragma unroll
            for (int tg = 0; tg < NTG; ++tg) {
                const int ta = tg * 8 + 2 * tig;
                const int tb = ta + 1;
                const float xsa = (ta < nc) ? xsc_cur[ta * 2 + sub] : 0.0f;
                const float xsb = (tb < nc) ? xsc_cur[tb * 2 + sub] : 0.0f;
                f_acc[tg][0] = fmaf(ws.x * xsa, static_cast<float>(i_acc[tg][0]), f_acc[tg][0]);
                f_acc[tg][1] = fmaf(ws.x * xsb, static_cast<float>(i_acc[tg][1]), f_acc[tg][1]);
                f_acc[tg][2] = fmaf(ws.y * xsa, static_cast<float>(i_acc[tg][2]), f_acc[tg][2]);
                f_acc[tg][3] = fmaf(ws.y * xsb, static_cast<float>(i_acc[tg][3]), f_acc[tg][3]);
            }
        }
    };

    for (int ch = 0; ch < a.n_chunks; ++ch) {
        // Overlap loading second 256-col half into buf 1 while computing first 256-col half in buf 0
        load_x_half(1, ch * 2 + 1);
        const uint32_t w_lo[4] = {w_cur.v[0], w_cur.v[1], w_cur.v[2], w_cur.v[3]};
        run_half_256(w_lo, ch * 4, 0);
        __syncthreads();

        // Prefetch next 512-col weight chunk (256-bit v8.u32) + next half-0 activations while computing half-1
        u32x8 w_nxt{};
        if (ch + 1 < a.n_chunks) {
            w_nxt = ld_v8_u32_ef(wp + static_cast<size_t>(ch + 1) * 32u);
            load_x_half(0, (ch + 1) * 2);
        }
        const uint32_t w_hi[4] = {w_cur.v[4], w_cur.v[5], w_cur.v[6], w_cur.v[7]};
        run_half_256(w_hi, ch * 4 + 2, 1);
        w_cur = w_nxt;
        if (ch + 1 < a.n_chunks) __syncthreads();
    }

    kernels::pdl_launch_dependents();

#pragma unroll
    for (int tg = 0; tg < NTG; ++tg) {
        float ma = fmaxf(f_acc[tg][0], f_acc[tg][2]);
        float mb = fmaxf(f_acc[tg][1], f_acc[tg][3]);
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 4));
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 8));
        ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, 16));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 4));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 8));
        mb = fmaxf(mb, __shfl_xor_sync(0xffffffffu, mb, 16));
        if (grp == 0) {
            sm_red[warp * kMaxTChunk + tg * 8 + 2 * tig] = ma;
            sm_red[warp * kMaxTChunk + tg * 8 + 2 * tig + 1] = mb;
        }
    }
    __syncthreads();

    if (tid < nc) {
        float best = sm_red[tid];
#pragma unroll
        for (int w = 1; w < 8; ++w) best = fmaxf(best, sm_red[w * kMaxTChunk + tid]);
        a.blk_max[static_cast<size_t>(t0 + tid) * static_cast<size_t>(a.n_ob) + ob] = best;
    }
}

template <int NTG>
__global__ void __launch_bounds__(256, NTG == 4 ? 2 : 3) exl3_lmhead_coarse_block_max_kernel(CoarseScreenArgs a) {
    constexpr int kMaxTChunk = NTG * 8;
    __shared__ uint2 sm_x[2 * kMaxTChunk * kSmXStrideU2];
    __shared__ float sm_xsc[2 * kMaxTChunk * 2];
    __shared__ float sm_red[8 * kMaxTChunk];
    coarse_block_max_stage<NTG>(a, blockIdx.x, blockIdx.z, threadIdx.x, sm_x, sm_xsc, sm_red);
}

// -----------------------------------------------------------------------------
// 2A & 2B. Exact Top-M_blk block selection per token + union mask compaction
// -----------------------------------------------------------------------------
__device__ void select_top_blocks_stage(
    unsigned bx, unsigned tx,
    uint32_t* sm_keys, uint32_t* sm_hist, uint32_t* sm_wsum,
    uint32_t* s_want, uint32_t* s_need,
    const float* __restrict__ blk_max, int32_t* __restrict__ tok_top_obs,
    int n_ob, int top_blocks) {
    kernels::pdl_wait();
    const int t = static_cast<int>(bx);
    const int tid = static_cast<int>(tx);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = blk_max + static_cast<size_t>(t) * static_cast<size_t>(n_ob);
    int32_t* out = tok_top_obs + static_cast<size_t>(t) * static_cast<size_t>(top_blocks);

    for (int i = tid; i < n_ob; i += 256) {
        sm_keys[i] = float_to_ordered(__ldg(row + i));
    }
    if (tid == 0) {
        *s_want = 0u;
        *s_need = static_cast<uint32_t>(top_blocks);
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        sm_hist[tid] = 0u;
        __syncthreads();
        const uint32_t want = *s_want;
        const uint32_t need = *s_need;
        for (int i = tid; i < n_ob; i += 256) {
            const uint32_t k = sm_keys[i];
            const bool active = ((k & mask) == want);
            const uint32_t act_mask = __ballot_sync(0xffffffffu, active);
            if (active) {
                const uint32_t bin = (k >> shift) & 255u;
                const uint32_t peers = __match_any_sync(act_mask, bin);
                if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
                    atomicAdd(&sm_hist[bin], static_cast<uint32_t>(__popc(peers)));
                }
            }
        }
        __syncthreads();

        const uint32_t c_bin = sm_hist[255 - tid];
        uint32_t ws = c_bin;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += v;
        }
        if (lane == 31) sm_wsum[warp] = ws;
        __syncthreads();
        if (warp == 0) {
            uint32_t wt = (lane < 8) ? sm_wsum[lane] : 0u;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, wt, o);
                if (lane >= o) wt += v;
            }
            if (lane < 8) sm_wsum[lane] = wt;
        }
        __syncthreads();
        const uint32_t incl = (warp > 0 ? sm_wsum[warp - 1] : 0u) + ws;
        const uint32_t excl = incl - c_bin;
        if (excl < need && incl >= need) {
            *s_want = want | (static_cast<uint32_t>(255 - tid) << shift);
            *s_need = need - excl;
        }
        mask |= (255u << shift);
        __syncthreads();
    }

    const uint32_t kth = *s_want;
    const uint32_t eq_need = *s_need;
    const uint32_t above_cnt = static_cast<uint32_t>(top_blocks) - eq_need;

    // Zero-atomic deterministic parallel compaction over contiguous 8-block slices (n_ob <= 2048).
    const int base = tid * 8;
    uint32_t my_gt = 0u;
    uint32_t my_eq = 0u;
    uint32_t gt_mask = 0u;
    uint32_t eq_mask = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int idx = base + j;
        if (idx < n_ob) {
            const uint32_t k = sm_keys[idx];
            if (k > kth) {
                gt_mask |= (1u << j);
                ++my_gt;
            } else if (k == kth) {
                eq_mask |= (1u << j);
                ++my_eq;
            }
        }
    }

    // Both totals <= 2048 < 65536, so packed (eq << 16) | gt scans cleanly with zero cross-half carry.
    const uint32_t packed = (my_eq << 16) | my_gt;
    uint32_t ws = packed;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, ws, o);
        if (lane >= o) ws += v;
    }
    if (lane == 31) sm_wsum[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? sm_wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, wt, o);
            if (lane >= o) wt += v;
        }
        if (lane < 8) sm_wsum[lane] = wt;
    }
    __syncthreads();

    const uint32_t excl_packed = (warp > 0 ? sm_wsum[warp - 1] : 0u) + ws - packed;
    uint32_t gt_pos = excl_packed & 0xffffu;
    uint32_t eq_pos = excl_packed >> 16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (gt_mask & (1u << j)) {
            if (gt_pos < above_cnt) out[gt_pos] = base + j;
            ++gt_pos;
        } else if (eq_mask & (1u << j)) {
            if (eq_pos < eq_need) out[above_cnt + eq_pos] = base + j;
            ++eq_pos;
        }
    }
    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) exl3_lmhead_select_top_blocks_kernel(
    const float* __restrict__ blk_max, int32_t* __restrict__ tok_top_obs, int n_ob, int top_blocks) {
    __shared__ uint32_t sm_keys[kMaxOb];
    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_wsum[8];
    __shared__ uint32_t s_want, s_need;
    select_top_blocks_stage(
        blockIdx.x, threadIdx.x, sm_keys, sm_hist, sm_wsum,
        &s_want, &s_need, blk_max, tok_top_obs, n_ob, top_blocks);
}

__device__ void union_obs_stage(
    unsigned tx, unsigned long long* sm_mask, uint32_t* sm_wsum,
    const int32_t* __restrict__ tok_top_obs,
    int32_t* __restrict__ active_obs,
    uint64_t* __restrict__ active_masks,
    int32_t* __restrict__ d_n_active,
    int T, int n_ob, int top_blocks) {
    const int tid = static_cast<int>(tx);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < n_ob; i += 256) sm_mask[i] = 0ull;
    kernels::pdl_wait();
    __syncthreads();

    const int total = T * top_blocks;
    for (int i = tid; i < total; i += 256) {
        const int t = i / top_blocks;
        const int ob = tok_top_obs[i];
        if (ob >= 0 && ob < n_ob) {
            atomicOr(&sm_mask[ob], 1ull << static_cast<unsigned>(t));
        }
    }
    __syncthreads();

    const int base = tid * 8;
    uint32_t my_cnt = 0u;
    unsigned long long m[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ob = base + j;
        m[j] = (ob < n_ob) ? sm_mask[ob] : 0ull;
        my_cnt += (m[j] != 0ull) ? 1u : 0u;
    }

    uint32_t ws = my_cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t v = __shfl_up_sync(0xffffffffu, ws, o);
        if (lane >= o) ws += v;
    }
    if (lane == 31) sm_wsum[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 8) ? sm_wsum[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, wt, o);
            if (lane >= o) wt += v;
        }
        if (lane < 8) sm_wsum[lane] = wt;
    }
    __syncthreads();

    const uint32_t base_out = (warp > 0 ? sm_wsum[warp - 1] : 0u) + ws - my_cnt;
    uint32_t cur = base_out;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (m[j] != 0ull) {
            active_obs[cur] = base + j;
            active_masks[cur] = static_cast<uint64_t>(m[j]);
            ++cur;
        }
    }
    if (tid == 255) {
        *d_n_active = static_cast<int32_t>(sm_wsum[7]);
    }
    kernels::pdl_launch_dependents();
}

__global__ void __launch_bounds__(256) exl3_lmhead_union_obs_kernel(
    const int32_t* __restrict__ tok_top_obs,
    int32_t* __restrict__ active_obs,
    uint64_t* __restrict__ active_masks,
    int32_t* __restrict__ d_n_active,
    int T, int n_ob, int top_blocks) {
    __shared__ unsigned long long sm_mask[kMaxOb];
    __shared__ uint32_t sm_wsum[8];
    union_obs_stage(threadIdx.x, sm_mask, sm_wsum, tok_top_obs, active_obs, active_masks, d_n_active, T, n_ob, top_blocks);
}

// -----------------------------------------------------------------------------
// 3A. Exact EXL3 Prep + Block-Indexed Exact EXL3 Refine -> Per-Block Best (val, idx)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kHad) exl3_lmhead_prep_kernel(
    const __nv_bfloat16* __restrict__ x, const __half* __restrict__ suh, ActRef a, int K) {
    __shared__ float sm[2 * kHad];
    __shared__ float smax[4];
    kernels::pdl_launch_dependents();
    const int b = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int tx = static_cast<int>(threadIdx.x);
    const int i = b * kHad + tx;
    const float v0 = __bfloat162float(x[static_cast<size_t>(row) * K + i]) * __half2float(suh[i]);
    const float v = fwht128_stage(v0, sm, tx);

    const int warp = tx >> 5;
    const int lane = tx & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) smax[warp] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
    const bool live = amax >= 0x1p-100f;
    const int ex = live ? static_cast<int>((__float_as_uint(amax) >> 23) & 0xffu) - 126 : 0;
    const float s = live ? __uint_as_float(static_cast<uint32_t>(127 + 14 - ex) << 23) : 0.0f;
    const float scaled = v * s;
    const __half h = __float2half_rn(scaled);
    const size_t p = static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(b) * kHad + frag_pos(tx);
    a.hi[p] = h;
    a.lo[p] = __float2half_rn(scaled - __half2float(h));
    if (tx == 0) {
        a.inv[static_cast<size_t>(row) * static_cast<size_t>(K / kHad) + b] =
            live ? __uint_as_float(static_cast<uint32_t>(127 + ex - 14) << 23) : 0.0f;
    }
}

struct RefineArgs {
    const uint32_t* trellis;
    const __half* svh;
    ActRef x;
    const int32_t* active_obs;
    const uint64_t* active_masks;
    const int32_t* d_n_active;
    float* blk_best_val;     // [T, max_active_stride]
    int32_t* blk_best_idx;   // [T, max_active_stride]
    int T;
    int N;
    int K;
    int max_active_stride;
};

__device__ __forceinline__ void refine_epilogue_argmax(
    const RefineArgs& a, int ob, int active_idx, uint64_t tmask,
    int t0, int nc, int warp, int lane, int n_warps, const float* out_sm) {
    const __half2* svh2 = reinterpret_cast<const __half2*>(a.svh + ob * kHad);
    const float2 sv0 = __half22float2(__ldg(svh2 + lane));
    const float2 sv1 = __half22float2(__ldg(svh2 + 32 + lane));
    const int r_base = ob * kHad;
    for (int c = warp; c < nc; c += n_warps) {
        const int tok = t0 + c;
        if (((tmask >> static_cast<unsigned>(tok)) & 1ull) == 0ull) {
            if (lane == 0) {
                a.blk_best_val[static_cast<size_t>(tok) * a.max_active_stride + active_idx] = -FLT_MAX;
                a.blk_best_idx[static_cast<size_t>(tok) * a.max_active_stride + active_idx] = -1;
            }
            continue;
        }
        const float2* in2 = reinterpret_cast<const float2*>(out_sm + c * kHad);
        const float2 p0 = in2[lane];
        const float2 p1 = in2[32 + lane];
        float v[4] = {p0.x, p0.y, p1.x, p1.y};
        fwht128_warp_pair(v, lane);
        const float y[4] = {v[0] * sv0.x, v[1] * sv0.y, v[2] * sv1.x, v[3] * sv1.y};
        const int id[4] = {r_base + 2 * lane, r_base + 2 * lane + 1, r_base + 64 + 2 * lane, r_base + 64 + 2 * lane + 1};

        float bv = y[0];
        int bi = id[0];
#pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (y[j] > bv || (y[j] == bv && id[j] < bi)) {
                bv = y[j];
                bi = id[j];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            a.blk_best_val[static_cast<size_t>(tok) * a.max_active_stride + active_idx] = bv;
            a.blk_best_idx[static_cast<size_t>(tok) * a.max_active_stride + active_idx] = bi;
        }
    }
}

template <int K2, int TOK_MODE>
__device__ void exl3_refine_block_stage(
    const RefineArgs& a, unsigned bx, unsigned bz, unsigned tx,
    float* out_sm, uint32_t* w_sm) {
    constexpr int W = 4 * K2;
    constexpr bool kNarrow = (TOK_MODE == 0);
    constexpr bool kTwoGrp = (TOK_MODE == 2);
    kernels::pdl_wait();
    const int n_active = *a.d_n_active;
    const int t0 = static_cast<int>(bz) * 16;
    const int nc = min(16, a.T - t0);
    if (nc <= 0 || n_active <= 0) {
        kernels::pdl_launch_dependents();
        return;
    }

    const int warp = static_cast<int>(tx) >> 5;
    const int lane = static_cast<int>(tx) & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nb = a.K / kHad;
    const size_t band_stride = static_cast<size_t>(a.K / 16) * W;

    const int nc0 = min(8, nc);
    const int nc1 = max(0, nc - 8);
    const int eb0 = kNarrow ? (gid & 3) : gid;
    const int ec0_0 = kNarrow ? ((2 * tig) & 3) : (2 * tig);
    const int ec1_0 = ec0_0 + 1;
    const size_t xrow0 = static_cast<size_t>(t0 + min(eb0, nc0 - 1)) * static_cast<size_t>(a.K);
    const uint2* __restrict__ xh0 = reinterpret_cast<const uint2*>(((kNarrow && gid >= 4) ? a.x.lo : a.x.hi) + xrow0) + tig;
    const uint2* __restrict__ xl0 = reinterpret_cast<const uint2*>(a.x.lo + xrow0) + tig;
    const float* __restrict__ inv0_0 = a.x.inv + static_cast<size_t>(t0 + min(ec0_0, nc0 - 1)) * static_cast<size_t>(nb);
    const float* __restrict__ inv1_0 = a.x.inv + static_cast<size_t>(t0 + min(ec1_0, nc0 - 1)) * static_cast<size_t>(nb);

    const uint2* __restrict__ xh1 = nullptr;
    const uint2* __restrict__ xl1 = nullptr;
    const float* __restrict__ inv0_1 = nullptr;
    const float* __restrict__ inv1_1 = nullptr;
    if constexpr (kTwoGrp) {
        const int nc1_safe = max(1, nc1);
        const int row1_b = min(a.T - 1, t0 + 8 + min(gid, nc1_safe - 1));
        const int row1_c0 = min(a.T - 1, t0 + 8 + min(2 * tig, nc1_safe - 1));
        const int row1_c1 = min(a.T - 1, t0 + 8 + min(2 * tig + 1, nc1_safe - 1));
        const size_t xrow1 = static_cast<size_t>(row1_b) * static_cast<size_t>(a.K);
        xh1 = reinterpret_cast<const uint2*>(a.x.hi + xrow1) + tig;
        xl1 = reinterpret_cast<const uint2*>(a.x.lo + xrow1) + tig;
        inv0_1 = a.x.inv + static_cast<size_t>(row1_c0) * static_cast<size_t>(nb);
        inv1_1 = a.x.inv + static_cast<size_t>(row1_c1) * static_cast<size_t>(nb);
    }

    const uint64_t chunk_mask = (nc >= 64) ? ~0ull : (((1ull << static_cast<unsigned>(nc)) - 1ull) << static_cast<unsigned>(t0));

    for (int active_idx = static_cast<int>(bx); active_idx < n_active; active_idx += static_cast<int>(gridDim.x)) {
        const int ob = a.active_obs[active_idx];
        const uint64_t tmask = a.active_masks[active_idx];
        if ((tmask & chunk_mask) == 0ull) {
            if (warp == 0 && lane < nc) {
                const int tok = t0 + lane;
                a.blk_best_val[static_cast<size_t>(tok) * a.max_active_stride + active_idx] = -FLT_MAX;
                a.blk_best_idx[static_cast<size_t>(tok) * a.max_active_stride + active_idx] = -1;
            }
            continue;
        }

        const int band = ob * 8 + warp;
        const uint32_t* t_band = a.trellis + static_cast<size_t>(band) * band_stride;

        float rh0[4] = {0.f, 0.f, 0.f, 0.f}, rl0[4] = {0.f, 0.f, 0.f, 0.f};
        float rh1[4] = {0.f, 0.f, 0.f, 0.f}, rl1[4] = {0.f, 0.f, 0.f, 0.f};

        if constexpr (K2 == 8) {
            const int prev_lane = (lane - 1) & 31;
            u32x8 w_cur = ld_v8_u32_ef(t_band + lane * 8);
#pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                u32x8 w_nxt;
                if (b + 1 < nb) w_nxt = ld_v8_u32_ef(t_band + static_cast<size_t>(b + 1) * 256u + lane * 8);
                const float s0_0 = __ldg(inv0_0 + b);
                const float s1_0 = __ldg(inv1_0 + b);
                const float s0_1 = kTwoGrp ? __ldg(inv0_1 + b) : 0.0f;
                const float s1_1 = kTwoGrp ? __ldg(inv1_1 + b) : 0.0f;
                float dh0[4] = {0.f, 0.f, 0.f, 0.f};
                float dl0[4] = {0.f, 0.f, 0.f, 0.f};
                float dh1[4] = {0.f, 0.f, 0.f, 0.f};
                float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t w_prev = __shfl_sync(0xffffffffu, w_cur.v[i], prev_lane);
                    uint32_t st[8], af[4];
                    states8_k2_8_from_pair(w_cur.v[i], w_prev, st);
                    tile_frag(st, af);
                    const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
                    mma16816(dh0, af, h0.x, h0.y);
                    if constexpr (!kNarrow) {
                        const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                        mma16816(dl0, af, l0.x, l0.y);
                    }
                    if constexpr (kTwoGrp) {
                        const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                        const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                        mma16816(dh1, af, h1.x, h1.y);
                        mma16816(dl1, af, l1.x, l1.y);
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
                w_cur = w_nxt;
            }
        } else {
            uint32_t* sm_warp_w = w_sm + warp * 384;
#pragma unroll 1
            for (int b = 0; b < nb; ++b) {
                const uint32_t* tb = t_band + static_cast<size_t>(b) * 384u;
                const u32x8 lo8 = ld_v8_u32_ef(tb + lane * 8);
                const uint4 hi4 = ld_v4_u32_ef(tb + 256 + lane * 4);
#pragma unroll
                for (int j = 0; j < 8; ++j) sm_warp_w[lane * 8 + j] = lo8.v[j];
                sm_warp_w[256 + lane * 4 + 0] = hi4.x;
                sm_warp_w[256 + lane * 4 + 1] = hi4.y;
                sm_warp_w[256 + lane * 4 + 2] = hi4.z;
                sm_warp_w[256 + lane * 4 + 3] = hi4.w;
                __syncwarp();
                const float s0_0 = __ldg(inv0_0 + b);
                const float s1_0 = __ldg(inv1_0 + b);
                const float s0_1 = kTwoGrp ? __ldg(inv0_1 + b) : 0.0f;
                const float s1_1 = kTwoGrp ? __ldg(inv1_1 + b) : 0.0f;
                float dh0[4] = {0.f, 0.f, 0.f, 0.f};
                float dl0[4] = {0.f, 0.f, 0.f, 0.f};
                float dh1[4] = {0.f, 0.f, 0.f, 0.f};
                float dl1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t st[8], af[4];
                    states8_generic<12>(sm_warp_w + i * 48, lane, st);
                    tile_frag(st, af);
                    const uint2 h0 = __ldg(xh0 + 32 * b + 4 * i);
                    mma16816(dh0, af, h0.x, h0.y);
                    if constexpr (!kNarrow) {
                        const uint2 l0 = __ldg(xl0 + 32 * b + 4 * i);
                        mma16816(dl0, af, l0.x, l0.y);
                    }
                    if constexpr (kTwoGrp) {
                        const uint2 h1 = __ldg(xh1 + 32 * b + 4 * i);
                        const uint2 l1 = __ldg(xl1 + 32 * b + 4 * i);
                        mma16816(dh1, af, h1.x, h1.y);
                        mma16816(dl1, af, l1.x, l1.y);
                    }
                }
                __syncwarp();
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
        }

        auto finish_vec = [&](const float (&rh)[4], const float (&rl)[4], float (&run)[4]) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                run[j] = rh[j] + (kNarrow ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
            }
        };
        float run0[4], run1[4];
        finish_vec(rh0, rl0, run0);
        if constexpr (kTwoGrp) finish_vec(rh1, rl1, run1);

        if constexpr (K2 == 12) __syncthreads();
        const int base_o = warp * 16;
        if (!(kNarrow && tig >= 2)) {
            if (ec0_0 < nc0) {
                out_sm[ec0_0 * kHad + base_o + gid] = run0[0];
                out_sm[ec0_0 * kHad + base_o + gid + 8] = run0[2];
            }
            if (ec1_0 < nc0) {
                out_sm[ec1_0 * kHad + base_o + gid] = run0[1];
                out_sm[ec1_0 * kHad + base_o + gid + 8] = run0[3];
            }
        }
        if constexpr (kTwoGrp) {
            const int g1_c0 = 8 + 2 * tig;
            const int g1_c1 = g1_c0 + 1;
            if (g1_c0 < nc) {
                out_sm[g1_c0 * kHad + base_o + gid] = run1[0];
                out_sm[g1_c0 * kHad + base_o + gid + 8] = run1[2];
            }
            if (g1_c1 < nc) {
                out_sm[g1_c1 * kHad + base_o + gid] = run1[1];
                out_sm[g1_c1 * kHad + base_o + gid + 8] = run1[3];
            }
        }
        __syncthreads();

        refine_epilogue_argmax(a, ob, active_idx, tmask, t0, nc, warp, lane, 8, out_sm);
        __syncthreads();
    }
    kernels::pdl_launch_dependents();
}

template <int K2, int TOK_MODE>
__global__ void __launch_bounds__(256, TOK_MODE == 2 ? 2 : (TOK_MODE == 1 ? 3 : 4))
exl3_lmhead_refine_kernel(RefineArgs a) {
    constexpr int kOutRows = (TOK_MODE == 0) ? 4 : ((TOK_MODE == 1) ? 8 : 16);
    __shared__ union {
        float out_sm[kOutRows * kHad];
        uint32_t w_sm[K2 == 12 ? 8 * 384 : 1];
    } sm;
    exl3_refine_block_stage<K2, TOK_MODE>(a, blockIdx.x, blockIdx.z, threadIdx.x, sm.out_sm, sm.w_sm);
}

// -----------------------------------------------------------------------------
// 3B. Final exact deterministic argmax reduce over active_idx in [0..*d_n_active)
// -----------------------------------------------------------------------------
__device__ void reduce_picks_stage(
    unsigned bx, unsigned tx, float* sm_v, int32_t* sm_i,
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    const int32_t* __restrict__ d_n_active, int32_t* __restrict__ out_picks,
    int max_active_stride) {
    kernels::pdl_wait();
    const int t = static_cast<int>(bx);
    const int tid = static_cast<int>(tx);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_active = *d_n_active;
    const float* vr = blk_val + static_cast<size_t>(t) * max_active_stride;
    const int32_t* ir = blk_idx + static_cast<size_t>(t) * max_active_stride;

    float bv = -FLT_MAX;
    int32_t bi = 0x7fffffff;
    for (int idx = tid; idx < n_active; idx += 256) {
        const int32_t ii = ir[idx];
        if (ii < 0) continue;
        const float vv = vr[idx];
        if (vv > bv || (vv == bv && ii < bi)) {
            bv = vv;
            bi = ii;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) {
        sm_v[warp] = bv;
        sm_i[warp] = bi;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < 8) ? sm_v[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? sm_i[lane] : 0x7fffffff;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) out_picks[t] = (wi == 0x7fffffff) ? 0 : wi;
    }
}

__global__ void __launch_bounds__(256) exl3_lmhead_reduce_picks_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    const int32_t* __restrict__ d_n_active, int32_t* __restrict__ out_picks,
    int max_active_stride) {
    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    reduce_picks_stage(blockIdx.x, threadIdx.x, sm_v, sm_i, blk_val, blk_idx, d_n_active, out_picks, max_active_stride);
}

struct ScratchLayout {
    uint2* x_q_u2;
    float* x_sc;
    float* blk_max;
    int32_t* tok_top_obs;
    int32_t* active_obs;
    uint64_t* active_masks;
    int32_t* d_n_active;
    float* blk_best_val;
    int32_t* blk_best_idx;
    int max_active_stride;
};

ScratchLayout parse_scratch(void* ptr, int max_tokens, int N, int K) noexcept {
    uint8_t* p = static_cast<uint8_t*>(ptr);
    const int n_ob = N / kHad;
    const int n_sgrp = K / kScaleGrp;
    ScratchLayout L{};
    L.max_active_stride = n_ob;
    L.x_q_u2 = reinterpret_cast<uint2*>(p);
    p += align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_sgrp) * 16u * sizeof(uint2));
    L.x_sc = reinterpret_cast<float*>(p);
    p += align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_sgrp) * sizeof(float));
    L.blk_max = reinterpret_cast<float*>(p);
    p += align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_ob) * sizeof(float));
    L.tok_top_obs = reinterpret_cast<int32_t*>(p);
    p += align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_ob) * sizeof(int32_t));
    L.active_obs = reinterpret_cast<int32_t*>(p);
    p += align256(static_cast<size_t>(n_ob) * sizeof(int32_t));
    L.active_masks = reinterpret_cast<uint64_t*>(p);
    p += align256(static_cast<size_t>(n_ob) * sizeof(uint64_t));
    L.d_n_active = reinterpret_cast<int32_t*>(p);
    p += align256(sizeof(int32_t));
    L.blk_best_val = reinterpret_cast<float*>(p);
    p += align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_ob) * sizeof(float));
    L.blk_best_idx = reinterpret_cast<int32_t*>(p);
    return L;
}

}  // namespace

size_t exl3_lmhead_screen_bytes(int N, int K) noexcept {
    return align256(screen_bits_bytes(N, K)) + align256(screen_scales_bytes(N, K));
}

size_t exl3_lmhead_screen_scratch_bytes(int max_tokens, int N, int K) noexcept {
    const int n_ob = N / kHad;
    const int n_sgrp = K / kScaleGrp;
    return align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_sgrp) * 16u * sizeof(uint2)) +
           align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_sgrp) * sizeof(float)) +
           align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_ob) * sizeof(float)) +
           align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_ob) * sizeof(int32_t)) +
           align256(static_cast<size_t>(n_ob) * sizeof(int32_t)) +
           align256(static_cast<size_t>(n_ob) * sizeof(uint64_t)) +
           align256(sizeof(int32_t)) +
           align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_ob) * sizeof(float)) +
           align256(static_cast<size_t>(max_tokens) * static_cast<size_t>(n_ob) * sizeof(int32_t));
}

void launch_exl3_lmhead_screen_pack_chunk(
    const __nv_bfloat16* w_bf16_chunk, void* screen_dev,
    int ob_offset, int n_ob_chunk, int N, int K, cudaStream_t stream) {
    if (n_ob_chunk <= 0 || N <= 0 || K <= 0) return;
    const int n_chunks = K / kBitChunk;
    uint8_t* base = static_cast<uint8_t*>(screen_dev);
    u32x8* dst_bits = reinterpret_cast<u32x8*>(base);
    __half2* dst_scales = reinterpret_cast<__half2*>(base + align256(screen_bits_bytes(N, K)));
    exl3_lmhead_pack_screen_kernel<<<dim3(static_cast<unsigned>(n_ob_chunk), static_cast<unsigned>(n_chunks)), 256, 0, stream>>>(
        w_bf16_chunk, dst_bits, dst_scales, ob_offset, K, n_chunks);
}

void launch_exl3_lmhead_coarse_block_max(
    const __nv_bfloat16* x_bf16, const void* screen_dev, float* blk_max_out,
    int T, int N, int K, void* screen_scratch, cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    const int n_ob = N / kHad;
    const int n_chunks = K / kBitChunk;
    const int n_sgrp = K / kScaleGrp;
    const ScratchLayout sc = parse_scratch(screen_scratch, T, N, K);
    const uint8_t* sbase = static_cast<const uint8_t*>(screen_dev);
    const u32x8* w1b = reinterpret_cast<const u32x8*>(sbase);
    const __half2* wsc = reinterpret_cast<const __half2*>(sbase + align256(screen_bits_bytes(N, K)));

    exl3_lmhead_quant_act_kernel<<<dim3(static_cast<unsigned>(n_sgrp), static_cast<unsigned>(T)), 128, 0, stream>>>(
        x_bf16, sc.x_q_u2, sc.x_sc, K, n_sgrp);

    CoarseScreenArgs cargs{w1b, wsc, sc.x_q_u2, sc.x_sc, blk_max_out, T, n_ob, n_chunks};
    if (T <= 8) {
        launch_pdl_ex(exl3_lmhead_coarse_block_max_kernel<1>, dim3(static_cast<unsigned>(n_ob), 1, 1), dim3(256), stream, cargs);
    } else if (T <= 16) {
        launch_pdl_ex(exl3_lmhead_coarse_block_max_kernel<2>, dim3(static_cast<unsigned>(n_ob), 1, 1), dim3(256), stream, cargs);
    } else {
        const unsigned zc = static_cast<unsigned>((T + 31) / 32);
        launch_pdl_ex(exl3_lmhead_coarse_block_max_kernel<4>, dim3(static_cast<unsigned>(n_ob), 1, zc), dim3(256), stream, cargs);
    }
}

void launch_exl3_lmhead_screen_argmax(
    const __nv_bfloat16* x_bf16, const void* w_exl3_dev, const void* screen_dev, int32_t* out_picks,
    int k2, int T, int N, int K, int top_blocks,
    void* exl3_act_scratch, void* screen_scratch, cudaStream_t stream) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    const int n_ob = N / kHad;
    const int nb = K / kHad;
    const int eff_top = std::clamp(top_blocks, 1, n_ob);
    const ScratchLayout sc = parse_scratch(screen_scratch, T, N, K);

    // Stage 0: Overlap EXL3 activation FWHT128 prep early (only depends on x_bf16, 1.2 us)
    const Exl3DevLayout L = exl3_dev_layout(k2, static_cast<uint64_t>(K), static_cast<uint64_t>(N));
    const uint8_t* wbase = static_cast<const uint8_t*>(w_exl3_dev);
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(wbase);
    const __half* suh = reinterpret_cast<const __half*>(wbase + L.suh_off);
    const __half* svh = reinterpret_cast<const __half*>(wbase + L.svh_off);

    uint8_t* ap = static_cast<uint8_t*>(exl3_act_scratch);
    const size_t hl_bytes = align256(static_cast<size_t>(T) * static_cast<size_t>(K) * sizeof(__half));
    ActRef act;
    act.hi = reinterpret_cast<__half*>(ap);
    ap += hl_bytes;
    act.lo = reinterpret_cast<__half*>(ap);
    ap += hl_bytes;
    act.inv = reinterpret_cast<float*>(ap);

    exl3_lmhead_prep_kernel<<<dim3(static_cast<unsigned>(nb), static_cast<unsigned>(T)), kHad, 0, stream>>>(
        x_bf16, suh, act, K);

    // Stage 1: 1-bit coarse per-block max [T, n_ob]
    launch_exl3_lmhead_coarse_block_max(x_bf16, screen_dev, sc.blk_max, T, N, K, screen_scratch, stream);

    // Stage 2: Exact per-token top-M_blk block selection + deduplicated union mask (PDL-chained)
    launch_pdl_ex(exl3_lmhead_select_top_blocks_kernel, dim3(static_cast<unsigned>(T)), dim3(256), stream,
                  sc.blk_max, sc.tok_top_obs, n_ob, eff_top);
    launch_pdl_ex(exl3_lmhead_union_obs_kernel, dim3(1), dim3(256), stream,
                  sc.tok_top_obs, sc.active_obs, sc.active_masks, sc.d_n_active, T, n_ob, eff_top);

    // Stage 3A: Block-indexed exact EXL3 refine (PDL-chained)
    const int max_grid_x = std::min({n_ob, T * eff_top, 512});
    const int z_blocks = (T + 15) / 16;
    const dim3 rgrid(static_cast<unsigned>(max_grid_x), 1, static_cast<unsigned>(z_blocks));
    RefineArgs rargs{
        trellis, svh, act, sc.active_obs, sc.active_masks, sc.d_n_active,
        sc.blk_best_val, sc.blk_best_idx, T, N, K, sc.max_active_stride,
    };

    const int tok_mode = (T <= 4) ? 0 : (T <= 8 ? 1 : 2);
    if (k2 == 8) {
        if (tok_mode == 0) {
            launch_pdl_ex(exl3_lmhead_refine_kernel<8, 0>, rgrid, dim3(256), stream, rargs);
        } else if (tok_mode == 1) {
            launch_pdl_ex(exl3_lmhead_refine_kernel<8, 1>, rgrid, dim3(256), stream, rargs);
        } else {
            launch_pdl_ex(exl3_lmhead_refine_kernel<8, 2>, rgrid, dim3(256), stream, rargs);
        }
    } else if (k2 == 12) {
        if (tok_mode == 0) {
            launch_pdl_ex(exl3_lmhead_refine_kernel<12, 0>, rgrid, dim3(256), stream, rargs);
        } else if (tok_mode == 1) {
            launch_pdl_ex(exl3_lmhead_refine_kernel<12, 1>, rgrid, dim3(256), stream, rargs);
        } else {
            launch_pdl_ex(exl3_lmhead_refine_kernel<12, 2>, rgrid, dim3(256), stream, rargs);
        }
    } else {
        basalt::log::error("nemochonk", "exl3_lmhead_screen_argmax: unsupported k2=%d", k2);
        std::exit(1);
    }

    // Stage 3B: Exact final argmax reduce over active blocks (PDL-chained)
    launch_pdl_ex(exl3_lmhead_reduce_picks_kernel, dim3(static_cast<unsigned>(T)), dim3(256), stream,
                  sc.blk_best_val, sc.blk_best_idx, sc.d_n_active, out_picks, sc.max_active_stride);
}

}  // namespace basalt::models::nemochonk
