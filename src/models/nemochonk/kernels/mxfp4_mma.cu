// src/models/nemochonk/kernels/mxfp4_mma.cu - Native Blackwell sm_120a/sm_121a block-scaled MXFP4xMXFP8
// grouped MoE kernels (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0`)
// operating in-place on GGML block_mxfp4 (17B/32) blobs with 256-bit `v8.u32 L1::no_allocate.L2::evict_first` streaming,
// fused MXFP8 W1 epilogue (eliminating BF16 mid_out write & separate quant launch), and software-pipelined prefill.
#include "models/nemochonk/kernels/latent_moe.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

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

__device__ __forceinline__ void mma_e2m1_e4m3_m16n8k32(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

template <int SHIFT_BITS>
__device__ __forceinline__ uint32_t load_u32_shf(const uint32_t* base_u32, int word_idx) {
    if constexpr (SHIFT_BITS == 0) {
        return base_u32[word_idx];
    } else {
        return __funnelshift_r(base_u32[word_idx], base_u32[word_idx + 1], SHIFT_BITS);
    }
}

__device__ __forceinline__ float subwarp8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ void ue8m0_from_amax(float amax, uint8_t& e8m0_out, float& inv_scale_out) {
    const float scaled = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(scaled);
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    const uint32_t round_up = (mantissa != 0u) && ((exponent != 0u) || (mantissa > 0x400000u)) ? 1u : 0u;
    uint32_t e8m0 = exponent + round_up;
    if (e8m0 > 254u) e8m0 = 254u;
    e8m0_out = static_cast<uint8_t>(e8m0);
    inv_scale_out = (e8m0 == 0u) ? 0.0f : __uint_as_float((254u - e8m0) << 23);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float clamped_relu2_f(float x, float clamp_scale, float inv_clamp) {
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = __bfloat162float(__float2bfloat16(c));
    const float r = fmaxf(0.0f, c);
    return r * r;
}

// Quantize BF16 [T, K] -> u32 E4M3 [T, K/4] + u8 UE8M0 scales [T, K/32] (1 warp per 128 elements).
extern "C" __global__ __launch_bounds__(32) void mxfp4_quant_hlat_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t* __restrict__ x_u32,
    uint8_t* __restrict__ xs_u8,
    int K) {
    const int n_blocks = K / 128;
    const int blk = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int row = blk / n_blocks;
    const int b = blk % n_blocks;
    const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(row) * K + b * 128 + lane * 4);
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float amax = subwarp8_reduce_max(fmaxf(fmaxf(fabsf(lo.x), fabsf(lo.y)), fmaxf(fabsf(hi.x), fabsf(hi.y))));
    uint8_t e8m0 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8m0, inv_s);
    x_u32[static_cast<size_t>(row) * (K / 4) + b * 32 + lane] =
        f32x4_to_e4m3x4(lo.x * inv_s, lo.y * inv_s, hi.x * inv_s, hi.y * inv_s);
    if ((lane & 7) == 0) {
        xs_u8[static_cast<size_t>(row) * (K / 32) + b * 4 + (lane >> 3)] = e8m0;
    }
}

// Decode/Verify W1 (TILE_M=16, N=4096, K=768, row_stride=408B): 64 rows/CTA (grid.x=64), contiguous 256-bit v8.u32 ef,
// native e2m1 x e4m3 MMA, fused Clamped-ReLU^2 + 1x32 MXFP8 output epilogue directly into mid_u32 + mids_u8.
extern "C" __global__ __launch_bounds__(128, 2) void mxfp4_native_w1_m16_fused_fp8_kernel(
    const uint8_t* const* __restrict__ expert_tab,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    uint32_t* __restrict__ mid_u32_out,
    uint8_t* __restrict__ mids_u8_out,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= d_n_tiles[0]) return;

    __shared__ __align__(32) uint32_t s_w32[64 * 102];  // 26,112 B (reused for float s_out[16][64] in epilogue)
    __shared__ __align__(16) uint32_t s_x[16][33];
    __shared__ uint8_t s_xs[16][4];
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_pair[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = static_cast<int>(blockIdx.x) * 64;

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
    }

    const u32x8* gw_v8 = reinterpret_cast<const u32x8*>(expert_tab[eid] + static_cast<size_t>(r0_cta) * 408u);
    u32x8* sw_v8 = reinterpret_cast<u32x8*>(s_w32);
#pragma unroll 1
    for (int i = tid; i < 816; i += 128) {
        sw_v8[i] = ld_v8_u32_ef(gw_v8 + i);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const int k_u32 = K / 4;
    const int n_blk = K / 32;
    const uint32_t* w_warp_u32 = s_w32 + warp * 16 * 102;

    for (int c4 = 0; c4 < 6; ++c4) {
        for (int m = warp; m < cnt; m += 4) {
            const int tok = s_tok[m];
            s_x[m][lane] = __ldg(x_u32 + static_cast<size_t>(tok) * k_u32 + c4 * 32 + lane);
            if (lane < 4) s_xs[m][lane] = __ldg(xs_u8 + static_cast<size_t>(tok) * n_blk + c4 * 4 + lane);
        }
        __syncthreads();

        const uint32_t* r0 = w_warp_u32 + group * 102 + c4 * 17;
        const uint32_t* r1 = w_warp_u32 + (group + 8) * 102 + c4 * 17;
        const uint32_t* rsf = w_warp_u32 + sfa_row * 102 + c4 * 17;

        auto do_bk = [&]<int BK, int W_OFF, int SHF, int SF_W, int SF_SH>() {
            const uint32_t sfa = (rsf[SF_W] >> SF_SH) & 0xFFu;
            const uint32_t w0 = load_u32_shf<SHF>(r0, W_OFF + tig);
            const uint32_t w1 = load_u32_shf<SHF>(r1, W_OFF + tig);
            const uint32_t a0 = (w0 & 0x0F0F0F0Fu) << 2;
            const uint32_t a1 = (w1 & 0x0F0F0F0Fu) << 2;
            const uint32_t a2 = (w0 >> 2) & 0x3C3C3C3Cu;
            const uint32_t a3 = (w1 >> 2) & 0x3C3C3C3Cu;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                if (nt == 0 || cnt > 8) {
                    const int m = nt * 8 + group;
                    const uint32_t b0 = (m < cnt) ? s_x[m][BK * 8 + tig] : 0u;
                    const uint32_t b1 = (m < cnt) ? s_x[m][BK * 8 + 4 + tig] : 0u;
                    const uint32_t sfb = (m < cnt) ? static_cast<uint32_t>(s_xs[m][BK]) : 0u;
                    mma_e2m1_e4m3_m16n8k32(acc[nt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        };
        do_bk.template operator()<0,  0,  8,  0,  0>();
        do_bk.template operator()<1,  4, 16,  4,  8>();
        do_bk.template operator()<2,  8, 24,  8, 16>();
        do_bk.template operator()<3, 13,  0, 12, 24>();
        if (c4 + 1 < 6) __syncthreads();
    }
    __syncthreads();

    float* s_out = reinterpret_cast<float*>(s_w32);
    const int r_lo = warp * 16 + group;
    const int r_hi = r_lo + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        if (nt == 0 || cnt > 8) {
            const int c0 = nt * 8 + tig * 2;
            const int c1 = c0 + 1;
            if (c0 < cnt) {
                s_out[c0 * 64 + r_lo] = clamped_relu2_f(acc[nt][0], clamp_scale, inv_clamp);
                s_out[c0 * 64 + r_hi] = clamped_relu2_f(acc[nt][2], clamp_scale, inv_clamp);
            }
            if (c1 < cnt) {
                s_out[c1 * 64 + r_lo] = clamped_relu2_f(acc[nt][1], clamp_scale, inv_clamp);
                s_out[c1 * 64 + r_hi] = clamped_relu2_f(acc[nt][3], clamp_scale, inv_clamp);
            }
        }
    }
    __syncthreads();

    const int n_u32 = N / 4;
    const int n_g32 = N / 32;
    const int w_half = warp & 1;
    const int w_tok = warp >> 1;
    for (int m = w_tok; m < cnt; m += 2) {
        const float v = s_out[m * 64 + w_half * 32 + lane];
        const float amax = warp_reduce_max(fabsf(v));
        uint8_t e8m0 = 0;
        float inv_s = 0.0f;
        ue8m0_from_amax(amax, e8m0, inv_s);
        const __nv_fp8_e4m3 q(fminf(fmaxf(v * inv_s, -448.0f), 448.0f));
        const uint32_t b0 = static_cast<uint32_t>(q.__x);
        const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
        const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
        const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
        const int pair = s_pair[m];
        if ((lane & 3) == 0) {
            mid_u32_out[static_cast<size_t>(pair) * n_u32 + (r0_cta / 4) + w_half * 8 + (lane >> 2)] =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
        if (lane == 0) {
            mids_u8_out[static_cast<size_t>(pair) * n_g32 + (r0_cta / 32) + w_half] = e8m0;
        }
    }
}

// Decode/Verify W2 (TILE_M=16, N=768, K=4096, row_stride=2176B = 68 x 32B): 2 warps = 32 rows/CTA (grid.x=24),
// K_TILE=1024 (544B/row = 17 x 32B) loaded with 256-bit v8.u32 ef across all 64 threads + Split-K across grid.z.
extern "C" __global__ __launch_bounds__(64, 4) void mxfp4_native_w2_m16_kernel(
    const uint8_t* const* __restrict__ expert_tab,
    size_t w2_offset,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_w,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    float* __restrict__ y_lat_accum,
    int N,
    int K) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= d_n_tiles[0]) return;

    __shared__ __align__(32) uint32_t s_w32[32][136];  // 17,408 B = 544 u32x8
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_pair[16];
    __shared__ float s_rw[16];

    const int tid = static_cast<int>(threadIdx.x);
    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = static_cast<int>(blockIdx.x) * 32;

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
        s_rw[tid] = sorted_w[start + tid];
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;

    const int k_splits = static_cast<int>(gridDim.z);
    const int ks = static_cast<int>(blockIdx.z);
    const int n_kt = K / 1024;
    const int kt_begin = (n_kt * ks) / k_splits;
    const int kt_end = (n_kt * (ks + 1)) / k_splits;

    const uint8_t* w_base = expert_tab[eid] + w2_offset + static_cast<size_t>(r0_cta) * 2176u;
    const int k_u32 = K / 4;
    const int n_blk = K / 32;

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const uint8_t* w_kt = w_base + static_cast<size_t>(kt) * 544u;
#pragma unroll 1
        for (int idx = tid; idx < 544; idx += 64) {
            const int rr = (idx * 3856) >> 16;  // exact idx / 17 for idx < 544
            const int cc = idx - rr * 17;
            const u32x8* src = reinterpret_cast<const u32x8*>(w_kt + static_cast<size_t>(rr) * 2176u) + cc;
            reinterpret_cast<u32x8*>(s_w32[rr])[cc] = ld_v8_u32_ef(src);
        }
        __syncthreads();

        const uint32_t* r0_base = s_w32[warp * 16 + group];
        const uint32_t* r1_base = s_w32[warp * 16 + group + 8];
        const uint32_t* rsf_base = s_w32[warp * 16 + sfa_row];

        for (int c4 = 0; c4 < 8; ++c4) {
            const int bk0 = kt * 32 + c4 * 4;
            const uint32_t* r0 = r0_base + c4 * 17;
            const uint32_t* r1 = r1_base + c4 * 17;
            const uint32_t* rsf = rsf_base + c4 * 17;
            auto do_bk = [&]<int BK, int W_OFF, int SHF, int SF_W, int SF_SH>() {
                const uint32_t sfa = (rsf[SF_W] >> SF_SH) & 0xFFu;
                const uint32_t w0 = load_u32_shf<SHF>(r0, W_OFF + tig);
                const uint32_t w1 = load_u32_shf<SHF>(r1, W_OFF + tig);
                const uint32_t a0 = (w0 & 0x0F0F0F0Fu) << 2;
                const uint32_t a1 = (w1 & 0x0F0F0F0Fu) << 2;
                const uint32_t a2 = (w0 >> 2) & 0x3C3C3C3Cu;
                const uint32_t a3 = (w1 >> 2) & 0x3C3C3C3Cu;
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    if (nt == 0 || cnt > 8) {
                        const int m = nt * 8 + group;
                        uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                        if (m < cnt) {
                            const int pair = s_pair[m];
                            const uint32_t* xp = x_u32 + static_cast<size_t>(pair) * k_u32 + (bk0 + BK) * 8;
                            b0 = __ldg(xp + tig);
                            b1 = __ldg(xp + 4 + tig);
                            sfb = static_cast<uint32_t>(__ldg(xs_u8 + static_cast<size_t>(pair) * n_blk + (bk0 + BK)));
                        }
                        mma_e2m1_e4m3_m16n8k32(acc[nt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            };
            do_bk.template operator()<0,  0,  8,  0,  0>();
            do_bk.template operator()<1,  4, 16,  4,  8>();
            do_bk.template operator()<2,  8, 24,  8, 16>();
            do_bk.template operator()<3, 13,  0, 12, 24>();
        }
        if (kt + 1 < kt_end) __syncthreads();
    }

    const int r_lo = r0_cta + warp * 16 + group;
    const int r_hi = r_lo + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        if (nt == 0 || cnt > nt * 8) {
            const int c0 = nt * 8 + tig * 2;
            const int c1 = c0 + 1;
            if (c0 < cnt) {
                const size_t t0 = static_cast<size_t>(s_tok[c0]) * N;
                const float w0 = s_rw[c0];
                atomicAdd(&y_lat_accum[t0 + r_lo], acc[nt][0] * w0);
                atomicAdd(&y_lat_accum[t0 + r_hi], acc[nt][2] * w0);
            }
            if (c1 < cnt) {
                const size_t t1 = static_cast<size_t>(s_tok[c1]) * N;
                const float w1 = s_rw[c1];
                atomicAdd(&y_lat_accum[t1 + r_lo], acc[nt][1] * w1);
                atomicAdd(&y_lat_accum[t1 + r_hi], acc[nt][3] * w1);
            }
        }
    }
}

// Prefill W1 (TILE_M=32, N=4096, K=768): 512 rows/CTA (32 passes x 16 rows, grid.x=8), software-pipelined
// v8.u32 ef prefetch into registers overlapping 24 Tensor Core MMAs, fused Clamped-ReLU^2 + 1x32 MXFP8 output.
extern "C" __global__ __launch_bounds__(128, 2) void mxfp4_native_w1_m32_pipe_kernel(
    const uint8_t* const* __restrict__ expert_tab,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    uint32_t* __restrict__ mid_u32_out,
    uint8_t* __restrict__ mids_u8_out,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    constexpr int kRowPasses = 32;  // 512 rows/CTA -> grid.x = 8
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= d_n_tiles[0]) return;

    __shared__ __align__(32) uint32_t s_w32[16 * 102];  // 6,528 B = 204 u32x8
    __shared__ __align__(16) uint32_t s_x[32][192];     // 24,576 B (all 768 K)
    __shared__ uint8_t s_xs[32][24];                    // 768 B
    __shared__ float s_out[32][32];                     // 4,096 B (2 passes = 32 rows -> 1 MXFP8 group)
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_pair[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;

    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = static_cast<int>(blockIdx.x) * (kRowPasses * 16);

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
    }
    __syncthreads();

    const int k_u32 = K / 4;
    const int n_blk = K / 32;
    for (int m = warp; m < cnt; m += 4) {
        const int tok = s_tok[m];
        const uint4* xsrc = reinterpret_cast<const uint4*>(x_u32 + static_cast<size_t>(tok) * k_u32);
        uint4* xdst = reinterpret_cast<uint4*>(s_x[m]);
        xdst[lane] = __ldg(xsrc + lane);
        if (lane < 16) xdst[32 + lane] = __ldg(xsrc + 32 + lane);
        if (lane < 24) s_xs[m][lane] = __ldg(xs_u8 + static_cast<size_t>(tok) * n_blk + lane);
    }

    const uint8_t* w_base = expert_tab[eid] + static_cast<size_t>(r0_cta) * 408u;
    const int my_m = warp * 8 + group;
    const bool warp_active = (warp * 8 < cnt);
    const bool m_valid = (my_m < cnt);
    const int c0 = warp * 8 + tig * 2;
    const int c1 = c0 + 1;
    const int n_u32 = N / 4;
    const int n_g32 = N / 32;

    u32x8 pf0, pf1;
    auto prefetch_pass = [&](int rp) {
        const u32x8* gw = reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rp * 16) * 408u);
        pf0 = ld_v8_u32_ef(gw + tid);
        if (tid + 128 < 204) pf1 = ld_v8_u32_ef(gw + tid + 128);
    };
    auto commit_pass = [&]() {
        u32x8* sw = reinterpret_cast<u32x8*>(s_w32);
        sw[tid] = pf0;
        if (tid + 128 < 204) sw[tid + 128] = pf1;
    };

    prefetch_pass(0);
    commit_pass();
    __syncthreads();

    for (int rp = 0; rp < kRowPasses; ++rp) {
        if (rp + 1 < kRowPasses) prefetch_pass(rp + 1);

        if (warp_active) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint32_t* r0_base = s_w32 + group * 102;
            const uint32_t* r1_base = s_w32 + (group + 8) * 102;
            const uint32_t* rsf_base = s_w32 + sfa_row * 102;
            for (int c4 = 0; c4 < 6; ++c4) {
                const uint32_t* r0 = r0_base + c4 * 17;
                const uint32_t* r1 = r1_base + c4 * 17;
                const uint32_t* rsf = rsf_base + c4 * 17;
                auto do_bk = [&]<int BK, int W_OFF, int SHF, int SF_W, int SF_SH>() {
                    const uint32_t sfa = (rsf[SF_W] >> SF_SH) & 0xFFu;
                    const uint32_t w0 = load_u32_shf<SHF>(r0, W_OFF + tig);
                    const uint32_t w1 = load_u32_shf<SHF>(r1, W_OFF + tig);
                    const uint32_t a0 = (w0 & 0x0F0F0F0Fu) << 2;
                    const uint32_t a1 = (w1 & 0x0F0F0F0Fu) << 2;
                    const uint32_t a2 = (w0 >> 2) & 0x3C3C3C3Cu;
                    const uint32_t a3 = (w1 >> 2) & 0x3C3C3C3Cu;
                    const int xb = (c4 * 4 + BK) * 8;
                    const uint32_t b0 = m_valid ? s_x[my_m][xb + tig] : 0u;
                    const uint32_t b1 = m_valid ? s_x[my_m][xb + 4 + tig] : 0u;
                    const uint32_t sfb = m_valid ? static_cast<uint32_t>(s_xs[my_m][c4 * 4 + BK]) : 0u;
                    mma_e2m1_e4m3_m16n8k32(acc, a0, a1, a2, a3, b0, b1, sfa, sfb);
                };
                do_bk.template operator()<0,  0,  8,  0,  0>();
                do_bk.template operator()<1,  4, 16,  4,  8>();
                do_bk.template operator()<2,  8, 24,  8, 16>();
                do_bk.template operator()<3, 13,  0, 12, 24>();
            }
            const int half = rp & 1;
            if (c0 < cnt) {
                s_out[c0][half * 16 + group] = clamped_relu2_f(acc[0], clamp_scale, inv_clamp);
                s_out[c0][half * 16 + group + 8] = clamped_relu2_f(acc[2], clamp_scale, inv_clamp);
            }
            if (c1 < cnt) {
                s_out[c1][half * 16 + group] = clamped_relu2_f(acc[1], clamp_scale, inv_clamp);
                s_out[c1][half * 16 + group + 8] = clamped_relu2_f(acc[3], clamp_scale, inv_clamp);
            }
        }
        __syncthreads();
        if (rp + 1 < kRowPasses) commit_pass();

        if ((rp & 1) == 1) {
            const int grp32 = rp >> 1;
            for (int m = warp; m < cnt; m += 4) {
                const float v = s_out[m][lane];
                const float amax = warp_reduce_max(fabsf(v));
                uint8_t e8 = 0;
                float inv_s = 0.0f;
                ue8m0_from_amax(amax, e8, inv_s);
                const __nv_fp8_e4m3 q(fminf(fmaxf(v * inv_s, -448.0f), 448.0f));
                const uint32_t b0 = static_cast<uint32_t>(q.__x);
                const uint32_t b1 = __shfl_down_sync(0xFFFFFFFFu, b0, 1);
                const uint32_t b2 = __shfl_down_sync(0xFFFFFFFFu, b0, 2);
                const uint32_t b3 = __shfl_down_sync(0xFFFFFFFFu, b0, 3);
                const int pair = s_pair[m];
                const int g_idx = (r0_cta / 32) + grp32;
                if ((lane & 3) == 0) {
                    mid_u32_out[static_cast<size_t>(pair) * n_u32 + g_idx * 8 + (lane >> 2)] =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                }
                if (lane == 0) mids_u8_out[static_cast<size_t>(pair) * n_g32 + g_idx] = e8;
            }
        }
        if (rp + 1 < kRowPasses) __syncthreads();
    }
}

// Prefill W2 (TILE_M=32, N=768, K=4096): 128 rows/CTA (8 passes x 16 rows, grid.x=6), software-pipelined
// v8.u32 ef prefetch into registers overlapping 32 Tensor Core MMAs, zero spills!
extern "C" __global__ __launch_bounds__(128, 2) void mxfp4_native_w2_m32_pipe_kernel(
    const uint8_t* const* __restrict__ expert_tab,
    size_t w2_offset,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_w,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    float* __restrict__ y_lat_accum,
    int N,
    int K) {
    constexpr int kRowPasses = 8;  // 128 rows/CTA -> grid.x = 6
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= d_n_tiles[0]) return;

    __shared__ __align__(32) uint32_t s_w32[16][136];  // 8,704 B = 272 u32x8
    __shared__ __align__(16) uint32_t s_x[32][256];    // 32,768 B (1024 K x 32 toks)
    __shared__ uint8_t s_xs[32][32];                   // 1,024 B
    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_pair[32];
    __shared__ float s_rw[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;

    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = static_cast<int>(blockIdx.x) * (kRowPasses * 16);

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
        s_rw[tid] = sorted_w[start + tid];
    }
    __syncthreads();

    const uint8_t* w_base = expert_tab[eid] + w2_offset + static_cast<size_t>(r0_cta) * 2176u;
    const int k_u32 = K / 4;
    const int n_blk = K / 32;
    const int n_kt = K / 1024;

    const int my_m = warp * 8 + group;
    const bool warp_active = (warp * 8 < cnt);
    const bool m_valid = (my_m < cnt);
    const int c0 = warp * 8 + tig * 2;
    const int c1 = c0 + 1;
    const bool v0 = (c0 < cnt);
    const bool v1 = (c1 < cnt);
    const size_t t0 = v0 ? static_cast<size_t>(s_tok[c0]) * N : 0u;
    const size_t t1 = v1 ? static_cast<size_t>(s_tok[c1]) * N : 0u;
    const float w0_s = v0 ? s_rw[c0] : 0.0f;
    const float w1_s = v1 ? s_rw[c1] : 0.0f;

    const int rr0 = (tid * 3856) >> 16;
    const int cc0 = tid - rr0 * 17;
    const int i1 = tid + 128;
    const int rr1 = (i1 * 3856) >> 16;
    const int cc1 = i1 - rr1 * 17;
    const int i2 = tid + 256;
    const int rr2 = (i2 < 272) ? ((i2 * 3856) >> 16) : 0;
    const int cc2 = (i2 < 272) ? (i2 - rr2 * 17) : 0;

    for (int kt = 0; kt < n_kt; ++kt) {
        for (int m = warp; m < cnt; m += 4) {
            const int pair = s_pair[m];
            const uint4* xsrc = reinterpret_cast<const uint4*>(x_u32 + static_cast<size_t>(pair) * k_u32 + kt * 256);
            uint4* xdst = reinterpret_cast<uint4*>(s_x[m]);
            xdst[lane] = __ldg(xsrc + lane);
            xdst[32 + lane] = __ldg(xsrc + 32 + lane);
            s_xs[m][lane] = __ldg(xs_u8 + static_cast<size_t>(pair) * n_blk + kt * 32 + lane);
        }

        const uint8_t* w_kt = w_base + static_cast<size_t>(kt) * 544u;
        u32x8 pf0, pf1, pf2;
        auto prefetch_rp = [&](int rp) {
            const uint8_t* w_rp = w_kt + static_cast<size_t>(rp * 16) * 2176u;
            pf0 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_rp + static_cast<size_t>(rr0) * 2176u) + cc0);
            pf1 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_rp + static_cast<size_t>(rr1) * 2176u) + cc1);
            if (i2 < 272) pf2 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_rp + static_cast<size_t>(rr2) * 2176u) + cc2);
        };
        auto commit_rp = [&]() {
            reinterpret_cast<u32x8*>(s_w32[rr0])[cc0] = pf0;
            reinterpret_cast<u32x8*>(s_w32[rr1])[cc1] = pf1;
            if (i2 < 272) reinterpret_cast<u32x8*>(s_w32[rr2])[cc2] = pf2;
        };

        prefetch_rp(0);
        commit_rp();
        __syncthreads();

#pragma unroll 1
        for (int rp = 0; rp < kRowPasses; ++rp) {
            if (rp + 1 < kRowPasses) prefetch_rp(rp + 1);

            if (warp_active) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t* r0_base = s_w32[group];
                const uint32_t* r1_base = s_w32[group + 8];
                const uint32_t* rsf_base = s_w32[sfa_row];
                for (int c4 = 0; c4 < 8; ++c4) {
                    const uint32_t* r0 = r0_base + c4 * 17;
                    const uint32_t* r1 = r1_base + c4 * 17;
                    const uint32_t* rsf = rsf_base + c4 * 17;
                    auto do_bk = [&]<int BK, int W_OFF, int SHF, int SF_W, int SF_SH>() {
                        const uint32_t sfa = (rsf[SF_W] >> SF_SH) & 0xFFu;
                        const uint32_t w0 = load_u32_shf<SHF>(r0, W_OFF + tig);
                        const uint32_t w1 = load_u32_shf<SHF>(r1, W_OFF + tig);
                        const uint32_t a0 = (w0 & 0x0F0F0F0Fu) << 2;
                        const uint32_t a1 = (w1 & 0x0F0F0F0Fu) << 2;
                        const uint32_t a2 = (w0 >> 2) & 0x3C3C3C3Cu;
                        const uint32_t a3 = (w1 >> 2) & 0x3C3C3C3Cu;
                        const int xb = (c4 * 4 + BK) * 8;
                        const uint32_t b0 = m_valid ? s_x[my_m][xb + tig] : 0u;
                        const uint32_t b1 = m_valid ? s_x[my_m][xb + 4 + tig] : 0u;
                        const uint32_t sfb = m_valid ? static_cast<uint32_t>(s_xs[my_m][c4 * 4 + BK]) : 0u;
                        mma_e2m1_e4m3_m16n8k32(acc, a0, a1, a2, a3, b0, b1, sfa, sfb);
                    };
                    do_bk.template operator()<0,  0,  8,  0,  0>();
                    do_bk.template operator()<1,  4, 16,  4,  8>();
                    do_bk.template operator()<2,  8, 24,  8, 16>();
                    do_bk.template operator()<3, 13,  0, 12, 24>();
                }
                const int r_lo = r0_cta + rp * 16 + group;
                const int r_hi = r_lo + 8;
                if (v0) {
                    atomicAdd(&y_lat_accum[t0 + r_lo], acc[0] * w0_s);
                    atomicAdd(&y_lat_accum[t0 + r_hi], acc[2] * w0_s);
                }
                if (v1) {
                    atomicAdd(&y_lat_accum[t1 + r_lo], acc[1] * w1_s);
                    atomicAdd(&y_lat_accum[t1 + r_hi], acc[3] * w1_s);
                }
            }
            __syncthreads();
            if (rp + 1 < kRowPasses) {
                commit_rp();
                __syncthreads();
            }
        }
    }
}

}  // namespace

void launch_mxfp4_grouped_native_pair(
    const uint8_t* const* layer_expert_table,
    size_t w2_offset,
    const int32_t* tile_eid,
    const int32_t* tile_start,
    const int32_t* tile_cnt,
    const int32_t* d_n_tiles,
    const int32_t* sorted_tok,
    const int32_t* sorted_pair,
    const float* sorted_w,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_scratch,
    float* y_lat_accum,
    int num_tokens,
    int top_k,
    int max_tiles,
    int tile_m,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream) {
    if (num_tokens <= 0 || max_tiles <= 0) return;

    // Fast path specialized for NemoChonk geometry (n_lat=768, n_ff=4096).
    if (n_lat != 768 || n_ff != 4096) {
        launch_mxfp4_grouped_w1_mma(
            layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, h_lat, mid_scratch, max_tiles, tile_m, n_lat, n_ff, clamp_scale, stream);
        launch_mxfp4_grouped_w2_mma(
            layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, sorted_w, mid_scratch, y_lat_accum, max_tiles, tile_m, n_lat, n_ff, stream);
        return;
    }

    // Carve FP8 scratch out of existing BF16 `mid_scratch` ([num_tokens * top_k * 4096 * 2] bytes):
    //   [0 .. pairs*4096): mid_u32
    //   [pairs*4096 .. pairs*4224): mids_u8
    //   [aligned_after .. +T*768 + T*24): h_lat_u32 + h_lat_s8
    const size_t pairs = static_cast<size_t>(num_tokens) * static_cast<size_t>(top_k);
    const size_t mid_u32_bytes = pairs * static_cast<size_t>(n_ff);
    const size_t mids_u8_bytes = pairs * static_cast<size_t>(n_ff / 32);
    const size_t hlat_off = ((mid_u32_bytes + mids_u8_bytes) + 255u) & ~static_cast<size_t>(255u);
    const size_t hlat_u32_bytes = static_cast<size_t>(num_tokens) * static_cast<size_t>(n_lat);

    uint8_t* base = reinterpret_cast<uint8_t*>(mid_scratch);
    uint32_t* mid_u32 = reinterpret_cast<uint32_t*>(base);
    uint8_t* mids_u8 = base + mid_u32_bytes;
    uint32_t* hlat_u32 = reinterpret_cast<uint32_t*>(base + hlat_off);
    uint8_t* hlat_s8 = base + hlat_off + hlat_u32_bytes;

    // 1. Dynamic 1x32 MXFP8 quantize h_lat [num_tokens, 768].
    mxfp4_quant_hlat_mxfp8_kernel<<<num_tokens * (n_lat / 128), 32, 0, stream>>>(h_lat, hlat_u32, hlat_s8, n_lat);

    const float inv_clamp = 1.0f / clamp_scale;
    if (tile_m >= kMoePrefillTileM) {
        mxfp4_native_w1_m32_pipe_kernel<<<dim3(8, static_cast<unsigned>(max_tiles), 1), 128, 0, stream>>>(
            layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, hlat_u32, hlat_s8, mid_u32, mids_u8, n_ff, n_lat, clamp_scale, inv_clamp);
        mxfp4_native_w2_m32_pipe_kernel<<<dim3(6, static_cast<unsigned>(max_tiles), 1), 128, 0, stream>>>(
            layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, y_lat_accum, n_lat, n_ff);
    } else {
        mxfp4_native_w1_m16_fused_fp8_kernel<<<dim3(64, static_cast<unsigned>(max_tiles), 1), 128, 0, stream>>>(
            layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, hlat_u32, hlat_s8, mid_u32, mids_u8, n_ff, n_lat, clamp_scale, inv_clamp);
        const int k_splits = (max_tiles <= 160) ? 2 : 1;
        mxfp4_native_w2_m16_kernel<<<dim3(24, static_cast<unsigned>(max_tiles), static_cast<unsigned>(k_splits)), 64, 0, stream>>>(
            layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, y_lat_accum, n_lat, n_ff);
    }
}

}  // namespace basalt::models::nemochonk
