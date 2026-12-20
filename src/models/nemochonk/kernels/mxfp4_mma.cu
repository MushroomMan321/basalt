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

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

template <typename KernelT, typename... Args>
inline void launch_pdl_kernel(KernelT kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

__device__ __forceinline__ void st_global_cs_v4(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ uint32_t mxfp4_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mxfp4_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_e4m3_e2m1_m16n8k32(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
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
    if (x <= 0.0f) return 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp));
    const float c = __bfloat162float(__float2bfloat16(clamp_scale * t));
    return c * c;
#else
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = __bfloat162float(__float2bfloat16(c));
    return c * c;
#endif
}

// Quantize BF16 [T, K] -> u32 E4M3 [T, K/4] + u8 UE8M0 scales [T, K/32] (1 warp per 128 elements).
extern "C" __global__ __launch_bounds__(32) void mxfp4_quant_hlat_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t* __restrict__ x_u32,
    uint8_t* __restrict__ xs_u8,
    int K) {
    pdl_launch_dependents();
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

// Decode/verify W1 (64 rows/CTA, 26 KiB SMEM, 4 warps x 16 rows across full K=768, parallel v8.u32 prefetch + PDL).
// Uses identical full-K accumulation order across M16=false (T <= 8) and M16=true (T = 9..16) for batch-width invariance.
template <bool M16>
__device__ void mxfp4_native_w1_64r_pdl_stage(
    int tile_idx,
    int row_blk,
    int tid,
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
    pdl_launch_dependents();
    if (tile_idx >= d_n_tiles[0]) return;

    __shared__ __align__(32) uint32_t s_w32[64 * 102];  // 26,112 B = 816 u32x8 (reused for float s_out[M][64])
    __shared__ int32_t s_tok[M16 ? 16 : 8];
    __shared__ int32_t s_pair[M16 ? 16 : 8];

    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = row_blk * 64;

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
    }

    // Stream all 816 u32x8 weight vectors in two parallel batches before waiting on upstream h_lat quant.
    const u32x8* gw_v8 = reinterpret_cast<const u32x8*>(expert_tab[eid] + static_cast<size_t>(r0_cta) * 408u);
    u32x8* sw_v8 = reinterpret_cast<u32x8*>(s_w32);
    u32x8 q0 = ld_v8_u32_ef(gw_v8 + tid);
    u32x8 q1 = ld_v8_u32_ef(gw_v8 + tid + 128);
    u32x8 q2 = ld_v8_u32_ef(gw_v8 + tid + 256);
    sw_v8[tid] = q0;
    sw_v8[tid + 128] = q1;
    sw_v8[tid + 256] = q2;
    u32x8 q3 = ld_v8_u32_ef(gw_v8 + tid + 384);
    u32x8 q4 = ld_v8_u32_ef(gw_v8 + tid + 512);
    u32x8 q5 = ld_v8_u32_ef(gw_v8 + tid + 640);
    u32x8 q6{};
    if (tid < 48) q6 = ld_v8_u32_ef(gw_v8 + tid + 768);
    sw_v8[tid + 384] = q3;
    sw_v8[tid + 512] = q4;
    sw_v8[tid + 640] = q5;
    if (tid < 48) sw_v8[tid + 768] = q6;
    pdl_wait();
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_u32 = K / 4;
    const int n_blk = K / 32;
    const uint32_t* w_warp_u32 = s_w32 + warp * 16 * 102;
    const int tok0 = (group < cnt) ? s_tok[group] : 0;
    const int tok1 = (M16 && cnt > 8 && (8 + group) < cnt) ? s_tok[8 + group] : 0;
    const bool has_nt1 = (M16 && cnt > 8);

#pragma unroll 1
    for (int c4 = 0; c4 < 6; ++c4) {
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
            {
                uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                if (group < cnt) {
                    const uint32_t* xp = x_u32 + static_cast<size_t>(tok0) * k_u32 + (c4 * 4 + BK) * 8;
                    b0 = __ldg(xp + tig);
                    b1 = __ldg(xp + 4 + tig);
                    sfb = static_cast<uint32_t>(__ldg(xs_u8 + static_cast<size_t>(tok0) * n_blk + (c4 * 4 + BK)));
                }
                mma_e2m1_e4m3_m16n8k32(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
            if constexpr (M16) {
                if (has_nt1) {
                    uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                    if (8 + group < cnt) {
                        const uint32_t* xp = x_u32 + static_cast<size_t>(tok1) * k_u32 + (c4 * 4 + BK) * 8;
                        b0 = __ldg(xp + tig);
                        b1 = __ldg(xp + 4 + tig);
                        sfb = static_cast<uint32_t>(__ldg(xs_u8 + static_cast<size_t>(tok1) * n_blk + (c4 * 4 + BK)));
                    }
                    mma_e2m1_e4m3_m16n8k32(acc1, a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
            }
        };
        do_bk.template operator()<0,  0,  8,  0,  0>();
        do_bk.template operator()<1,  4, 16,  4,  8>();
        do_bk.template operator()<2,  8, 24,  8, 16>();
        do_bk.template operator()<3, 13,  0, 12, 24>();
    }
    __syncthreads();

    float (*s_out)[64] = reinterpret_cast<float (*)[64]>(s_w32);
    const int r_lo = warp * 16 + group;
    const int r_hi = r_lo + 8;
    const int c0 = tig * 2;
    const int c1 = c0 + 1;
    if (c0 < cnt) {
        s_out[c0][r_lo] = clamped_relu2_f(acc0[0], clamp_scale, inv_clamp);
        s_out[c0][r_hi] = clamped_relu2_f(acc0[2], clamp_scale, inv_clamp);
    }
    if (c1 < cnt) {
        s_out[c1][r_lo] = clamped_relu2_f(acc0[1], clamp_scale, inv_clamp);
        s_out[c1][r_hi] = clamped_relu2_f(acc0[3], clamp_scale, inv_clamp);
    }
    if constexpr (M16) {
        if (has_nt1) {
            if (8 + c0 < cnt) {
                s_out[8 + c0][r_lo] = clamped_relu2_f(acc1[0], clamp_scale, inv_clamp);
                s_out[8 + c0][r_hi] = clamped_relu2_f(acc1[2], clamp_scale, inv_clamp);
            }
            if (8 + c1 < cnt) {
                s_out[8 + c1][r_lo] = clamped_relu2_f(acc1[1], clamp_scale, inv_clamp);
                s_out[8 + c1][r_hi] = clamped_relu2_f(acc1[3], clamp_scale, inv_clamp);
            }
        }
    }
    __syncthreads();

    const int n_u32 = N / 4;
    const int n_g32 = N / 32;
    const int w_half = warp & 1;
    const int w_t0 = warp >> 1;
    for (int m = w_t0; m < cnt; m += 2) {
        const float v = s_out[m][w_half * 32 + lane];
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

extern "C" __global__ __launch_bounds__(128, 3) void mxfp4_native_w1_m8_fused_fp8_kernel(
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
    mxfp4_native_w1_64r_pdl_stage<false>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        expert_tab, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, x_u32, xs_u8, mid_u32_out, mids_u8_out, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128, 3) void mxfp4_native_w1_m16_fused_fp8_kernel(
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
    mxfp4_native_w1_64r_pdl_stage<true>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        expert_tab, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, x_u32, xs_u8, mid_u32_out, mids_u8_out, N, K, clamp_scale, inv_clamp);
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

    const size_t w_row_bytes = static_cast<size_t>(K / 32) * 17u;
    const uint8_t* w_base = expert_tab[eid] + w2_offset + static_cast<size_t>(r0_cta) * w_row_bytes;
    const int k_u32 = K / 4;
    const int n_blk = K / 32;

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const uint8_t* w_kt = w_base + static_cast<size_t>(kt) * 544u;
#pragma unroll 1
        for (int idx = tid; idx < 544; idx += 64) {
            const int rr = (idx * 3856) >> 16;  // exact idx / 17 for idx < 544
            const int cc = idx - rr * 17;
            const u32x8* src = reinterpret_cast<const u32x8*>(w_kt + static_cast<size_t>(rr) * w_row_bytes) + cc;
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

// Decode/Verify W2 linear-burst variant (T <= 8, cnt <= 8, N=768, K=4096 for TP=1 or K=2048 for TP=2):
// Streams 16 rows/CTA via 256-bit v8.u32 L1::no_allocate.L2::evict_first in 17.4 KiB K-halves (4 CTAs/SM for K=4096),
// with WARPS warps splitting each K-tile and swapped grid (max_tiles, 48) across all experts.
template <int K_VAL, int WARPS>
__device__ void mxfp4_native_w2_m16_linear_stage(
    int tile_idx,
    int row_tile,
    int tid,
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
    int N) {
    if (tile_idx >= d_n_tiles[0]) return;

    constexpr int kThreads = WARPS * 32;
    constexpr int kRowBytes = (K_VAL / 32) * 17;
    constexpr int kHalfCount = (K_VAL == 4096) ? 2 : 1;
    constexpr int kTileK = K_VAL / kHalfCount;
    constexpr int kTileRowBytes = (kTileK / 32) * 17;  // 1088 B = 34 u32x8 for both K=4096/2 and K=2048
    constexpr int kTileRowU32 = kTileRowBytes / 4;     // 272 u32
    constexpr int kTileU32x8 = (16 * kTileRowU32) / 8; // 544 u32x8
    constexpr int kWarpC4 = kTileK / (WARPS * 128);
    constexpr int kWarpU32 = kWarpC4 * 17;
    constexpr int kWarpBlocks = kWarpC4 * 4;

    __shared__ __align__(32) uint32_t s_w32[16][kTileRowU32];  // 17,408 B (reused for s_red[WARPS][16][8])
    __shared__ int32_t s_tok[8];
    __shared__ int32_t s_pair[8];
    __shared__ float s_rw[8];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = row_tile * 16;

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
        s_rw[tid] = sorted_w[start + tid];
    }

    const uint8_t* w_base =
        expert_tab[eid] + w2_offset + static_cast<size_t>(r0_cta) * static_cast<size_t>(kRowBytes);
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int k_u32 = K_VAL / 4;
    const int n_blk = K_VAL / 32;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int half = 0; half < kHalfCount; ++half) {
        if constexpr (kHalfCount == 1) {
            const u32x8* gw = reinterpret_cast<const u32x8*>(w_base);
            u32x8* sw = reinterpret_cast<u32x8*>(s_w32);
#pragma unroll 1
            for (int i = tid; i < kTileU32x8; i += kThreads) {
                sw[i] = ld_v8_u32_ef(gw + i);
            }
        } else {
            const uint8_t* wh = w_base + static_cast<size_t>(half) * static_cast<size_t>(kTileRowBytes);
#pragma unroll 1
            for (int idx = tid; idx < kTileU32x8; idx += kThreads) {
                const int rr = (idx * 1928) >> 16;  // exact idx / 34 for idx < 544
                const int cc = idx - rr * 34;
                const u32x8* src =
                    reinterpret_cast<const u32x8*>(wh + static_cast<size_t>(rr) * static_cast<size_t>(kRowBytes)) + cc;
                reinterpret_cast<u32x8*>(s_w32[rr])[cc] = ld_v8_u32_ef(src);
            }
        }
        __syncthreads();

        const int pair = (group < cnt) ? s_pair[group] : 0;
        const int bk_warp = half * (kTileK / 32) + warp * kWarpBlocks;
        const uint32_t* r0_base = s_w32[group] + warp * kWarpU32;
        const uint32_t* r1_base = s_w32[group + 8] + warp * kWarpU32;
        const uint32_t* rsf_base = s_w32[sfa_row] + warp * kWarpU32;

        for (int c4 = 0; c4 < kWarpC4; ++c4) {
            const int bk0 = bk_warp + c4 * 4;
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
                uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                if (group < cnt) {
                    const uint32_t* xp = x_u32 + static_cast<size_t>(pair) * k_u32 + (bk0 + BK) * 8;
                    b0 = __ldg(xp + tig);
                    b1 = __ldg(xp + 4 + tig);
                    sfb = static_cast<uint32_t>(__ldg(xs_u8 + static_cast<size_t>(pair) * n_blk + (bk0 + BK)));
                }
                mma_e2m1_e4m3_m16n8k32(acc, a0, a1, a2, a3, b0, b1, sfa, sfb);
            };
            do_bk.template operator()<0,  0,  8,  0,  0>();
            do_bk.template operator()<1,  4, 16,  4,  8>();
            do_bk.template operator()<2,  8, 24,  8, 16>();
            do_bk.template operator()<3, 13,  0, 12, 24>();
        }
        __syncthreads();
    }

    float (*s_red)[16][8] = reinterpret_cast<float (*)[16][8]>(s_w32);
    const int c0 = tig * 2;
    const int c1 = c0 + 1;
    s_red[warp][group][c0] = acc[0];
    s_red[warp][group][c1] = acc[1];
    s_red[warp][group + 8][c0] = acc[2];
    s_red[warp][group + 8][c1] = acc[3];
    __syncthreads();

    if (tid < 16 * cnt) {
        const int r = tid / cnt;
        const int c = tid % cnt;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += s_red[w][r][c];
        atomicAdd(&y_lat_accum[static_cast<size_t>(s_tok[c]) * N + r0_cta + r], sum * s_rw[c]);
    }
}

// Batched decode/verify W2 linear-burst variant (T = 9..32, cnt <= 16, N=768, K=4096 for TP=1 or K=2048 for TP=2):
// Reuses the 256-bit contiguous v8.u32 L2::evict_first burst + 8-warp K-split and adds a fast-gated 2nd n=8 MMA tile
// only when cnt > 8 (zero extra MMA cost on the >95% of tiles with cnt <= 8).
template <int K_VAL, bool DET = false>
__device__ void mxfp4_native_w2_m16_linear_t16_stage(
    int tile_idx,
    int row_tile,
    int tid,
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
    int N) {
    if (tile_idx >= d_n_tiles[0]) return;

    constexpr int kRowBytes = (K_VAL / 32) * 17;
    constexpr int kRowU32 = kRowBytes / 4;
    constexpr int kTotalU32x8 = (16 * kRowU32) / 8;
    constexpr int kWarpC4 = K_VAL / 1024;
    constexpr int kWarpU32 = kWarpC4 * 17;
    constexpr int kWarpBlocks = kWarpC4 * 4;

    __shared__ __align__(32) uint32_t s_w32[16 * kRowU32];  // reused for s_red[8][16][16] (8 KB)
    __shared__ int32_t s_tok[16];
    __shared__ int32_t s_pair[16];
    __shared__ float s_rw[16];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = row_tile * 16;

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
        s_rw[tid] = sorted_w[start + tid];
    }

    const u32x8* gw = reinterpret_cast<const u32x8*>(
        expert_tab[eid] + w2_offset + static_cast<size_t>(r0_cta) * static_cast<size_t>(kRowBytes));
    u32x8* sw = reinterpret_cast<u32x8*>(s_w32);
#pragma unroll 1
    for (int i = tid; i < kTotalU32x8; i += 256) {
        sw[i] = ld_v8_u32_ef(gw + i);
    }
    __syncthreads();

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int k_u32 = K_VAL / 4;
    const int n_blk = K_VAL / 32;
    const int bk_warp = warp * kWarpBlocks;
    const uint32_t* r0_base = s_w32 + group * kRowU32 + warp * kWarpU32;
    const uint32_t* r1_base = s_w32 + (group + 8) * kRowU32 + warp * kWarpU32;
    const uint32_t* rsf_base = s_w32 + sfa_row * kRowU32 + warp * kWarpU32;
    const bool has_nt1 = (cnt > 8);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c4 = 0; c4 < kWarpC4; ++c4) {
        const int bk0 = bk_warp + c4 * 4;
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
            {
                uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                if (group < cnt) {
                    const int pair = s_pair[group];
                    const uint32_t* xp = x_u32 + static_cast<size_t>(pair) * k_u32 + (bk0 + BK) * 8;
                    b0 = __ldg(xp + tig);
                    b1 = __ldg(xp + 4 + tig);
                    sfb = static_cast<uint32_t>(__ldg(xs_u8 + static_cast<size_t>(pair) * n_blk + (bk0 + BK)));
                }
                mma_e2m1_e4m3_m16n8k32(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
            if (has_nt1) {
                uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                if (8 + group < cnt) {
                    const int pair = s_pair[8 + group];
                    const uint32_t* xp = x_u32 + static_cast<size_t>(pair) * k_u32 + (bk0 + BK) * 8;
                    b0 = __ldg(xp + tig);
                    b1 = __ldg(xp + 4 + tig);
                    sfb = static_cast<uint32_t>(__ldg(xs_u8 + static_cast<size_t>(pair) * n_blk + (bk0 + BK)));
                }
                mma_e2m1_e4m3_m16n8k32(acc1, a0, a1, a2, a3, b0, b1, sfa, sfb);
            }
        };
        do_bk.template operator()<0,  0,  8,  0,  0>();
        do_bk.template operator()<1,  4, 16,  4,  8>();
        do_bk.template operator()<2,  8, 24,  8, 16>();
        do_bk.template operator()<3, 13,  0, 12, 24>();
    }
    __syncthreads();

    float (*s_red)[16][16] = reinterpret_cast<float (*)[16][16]>(s_w32);
    const int c0 = tig * 2;
    const int c1 = c0 + 1;
    s_red[warp][group][c0] = acc0[0];
    s_red[warp][group][c1] = acc0[1];
    s_red[warp][group + 8][c0] = acc0[2];
    s_red[warp][group + 8][c1] = acc0[3];
    if (has_nt1) {
        s_red[warp][group][8 + c0] = acc1[0];
        s_red[warp][group][8 + c1] = acc1[1];
        s_red[warp][group + 8][8 + c0] = acc1[2];
        s_red[warp][group + 8][8 + c1] = acc1[3];
    }
    __syncthreads();

    if (tid < 16 * cnt) {
        const int r = tid / cnt;
        const int c = tid % cnt;
        const float sum = s_red[0][r][c] + s_red[1][r][c] + s_red[2][r][c] + s_red[3][r][c]
                        + s_red[4][r][c] + s_red[5][r][c] + s_red[6][r][c] + s_red[7][r][c];
        if constexpr (DET) {
            y_lat_accum[static_cast<size_t>(s_pair[c]) * N + r0_cta + r] = sum * s_rw[c];
        } else {
            atomicAdd(&y_lat_accum[static_cast<size_t>(s_tok[c]) * N + r0_cta + r], sum * s_rw[c]);
        }
    }
}

// Unified 2-half K=2048 W2 (K=4096, 17.4 KiB SMEM, 5 CTAs/SM for both T<=8 and T=9..16) with PDL prefetch.
// Half 0 prefetches weights before pdl_wait; half 1 issues initial global loads before the inter-half barrier.
// Identical 4-warp 2-half K-split reduction order across M16=false and M16=true preserves batch-width invariance.
template <bool M16, bool DET>
__device__ void mxfp4_native_w2_2half_pdl_stage(
    int tile_idx,
    int row_tile,
    int tid,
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
    float* __restrict__ out_buf,
    int N) {
    pdl_launch_dependents();
    if (tile_idx >= d_n_tiles[0]) return;

    __shared__ __align__(32) uint32_t s_w32[16][272];  // 17,408 B = 544 u32x8 (reused for s_red[4][16][M])
    __shared__ int32_t s_tok[M16 ? 16 : 8];
    __shared__ int32_t s_pair[M16 ? 16 : 8];
    __shared__ float s_rw[M16 ? 16 : 8];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = row_tile * 16;

    if (tid < cnt) {
        if constexpr (!DET) s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
        s_rw[tid] = sorted_w[start + tid];
    }

    const uint8_t* w_base = expert_tab[eid] + w2_offset + static_cast<size_t>(r0_cta) * 2176u;
    const int rr0 = (tid * 1928) >> 16;
    const int cc0 = tid - rr0 * 34;
    const int i1 = tid + 128;
    const int rr1 = (i1 * 1928) >> 16;
    const int cc1 = i1 - rr1 * 34;
    const int i2 = tid + 256;
    const int rr2 = (i2 * 1928) >> 16;
    const int cc2 = i2 - rr2 * 34;
    const int i3 = tid + 384;
    const int rr3 = (i3 * 1928) >> 16;
    const int cc3 = i3 - rr3 * 34;
    const int i4 = tid + 512;
    const int rr4 = (i4 < 544) ? ((i4 * 1928) >> 16) : 0;
    const int cc4 = (i4 < 544) ? (i4 - rr4 * 34) : 0;

    auto load_half0 = [&]() {
        u32x8 p0 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr0) * 2176u) + cc0);
        u32x8 p1 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr1) * 2176u) + cc1);
        reinterpret_cast<u32x8*>(s_w32[rr0])[cc0] = p0;
        reinterpret_cast<u32x8*>(s_w32[rr1])[cc1] = p1;
        u32x8 p2 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr2) * 2176u) + cc2);
        u32x8 p3 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr3) * 2176u) + cc3);
        u32x8 p4{};
        if (i4 < 544) p4 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr4) * 2176u) + cc4);
        reinterpret_cast<u32x8*>(s_w32[rr2])[cc2] = p2;
        reinterpret_cast<u32x8*>(s_w32[rr3])[cc3] = p3;
        if (i4 < 544) reinterpret_cast<u32x8*>(s_w32[rr4])[cc4] = p4;
    };

    load_half0();
    pdl_wait();
    __syncthreads();

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int pair0 = (group < cnt) ? s_pair[group] : 0;
    const int pair1 = (M16 && cnt > 8 && (8 + group) < cnt) ? s_pair[8 + group] : 0;
    const bool has_nt1 = (M16 && cnt > 8);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto run_half_mma = [&](int half) {
        const int bk_warp = half * 64 + warp * 16;
        const uint32_t* r0_base = s_w32[group] + warp * 68;
        const uint32_t* r1_base = s_w32[group + 8] + warp * 68;
        const uint32_t* rsf_base = s_w32[sfa_row] + warp * 68;
        for (int c4 = 0; c4 < 4; ++c4) {
            const int bk0 = bk_warp + c4 * 4;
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
                {
                    uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                    if (group < cnt) {
                        const uint32_t* xp = x_u32 + static_cast<size_t>(pair0) * 1024 + (bk0 + BK) * 8;
                        b0 = __ldg(xp + tig);
                        b1 = __ldg(xp + 4 + tig);
                        sfb = static_cast<uint32_t>(__ldg(xs_u8 + static_cast<size_t>(pair0) * 128 + (bk0 + BK)));
                    }
                    mma_e2m1_e4m3_m16n8k32(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
                if constexpr (M16) {
                    if (has_nt1) {
                        uint32_t b0 = 0u, b1 = 0u, sfb = 0u;
                        if (8 + group < cnt) {
                            const uint32_t* xp = x_u32 + static_cast<size_t>(pair1) * 1024 + (bk0 + BK) * 8;
                            b0 = __ldg(xp + tig);
                            b1 = __ldg(xp + 4 + tig);
                            sfb = static_cast<uint32_t>(__ldg(xs_u8 + static_cast<size_t>(pair1) * 128 + (bk0 + BK)));
                        }
                        mma_e2m1_e4m3_m16n8k32(acc1, a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            };
            do_bk.template operator()<0,  0,  8,  0,  0>();
            do_bk.template operator()<1,  4, 16,  4,  8>();
            do_bk.template operator()<2,  8, 24,  8, 16>();
            do_bk.template operator()<3, 13,  0, 12, 24>();
        }
    };

    run_half_mma(0);
    // Prefetch first two half-1 weight vectors into registers while slower warps reach the barrier.
    const uint8_t* wh1 = w_base + 1088u;
    u32x8 h1_p0 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(wh1 + static_cast<size_t>(rr0) * 2176u) + cc0);
    u32x8 h1_p1 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(wh1 + static_cast<size_t>(rr1) * 2176u) + cc1);
    __syncthreads();
    reinterpret_cast<u32x8*>(s_w32[rr0])[cc0] = h1_p0;
    reinterpret_cast<u32x8*>(s_w32[rr1])[cc1] = h1_p1;
    u32x8 h1_p2 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(wh1 + static_cast<size_t>(rr2) * 2176u) + cc2);
    u32x8 h1_p3 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(wh1 + static_cast<size_t>(rr3) * 2176u) + cc3);
    u32x8 h1_p4{};
    if (i4 < 544) h1_p4 = ld_v8_u32_ef(reinterpret_cast<const u32x8*>(wh1 + static_cast<size_t>(rr4) * 2176u) + cc4);
    reinterpret_cast<u32x8*>(s_w32[rr2])[cc2] = h1_p2;
    reinterpret_cast<u32x8*>(s_w32[rr3])[cc3] = h1_p3;
    if (i4 < 544) reinterpret_cast<u32x8*>(s_w32[rr4])[cc4] = h1_p4;
    __syncthreads();

    run_half_mma(1);
    __syncthreads();

    float (*s_red)[16][M16 ? 16 : 8] = reinterpret_cast<float (*)[16][M16 ? 16 : 8]>(s_w32);
    const int c0 = tig * 2;
    const int c1 = c0 + 1;
    s_red[warp][group][c0] = acc0[0];
    s_red[warp][group][c1] = acc0[1];
    s_red[warp][group + 8][c0] = acc0[2];
    s_red[warp][group + 8][c1] = acc0[3];
    if constexpr (M16) {
        if (has_nt1) {
            s_red[warp][group][8 + c0] = acc1[0];
            s_red[warp][group][8 + c1] = acc1[1];
            s_red[warp][group + 8][8 + c0] = acc1[2];
            s_red[warp][group + 8][8 + c1] = acc1[3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * cnt; idx += 128) {
        const int r = idx & 15;
        const int c = idx >> 4;
        const float sum = s_red[0][r][c] + s_red[1][r][c] + s_red[2][r][c] + s_red[3][r][c];
        if constexpr (DET) {
            out_buf[static_cast<size_t>(s_pair[c]) * N + r0_cta + r] = sum * s_rw[c];
        } else {
            atomicAdd(&out_buf[static_cast<size_t>(s_tok[c]) * N + r0_cta + r], sum * s_rw[c]);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 5) void mxfp4_native_w2_m16_linear_det_kernel(
    const uint8_t* const* __restrict__ expert_tab,
    size_t w2_offset,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_w,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    float* __restrict__ partial_pairs,
    int N) {
    mxfp4_native_w2_2half_pdl_stage<false, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
        nullptr, sorted_pair, sorted_w, x_u32, xs_u8, partial_pairs, N);
}

extern "C" __global__ __launch_bounds__(192) void mxfp4_reduce_pairs_det_kernel(
    const float* __restrict__ partial_pairs,
    float* __restrict__ y_lat_accum,
    int top_k,
    int N) {
    pdl_wait();
    const int tok = static_cast<int>(blockIdx.x);
    const int d4 = static_cast<int>(threadIdx.x);
    if (d4 * 4 >= N) return;
    const float4* base = reinterpret_cast<const float4*>(partial_pairs + static_cast<size_t>(tok) * top_k * N);
    const int n4 = N >> 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float4 v = base[static_cast<size_t>(k) * n4 + d4];
        s0 += v.x;
        s1 += v.y;
        s2 += v.z;
        s3 += v.w;
    }
    reinterpret_cast<float4*>(y_lat_accum + static_cast<size_t>(tok) * N)[d4] = make_float4(s0, s1, s2, s3);
}

extern "C" __global__ __launch_bounds__(128, 5) void mxfp4_native_w2_m16_linear_kernel(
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
    int N) {
    mxfp4_native_w2_2half_pdl_stage<false, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, sorted_w, x_u32, xs_u8, y_lat_accum, N);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_native_w2_m16_linear_k2048_kernel(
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
    int N) {
    mxfp4_native_w2_m16_linear_stage<2048, 8>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, sorted_w, x_u32, xs_u8, y_lat_accum, N);
}

extern "C" __global__ __launch_bounds__(128, 5) void mxfp4_native_w2_m16_linear_t16_kernel(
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
    int N) {
    mxfp4_native_w2_2half_pdl_stage<true, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, sorted_w, x_u32, xs_u8, y_lat_accum, N);
}

extern "C" __global__ __launch_bounds__(128, 5) void mxfp4_native_w2_m16_linear_t16_det_kernel(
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
    float* __restrict__ partial_pairs,
    int N) {
    mxfp4_native_w2_2half_pdl_stage<true, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, sorted_w, x_u32, xs_u8, partial_pairs, N);
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_native_w2_m16_linear_t16_k2048_kernel(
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
    int N) {
    mxfp4_native_w2_m16_linear_t16_stage<2048>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, sorted_w, x_u32, xs_u8, y_lat_accum, N);
}

__device__ __forceinline__ void emit_tok_reg_mxfp8(
    float a0, float a1, float a2, float a3,
    float clamp_scale, float inv_clamp,
    int group, int pos, int g_idx, int n_u32, int n_g32, bool valid,
    uint32_t* __restrict__ mid_u32_out, uint8_t* __restrict__ mids_u8_out) {
    const float v0 = clamped_relu2_f(a0, clamp_scale, inv_clamp);
    const float v1 = clamped_relu2_f(a1, clamp_scale, inv_clamp);
    const float v2 = clamped_relu2_f(a2, clamp_scale, inv_clamp);
    const float v3 = clamped_relu2_f(a3, clamp_scale, inv_clamp);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    uint8_t e8 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8, inv_s);
    const uint32_t q0 = static_cast<uint32_t>(__nv_fp8_e4m3(fminf(fmaxf(v0 * inv_s, -448.0f), 448.0f)).__x);
    const uint32_t q1 = static_cast<uint32_t>(__nv_fp8_e4m3(fminf(fmaxf(v1 * inv_s, -448.0f), 448.0f)).__x);
    const uint32_t q2 = static_cast<uint32_t>(__nv_fp8_e4m3(fminf(fmaxf(v2 * inv_s, -448.0f), 448.0f)).__x);
    const uint32_t q3 = static_cast<uint32_t>(__nv_fp8_e4m3(fminf(fmaxf(v3 * inv_s, -448.0f), 448.0f)).__x);
    auto pack4 = [](uint32_t q) -> uint32_t {
        return q | (__shfl_down_sync(0xFFFFFFFFu, q, 4) << 8)
                 | (__shfl_down_sync(0xFFFFFFFFu, q, 8) << 16)
                 | (__shfl_down_sync(0xFFFFFFFFu, q, 12) << 24);
    };
    const uint32_t w0 = pack4(q0);
    const uint32_t w1 = pack4(q1);
    const uint32_t w2 = pack4(q2);
    const uint32_t w3 = pack4(q3);
    const uint32_t w0h = __shfl_xor_sync(0xFFFFFFFFu, w0, 16);
    const uint32_t w1h = __shfl_xor_sync(0xFFFFFFFFu, w1, 16);
    const uint32_t w2h = __shfl_xor_sync(0xFFFFFFFFu, w2, 16);
    const uint32_t w3h = __shfl_xor_sync(0xFFFFFFFFu, w3, 16);
    if (valid && group == 0) {
        uint32_t* dst = mid_u32_out + static_cast<size_t>(pos) * n_u32 + g_idx * 8;
        *reinterpret_cast<uint4*>(dst + 0) = make_uint4(w0, w0h, w1, w1h);
        *reinterpret_cast<uint4*>(dst + 4) = make_uint4(w2, w2h, w3, w3h);
        mids_u8_out[static_cast<size_t>(pos) * n_g32 + g_idx] = e8;
    }
}

// Tile-balanced prefill W1 (TILE_M <= 128, 64 rows/CTA, 2x4 warps, NT=4, zero-SMEM register MXFP8 epilogue).
__device__ void mxfp4_native_w1_tile128_regepi_stage(
    int tile_idx,
    int row_tile,
    int tid,
    const uint8_t* const* __restrict__ expert_tab,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    uint32_t* __restrict__ mid_u32_out,
    uint8_t* __restrict__ mids_u8_out,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    if (tile_idx >= d_n_tiles[0]) return;
    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    if (cnt <= 0) return;

    __shared__ __align__(32) uint32_t s_w32[64 * 102];  // 26,112 B = 816 u32x8
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int w_n = warp >> 2;
    const int w_m = warp & 3;
    const int r0_cta = row_tile * 64;

    const u32x8* gw = reinterpret_cast<const u32x8*>(expert_tab[eid] + static_cast<size_t>(r0_cta) * 408u);
    u32x8* sw = reinterpret_cast<u32x8*>(s_w32);
#pragma unroll
    for (int i = tid; i < 816; i += 256) {
        sw[i] = ld_v8_u32_ef(gw + i);
    }
    __syncthreads();

    const int w_m0 = w_m * 32;
    if (w_m0 >= cnt) return;

    const int k_u32 = K / 4;
    const int n_blk = K / 32;
    const int n_u32 = N / 4;
    const int n_g32 = N / 32;
    const uint32_t* r0_lo = s_w32 + (w_n * 32 + group) * 102;
    const uint32_t* r1_lo = s_w32 + (w_n * 32 + group + 8) * 102;
    const uint32_t* rsf_lo = s_w32 + (w_n * 32 + sfa_row) * 102;
    const uint32_t* r0_hi = s_w32 + (w_n * 32 + 16 + group) * 102;
    const uint32_t* r1_hi = s_w32 + (w_n * 32 + 24 + group) * 102;
    const uint32_t* rsf_hi = s_w32 + (w_n * 32 + 16 + sfa_row) * 102;
    const int g_idx = (r0_cta / 32) + w_n;

    float acc0[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                        {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc1[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                        {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    bool ok[4];
    size_t tk[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int mi = w_m0 + nt * 8 + group;
        ok[nt] = (mi < cnt);
        tk[nt] = ok[nt] ? static_cast<size_t>(__ldg(sorted_tok + start + mi)) : 0u;
    }

    for (int c4 = 0; c4 < 6; ++c4) {
        const int c17 = c4 * 17;
        auto do_bk = [&]<int BK, int W_OFF, int SHF, int SF_W, int SF_SH>() {
            const int blk = c4 * 4 + BK;
            const int xb = blk * 8;
            uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (ok[nt]) {
                    const uint32_t* xp = x_u32 + tk[nt] * k_u32 + xb;
                    b0[nt] = __ldg(xp + tig);
                    b1[nt] = __ldg(xp + 4 + tig);
                    sfb[nt] = static_cast<uint32_t>(__ldg(xs_u8 + tk[nt] * n_blk + blk));
                } else {
                    b0[nt] = 0u;
                    b1[nt] = 0u;
                    sfb[nt] = 0u;
                }
            }
            {
                const uint32_t sfa = (rsf_lo[c17 + SF_W] >> SF_SH) & 0xFFu;
                const uint32_t w0 = load_u32_shf<SHF>(r0_lo + c17, W_OFF + tig);
                const uint32_t w1 = load_u32_shf<SHF>(r1_lo + c17, W_OFF + tig);
                const uint32_t a0 = (w0 & 0x0F0F0F0Fu) << 2;
                const uint32_t a1 = (w1 & 0x0F0F0F0Fu) << 2;
                const uint32_t a2 = (w0 >> 2) & 0x3C3C3C3Cu;
                const uint32_t a3 = (w1 >> 2) & 0x3C3C3C3Cu;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (w_m0 + nt * 8 < cnt) {
                        mma_e2m1_e4m3_m16n8k32(acc0[nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
                    }
                }
            }
            {
                const uint32_t sfa = (rsf_hi[c17 + SF_W] >> SF_SH) & 0xFFu;
                const uint32_t w0 = load_u32_shf<SHF>(r0_hi + c17, W_OFF + tig);
                const uint32_t w1 = load_u32_shf<SHF>(r1_hi + c17, W_OFF + tig);
                const uint32_t a0 = (w0 & 0x0F0F0F0Fu) << 2;
                const uint32_t a1 = (w1 & 0x0F0F0F0Fu) << 2;
                const uint32_t a2 = (w0 >> 2) & 0x3C3C3C3Cu;
                const uint32_t a3 = (w1 >> 2) & 0x3C3C3C3Cu;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    if (w_m0 + nt * 8 < cnt) {
                        mma_e2m1_e4m3_m16n8k32(acc1[nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
                    }
                }
            }
        };
        do_bk.template operator()<0,  0,  8,  0,  0>();
        do_bk.template operator()<1,  4, 16,  4,  8>();
        do_bk.template operator()<2,  8, 24,  8, 16>();
        do_bk.template operator()<3, 13,  0, 12, 24>();
    }

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (w_m0 + nt * 8 < cnt) {
            const int c0 = w_m0 + nt * 8 + tig * 2;
            const int c1 = c0 + 1;
            emit_tok_reg_mxfp8(acc0[nt][0], acc0[nt][2], acc1[nt][0], acc1[nt][2],
                               clamp_scale, inv_clamp, group, start + c0, g_idx, n_u32, n_g32, (c0 < cnt),
                               mid_u32_out, mids_u8_out);
            emit_tok_reg_mxfp8(acc0[nt][1], acc0[nt][3], acc1[nt][1], acc1[nt][3],
                               clamp_scale, inv_clamp, group, start + c1, g_idx, n_u32, n_g32, (c1 < cnt),
                               mid_u32_out, mids_u8_out);
        }
    }
}

// Prefill W2 (TILE_M=64, K_TILE=512, GRID_X=3 -> 256 rows/CTA, 38.6 KB SMEM -> 2 CTAs/SM).
// When DET=true, accumulates sequentially across kt=0..n_kt-1 into disjoint partial_pairs[sorted_pair*N+r]
// (zero atomicAdd, zero cudaMemsetAsync, deterministic across all runtimes).
template <bool DET = false>
__device__ void mxfp4_native_w2_m64_k512_stage(
    int row_tile,
    int tile_idx,
    int tid,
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
    constexpr int kRowPasses = 16;  // 256 rows/CTA -> grid.x = 3 for N=768
    if (tile_idx >= d_n_tiles[0]) return;

    __shared__ __align__(32) uint32_t s_w32[16][68];   // 4,352 B = 272 uint4
    __shared__ __align__(16) uint32_t s_x[64][128];    // 32,768 B (512 K x 64 toks)
    __shared__ uint8_t s_xs[64][16];                   // 1,024 B
    __shared__ int32_t s_tok[64];
    __shared__ int32_t s_pair[64];
    __shared__ float s_rw[64];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;

    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const int r0_cta = row_tile * (kRowPasses * 16);

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
        s_rw[tid] = sorted_w[start + tid];
    }
    __syncthreads();

    const size_t w_row_bytes = static_cast<size_t>(K / 32) * 17u;
    const uint8_t* w_base = expert_tab[eid] + w2_offset + static_cast<size_t>(r0_cta) * w_row_bytes;
    const int k_u32 = K / 4;
    const int n_blk = K / 32;
    const int n_kt = K / 512;

    const int w_m0 = warp * 16;
    const bool warp_active = (w_m0 < cnt);
    const bool has_nt1 = (w_m0 + 8 < cnt);
    const int m0 = w_m0 + group;
    const int m1 = w_m0 + 8 + group;
    const bool ok0 = (m0 < cnt);
    const bool ok1 = (m1 < cnt);
    const int c00 = w_m0 + tig * 2;
    const int c01 = c00 + 1;
    const int c10 = w_m0 + 8 + tig * 2;
    const int c11 = c10 + 1;
    const bool v00 = (c00 < cnt);
    const bool v01 = (c01 < cnt);
    const bool v10 = (c10 < cnt);
    const bool v11 = (c11 < cnt);
    const size_t t00 = v00 ? static_cast<size_t>(DET ? s_pair[c00] : s_tok[c00]) * N : 0u;
    const size_t t01 = v01 ? static_cast<size_t>(DET ? s_pair[c01] : s_tok[c01]) * N : 0u;
    const size_t t10 = v10 ? static_cast<size_t>(DET ? s_pair[c10] : s_tok[c10]) * N : 0u;
    const size_t t11 = v11 ? static_cast<size_t>(DET ? s_pair[c11] : s_tok[c11]) * N : 0u;
    const float w00 = v00 ? s_rw[c00] : 0.0f;
    const float w01 = v01 ? s_rw[c01] : 0.0f;
    const float w10 = v10 ? s_rw[c10] : 0.0f;
    const float w11 = v11 ? s_rw[c11] : 0.0f;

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
            const size_t pos = static_cast<size_t>(start + m);
            const uint4* xsrc = reinterpret_cast<const uint4*>(x_u32 + pos * k_u32 + kt * 128);
            reinterpret_cast<uint4*>(s_x[m])[lane] = __ldg(xsrc + lane);
            if (lane < 16) s_xs[m][lane] = __ldg(xs_u8 + pos * n_blk + kt * 16 + lane);
        }

        const uint8_t* w_kt = w_base + static_cast<size_t>(kt) * 272u;
        uint4 pf0, pf1, pf2;
        auto prefetch_rp = [&](int rp) {
            const uint8_t* w_rp = w_kt + static_cast<size_t>(rp * 16) * w_row_bytes;
            pf0 = __ldcs(reinterpret_cast<const uint4*>(w_rp + static_cast<size_t>(rr0) * w_row_bytes) + cc0);
            pf1 = __ldcs(reinterpret_cast<const uint4*>(w_rp + static_cast<size_t>(rr1) * w_row_bytes) + cc1);
            if (i2 < 272) pf2 = __ldcs(reinterpret_cast<const uint4*>(w_rp + static_cast<size_t>(rr2) * w_row_bytes) + cc2);
        };
        auto commit_rp = [&]() {
            reinterpret_cast<uint4*>(s_w32[rr0])[cc0] = pf0;
            reinterpret_cast<uint4*>(s_w32[rr1])[cc1] = pf1;
            if (i2 < 272) reinterpret_cast<uint4*>(s_w32[rr2])[cc2] = pf2;
        };

        prefetch_rp(0);
        commit_rp();
        __syncthreads();

#pragma unroll 1
        for (int rp = 0; rp < kRowPasses; ++rp) {
            if (rp + 1 < kRowPasses) prefetch_rp(rp + 1);

            if (warp_active) {
                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const uint32_t* r0_base = s_w32[group];
                const uint32_t* r1_base = s_w32[group + 8];
                const uint32_t* rsf_base = s_w32[sfa_row];
                for (int c4 = 0; c4 < 4; ++c4) {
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
                        const int blk = c4 * 4 + BK;
                        const int xb = blk * 8;
                        {
                            const uint32_t b0 = ok0 ? s_x[m0][xb + tig] : 0u;
                            const uint32_t b1 = ok0 ? s_x[m0][xb + 4 + tig] : 0u;
                            const uint32_t sfb = ok0 ? static_cast<uint32_t>(s_xs[m0][blk]) : 0u;
                            mma_e2m1_e4m3_m16n8k32(acc0, a0, a1, a2, a3, b0, b1, sfa, sfb);
                        }
                        if (has_nt1) {
                            const uint32_t b0 = ok1 ? s_x[m1][xb + tig] : 0u;
                            const uint32_t b1 = ok1 ? s_x[m1][xb + 4 + tig] : 0u;
                            const uint32_t sfb = ok1 ? static_cast<uint32_t>(s_xs[m1][blk]) : 0u;
                            mma_e2m1_e4m3_m16n8k32(acc1, a0, a1, a2, a3, b0, b1, sfa, sfb);
                        }
                    };
                    do_bk.template operator()<0,  0,  8,  0,  0>();
                    do_bk.template operator()<1,  4, 16,  4,  8>();
                    do_bk.template operator()<2,  8, 24,  8, 16>();
                    do_bk.template operator()<3, 13,  0, 12, 24>();
                }
                const int r_lo = r0_cta + rp * 16 + group;
                const int r_hi = r_lo + 8;
                auto store_w2 = [&](size_t base_off, float v_lo, float v_hi) {
                    if constexpr (DET) {
                        if (kt == 0) {
                            y_lat_accum[base_off + r_lo] = v_lo;
                            y_lat_accum[base_off + r_hi] = v_hi;
                        } else {
                            y_lat_accum[base_off + r_lo] += v_lo;
                            y_lat_accum[base_off + r_hi] += v_hi;
                        }
                    } else {
                        atomicAdd(&y_lat_accum[base_off + r_lo], v_lo);
                        atomicAdd(&y_lat_accum[base_off + r_hi], v_hi);
                    }
                };
                if (v00) store_w2(t00, acc0[0] * w00, acc0[2] * w00);
                if (v01) store_w2(t01, acc0[1] * w01, acc0[3] * w01);
                if (has_nt1) {
                    if (v10) store_w2(t10, acc1[0] * w10, acc1[2] * w10);
                    if (v11) store_w2(t11, acc1[1] * w11, acc1[3] * w11);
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

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_native_w1_tile128_regepi_kernel(
    const uint8_t* const* __restrict__ expert_tab,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    uint32_t* __restrict__ mid_u32_out,
    uint8_t* __restrict__ mids_u8_out,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    mxfp4_native_w1_tile128_regepi_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_tok,
        x_u32, xs_u8, mid_u32_out, mids_u8_out, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128, 2) void mxfp4_native_w2_m64_k512_kernel(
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
    mxfp4_native_w2_m64_k512_stage<false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, sorted_w, x_u32, xs_u8, y_lat_accum, N, K);
}

extern "C" __global__ __launch_bounds__(128, 2) void mxfp4_native_w2_m64_k512_det_kernel(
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
    float* __restrict__ partial_pairs,
    int N,
    int K) {
    mxfp4_native_w2_m64_k512_stage<true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
        sorted_tok, sorted_pair, sorted_w, x_u32, xs_u8, partial_pairs, N, K);
}

__device__ __forceinline__ void stage_tok_mxfp8_coal(
    float a0, float a1, float a2, float a3,
    float clamp_scale, float inv_clamp,
    int group, int loc_m, int w_n, bool valid,
    uint32_t (*s_mid)[16], uint8_t (*s_ms)[2]) {
    const float v0 = clamped_relu2_f(a0, clamp_scale, inv_clamp);
    const float v1 = clamped_relu2_f(a1, clamp_scale, inv_clamp);
    const float v2 = clamped_relu2_f(a2, clamp_scale, inv_clamp);
    const float v3 = clamped_relu2_f(a3, clamp_scale, inv_clamp);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
    uint8_t e8 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8, inv_s);
    const uint16_t p01 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(v0 * inv_s, -448.0f), 448.0f), fminf(fmaxf(v1 * inv_s, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3));
    const uint16_t p23 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(fminf(fmaxf(v2 * inv_s, -448.0f), 448.0f), fminf(fmaxf(v3 * inv_s, -448.0f), 448.0f)),
        __NV_SATFINITE, __NV_E4M3));
    auto pack4 = [](uint32_t q) -> uint32_t {
        return q | (__shfl_down_sync(0xFFFFFFFFu, q, 4) << 8)
                 | (__shfl_down_sync(0xFFFFFFFFu, q, 8) << 16)
                 | (__shfl_down_sync(0xFFFFFFFFu, q, 12) << 24);
    };
    const uint32_t w0 = pack4(p01 & 0xFFu);
    const uint32_t w1 = pack4(p01 >> 8);
    const uint32_t w2 = pack4(p23 & 0xFFu);
    const uint32_t w3 = pack4(p23 >> 8);
    const uint32_t w0h = __shfl_xor_sync(0xFFFFFFFFu, w0, 16);
    const uint32_t w1h = __shfl_xor_sync(0xFFFFFFFFu, w1, 16);
    const uint32_t w2h = __shfl_xor_sync(0xFFFFFFFFu, w2, 16);
    const uint32_t w3h = __shfl_xor_sync(0xFFFFFFFFu, w3, 16);
    if (valid && group == 0) {
        uint32_t* dst = &s_mid[loc_m][w_n * 8];
        *reinterpret_cast<uint4*>(dst + 0) = make_uint4(w0, w0h, w1, w1h);
        *reinterpret_cast<uint4*>(dst + 4) = make_uint4(w2, w2h, w3, w3h);
        s_ms[loc_m][w_n] = e8;
    }
}

// Prefill W1 (TILE_M <= 256, 64 rows/CTA, 2x4 warps): keeps W1 resident in SMEM across 128-token passes
// and writes tile-blocked [row_tile][pair][64B] MXFP8 activations via coalesced 128-byte streaming stores.
__device__ void mxfp4_native_w1_tile256_coal_stage(
    int tile_idx,
    int row_tile,
    int tid,
    const uint8_t* const* __restrict__ expert_tab,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    uint32_t* __restrict__ mid_blk_out,
    uint16_t* __restrict__ mids_blk_out,
    size_t total_pairs,
    int K,
    float clamp_scale,
    float inv_clamp) {
    if (tile_idx >= d_n_tiles[0]) return;
    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    if (cnt <= 0) return;

    __shared__ __align__(32) uint32_t s_w32[64 * 102];
    __shared__ __align__(16) uint32_t s_mid[128][16];
    __shared__ __align__(4) uint8_t s_ms[128][2];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int w_n = warp >> 2;
    const int w_m = warp & 3;
    const int r0_cta = row_tile * 64;

    const u32x8* gw = reinterpret_cast<const u32x8*>(expert_tab[eid] + static_cast<size_t>(r0_cta) * 408u);
    u32x8* sw = reinterpret_cast<u32x8*>(s_w32);
#pragma unroll
    for (int i = tid; i < 816; i += 256) {
        sw[i] = ld_v8_u32_ef(gw + i);
    }
    __syncthreads();

    const int k_u32 = K / 4;
    const int n_blk = K / 32;
    const uint32_t* r0_lo = s_w32 + (w_n * 32 + group) * 102;
    const uint32_t* r1_lo = s_w32 + (w_n * 32 + group + 8) * 102;
    const uint32_t* rsf_lo = s_w32 + (w_n * 32 + sfa_row) * 102;
    const uint32_t* r0_hi = s_w32 + (w_n * 32 + 16 + group) * 102;
    const uint32_t* r1_hi = s_w32 + (w_n * 32 + 24 + group) * 102;
    const uint32_t* rsf_hi = s_w32 + (w_n * 32 + 16 + sfa_row) * 102;
    uint32_t* g_mid_row = mid_blk_out + static_cast<size_t>(row_tile) * total_pairs * 16u;
    uint16_t* g_ms_row = mids_blk_out + static_cast<size_t>(row_tile) * total_pairs;

    for (int m_base = 0; m_base < cnt; m_base += 128) {
        const int m_cur = min(128, cnt - m_base);
        const int w_m0 = w_m * 32;
        if (w_m0 < m_cur) {
            float acc0[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                                {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float acc1[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                                {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            bool ok[4];
            size_t tk[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int mi = w_m0 + nt * 8 + group;
                ok[nt] = (mi < m_cur);
                tk[nt] = ok[nt] ? static_cast<size_t>(__ldg(sorted_tok + start + m_base + mi)) : 0u;
            }
            for (int c4 = 0; c4 < 6; ++c4) {
                const int c17 = c4 * 17;
                uint32_t xs_p[4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    xs_p[nt] = ok[nt] ? __ldg(reinterpret_cast<const uint32_t*>(xs_u8 + tk[nt] * n_blk) + c4) : 0u;
                }
                auto do_bk = [&]<int BK, int W_OFF, int SHF, int SF_W, int SF_SH>() {
                    const int xb = (c4 * 4 + BK) * 8;
                    uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (ok[nt]) {
                            const uint32_t* xp = x_u32 + tk[nt] * k_u32 + xb;
                            b0[nt] = __ldg(xp + tig);
                            b1[nt] = __ldg(xp + 4 + tig);
                            sfb[nt] = (xs_p[nt] >> (BK * 8)) & 0xFFu;
                        } else {
                            b0[nt] = 0u;
                            b1[nt] = 0u;
                            sfb[nt] = 0u;
                        }
                    }
                    {
                        const uint32_t sfa = (rsf_lo[c17 + SF_W] >> SF_SH) & 0xFFu;
                        const uint32_t w0 = load_u32_shf<SHF>(r0_lo + c17, W_OFF + tig);
                        const uint32_t w1 = load_u32_shf<SHF>(r1_lo + c17, W_OFF + tig);
                        const uint32_t a0 = (w0 & 0x0F0F0F0Fu) << 2;
                        const uint32_t a1 = (w1 & 0x0F0F0F0Fu) << 2;
                        const uint32_t a2 = (w0 >> 2) & 0x3C3C3C3Cu;
                        const uint32_t a3 = (w1 >> 2) & 0x3C3C3C3Cu;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            if (w_m0 + nt * 8 < m_cur) {
                                mma_e2m1_e4m3_m16n8k32(acc0[nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
                            }
                        }
                    }
                    {
                        const uint32_t sfa = (rsf_hi[c17 + SF_W] >> SF_SH) & 0xFFu;
                        const uint32_t w0 = load_u32_shf<SHF>(r0_hi + c17, W_OFF + tig);
                        const uint32_t w1 = load_u32_shf<SHF>(r1_hi + c17, W_OFF + tig);
                        const uint32_t a0 = (w0 & 0x0F0F0F0Fu) << 2;
                        const uint32_t a1 = (w1 & 0x0F0F0F0Fu) << 2;
                        const uint32_t a2 = (w0 >> 2) & 0x3C3C3C3Cu;
                        const uint32_t a3 = (w1 >> 2) & 0x3C3C3C3Cu;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            if (w_m0 + nt * 8 < m_cur) {
                                mma_e2m1_e4m3_m16n8k32(acc1[nt], a0, a1, a2, a3, b0[nt], b1[nt], sfa, sfb[nt]);
                            }
                        }
                    }
                };
                do_bk.template operator()<0,  0,  8,  0,  0>();
                do_bk.template operator()<1,  4, 16,  4,  8>();
                do_bk.template operator()<2,  8, 24,  8, 16>();
                do_bk.template operator()<3, 13,  0, 12, 24>();
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (w_m0 + nt * 8 < m_cur) {
                    const int c0 = w_m0 + nt * 8 + tig * 2;
                    const int c1 = c0 + 1;
                    stage_tok_mxfp8_coal(acc0[nt][0], acc0[nt][2], acc1[nt][0], acc1[nt][2],
                                         clamp_scale, inv_clamp, group, c0, w_n, (c0 < m_cur), s_mid, s_ms);
                    stage_tok_mxfp8_coal(acc0[nt][1], acc0[nt][3], acc1[nt][1], acc1[nt][3],
                                         clamp_scale, inv_clamp, group, c1, w_n, (c1 < m_cur), s_mid, s_ms);
                }
            }
        }
        __syncthreads();
        const int total_u4 = m_cur * 4;
        uint4* dst_u4 = reinterpret_cast<uint4*>(g_mid_row + static_cast<size_t>(start + m_base) * 16u);
        const uint4* src_u4 = reinterpret_cast<const uint4*>(s_mid);
        for (int i = tid; i < total_u4; i += 256) {
            st_global_cs_v4(dst_u4 + i, src_u4[i]);
        }
        if (tid < m_cur) {
            g_ms_row[static_cast<size_t>(start + m_base + tid)] = *reinterpret_cast<const uint16_t*>(s_ms[tid]);
        }
        if (m_base + 128 < cnt) __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void mxfp4_native_w1_tile256_coal_kernel(
    const uint8_t* const* __restrict__ expert_tab,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ x_u32,
    const uint8_t* __restrict__ xs_u8,
    uint32_t* __restrict__ mid_blk_out,
    uint16_t* __restrict__ mids_blk_out,
    size_t total_pairs,
    int K,
    float clamp_scale,
    float inv_clamp) {
    mxfp4_native_w1_tile256_coal_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x),
        expert_tab, tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_tok,
        x_u32, xs_u8, mid_blk_out, mids_blk_out, total_pairs, K, clamp_scale, inv_clamp);
}

__device__ __forceinline__ int swz_w2_x512(int r, int b_col) {
    return r * 512 + (b_col ^ ((r & 7) << 4));
}

struct W2M256SwappedSmem {
    alignas(16) uint8_t s_x[128 * 512];
    alignas(32) uint32_t s_w32[64][68];
    alignas(4) uint8_t s_xs[128][16];
    int32_t s_pair[128];
    float s_rw[128];
};

// Prefill W2 (TILE_M <= 256 split into 2x128 along grid.x for L2 weight sharing across sub-tiles,
// swapped e4m3.e2m1 MMA with ldmatrix.x4 on swizzled s_x, full-K register accumulation, deterministic BF16 partials).
__device__ void mxfp4_native_w2_m256_k512_swapped_det_stage(
    int z_idx,
    int row_tile,
    int tile_idx,
    int tid,
    uint8_t* smem_raw,
    const uint8_t* const* __restrict__ expert_tab,
    size_t w2_offset,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_w,
    const uint32_t* __restrict__ x_blk,
    const uint8_t* __restrict__ xs_blk,
    size_t total_pairs,
    __nv_bfloat16* __restrict__ partial_bf16,
    int N,
    int K) {
    if (tile_idx >= d_n_tiles[0]) return;
    const int cnt = min(128, tile_cnt[tile_idx] - z_idx * 128);
    if (cnt <= 0) return;

    W2M256SwappedSmem& sm = *reinterpret_cast<W2M256SwappedSmem*>(smem_raw);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx] + z_idx * 128;

    if (tid < cnt) {
        sm.s_pair[tid] = sorted_pair[start + tid];
        sm.s_rw[tid] = sorted_w[start + tid];
    }
    __syncthreads();

    const size_t w_rb = static_cast<size_t>(K / 32) * 17u;
    const uint8_t* w_base = expert_tab[eid] + w2_offset + static_cast<size_t>(row_tile * 256) * w_rb;
    const int n_kt = K / 512;
    const int w_r = warp >> 2;
    const int w_m = warp & 3;
    const int w_m0 = w_m * 32;
    const bool warp_active = (w_m0 < cnt);
    const bool has_mt1 = (w_m0 + 16 < cnt);

    float acc[4][2][2][4];
#pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nr = 0; nr < 2; ++nr) {
                acc[rp][mt][nr][0] = 0.0f;
                acc[rp][mt][nr][1] = 0.0f;
                acc[rp][mt][nr][2] = 0.0f;
                acc[rp][mt][nr][3] = 0.0f;
            }
        }
    }

#pragma unroll 1
    for (int kt = 0; kt < n_kt; ++kt) {
        const int kb_loc = warp >> 1;
        const int sub_w = warp & 1;
        const int kb = kt * 8 + kb_loc;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(
            x_blk + static_cast<size_t>(kb) * total_pairs * 16u + static_cast<size_t>(start) * 16u);
        const uint16_t* src_ms =
            reinterpret_cast<const uint16_t*>(xs_blk) + static_cast<size_t>(kb) * total_pairs + static_cast<size_t>(start);
        const int total_u4 = cnt * 4;
        for (int i = sub_w * 32 + lane; i < total_u4; i += 64) {
            const int m = i >> 2;
            const int q = i & 3;
            *reinterpret_cast<uint4*>(sm.s_x + swz_w2_x512(m, (kb_loc * 4 + q) << 4)) = __ldg(src_u4 + i);
        }
        for (int m = sub_w * 32 + lane; m < cnt; m += 64) {
            reinterpret_cast<uint16_t*>(sm.s_xs[m])[kb_loc] = __ldg(src_ms + m);
        }

        const uint8_t* w_kt = w_base + static_cast<size_t>(kt) * 272u;
        uint4 pf0, pf1;
        auto prefetch_rp = [&](int rp) {
            const int rr0 = (tid * 3856) >> 16;
            const int cc0 = tid - rr0 * 17;
            const int i1 = tid + 512;
            const int rr1 = (i1 * 3856) >> 16;
            const int cc1 = i1 - rr1 * 17;
            const uint8_t* w_rp = w_kt + static_cast<size_t>(rp * 64) * w_rb;
            pf0 = __ldg(reinterpret_cast<const uint4*>(w_rp + static_cast<size_t>(rr0) * w_rb) + cc0);
            pf1 = __ldg(reinterpret_cast<const uint4*>(w_rp + static_cast<size_t>(rr1) * w_rb) + cc1);
        };
        auto commit_rp = [&](int rp) {
            const int rr0 = (tid * 3856) >> 16;
            const int cc0 = tid - rr0 * 17;
            const int i1 = tid + 512;
            const int rr1 = (i1 * 3856) >> 16;
            const int cc1 = i1 - rr1 * 17;
            reinterpret_cast<uint4*>(sm.s_w32[rr0])[cc0] = pf0;
            reinterpret_cast<uint4*>(sm.s_w32[rr1])[cc1] = pf1;
            if (tid < 64) {
                const int i2 = tid + 1024;
                const int rr2 = (i2 * 3856) >> 16;
                const int cc2 = i2 - rr2 * 17;
                const uint8_t* w_rp = w_kt + static_cast<size_t>(rp * 64) * w_rb;
                reinterpret_cast<uint4*>(sm.s_w32[rr2])[cc2] =
                    __ldg(reinterpret_cast<const uint4*>(w_rp + static_cast<size_t>(rr2) * w_rb) + cc2);
            }
        };
        prefetch_rp(0);
        commit_rp(0);
        __syncthreads();

#pragma unroll
        for (int rp = 0; rp < 4; ++rp) {
            if (rp + 1 < 4) prefetch_rp(rp + 1);
            if (warp_active) {
#pragma unroll 1
                for (int c4 = 0; c4 < 4; ++c4) {
                    const int c17 = c4 * 17;
                    const uint32_t sfa_p0 = (w_m0 + sfa_row < cnt)
                        ? reinterpret_cast<const uint32_t*>(sm.s_xs[w_m0 + sfa_row])[c4] : 0u;
                    const uint32_t sfa_p1 = (w_m0 + 16 + sfa_row < cnt)
                        ? reinterpret_cast<const uint32_t*>(sm.s_xs[w_m0 + 16 + sfa_row])[c4] : 0u;
                    auto do_bk = [&]<int BK, int W_OFF, int SHF, int SF_W, int SF_SH>() {
                        const int k_byte = (c4 * 4 + BK) * 32;
                        uint32_t af0[4], af1[4];
                        mxfp4_ldmatrix_x4(af0[0], af0[1], af0[2], af0[3],
                                          mxfp4_smem_addr(sm.s_x + swz_w2_x512(w_m0 + a_row, k_byte + a_col)));
                        if (has_mt1) {
                            mxfp4_ldmatrix_x4(af1[0], af1[1], af1[2], af1[3],
                                              mxfp4_smem_addr(sm.s_x + swz_w2_x512(w_m0 + 16 + a_row, k_byte + a_col)));
                        }
                        const uint32_t sfa0 = (sfa_p0 >> (BK * 8)) & 0xFFu;
                        const uint32_t sfa1 = (sfa_p1 >> (BK * 8)) & 0xFFu;
#pragma unroll
                        for (int nr = 0; nr < 2; ++nr) {
                            const uint32_t* rw = sm.s_w32[w_r * 16 + nr * 8 + group] + c17;
                            const uint32_t sfb = (rw[SF_W] >> SF_SH) & 0xFFu;
                            const uint32_t w0 = load_u32_shf<SHF>(rw, W_OFF + tig);
                            const uint32_t b0 = (w0 & 0x0F0F0F0Fu) << 2;
                            const uint32_t b1 = (w0 >> 2) & 0x3C3C3C3Cu;
                            mma_e4m3_e2m1_m16n8k32(acc[rp][0][nr], af0[0], af0[1], af0[2], af0[3], b0, b1, sfa0, sfb);
                            if (has_mt1) {
                                mma_e4m3_e2m1_m16n8k32(acc[rp][1][nr], af1[0], af1[1], af1[2], af1[3], b0, b1, sfa1, sfb);
                            }
                        }
                    };
                    do_bk.template operator()<0,  0,  8,  0,  0>();
                    do_bk.template operator()<1,  4, 16,  4,  8>();
                    do_bk.template operator()<2,  8, 24,  8, 16>();
                    do_bk.template operator()<3, 13,  0, 12, 24>();
                }
            }
            __syncthreads();
            if (rp + 1 < 4) {
                commit_rp(rp + 1);
                __syncthreads();
            }
        }
    }

    __nv_bfloat16 (*s_out)[256] = reinterpret_cast<__nv_bfloat16 (*)[256]>(sm.s_x);
    if (warp_active) {
#pragma unroll
        for (int rp = 0; rp < 4; ++rp) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int m = w_m0 + mt * 16 + group + h * 8;
                    if (m < cnt) {
                        const float rw = sm.s_rw[m];
#pragma unroll
                        for (int nr = 0; nr < 2; ++nr) {
                            const int col = rp * 64 + w_r * 16 + nr * 8 + tig * 2;
                            *reinterpret_cast<__nv_bfloat162*>(&s_out[m][col]) =
                                __floats2bfloat162_rn(acc[rp][mt][nr][h * 2 + 0] * rw,
                                                      acc[rp][mt][nr][h * 2 + 1] * rw);
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    const int r0_cta = row_tile * 256;
    for (int m = warp; m < cnt; m += 16) {
        const size_t p = static_cast<size_t>(sm.s_pair[m]);
        st_global_cs_v4(reinterpret_cast<uint4*>(partial_bf16 + p * N + r0_cta) + lane,
                        reinterpret_cast<const uint4*>(s_out[m])[lane]);
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void mxfp4_native_w2_m256_k512_swapped_det_kernel(
    const uint8_t* const* __restrict__ expert_tab,
    size_t w2_offset,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_w,
    const uint32_t* __restrict__ x_blk,
    const uint8_t* __restrict__ xs_blk,
    size_t total_pairs,
    __nv_bfloat16* __restrict__ partial_bf16,
    int N,
    int K) {
    extern __shared__ uint8_t smem_raw[];
    mxfp4_native_w2_m256_k512_swapped_det_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(threadIdx.x), smem_raw, expert_tab, w2_offset,
        tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_pair, sorted_w,
        x_blk, xs_blk, total_pairs, partial_bf16, N, K);
}

extern "C" __global__ __launch_bounds__(192) void mxfp4_reduce_pairs_bf16_det_kernel(
    const __nv_bfloat16* __restrict__ partial_bf16,
    float* __restrict__ y_lat_accum,
    int top_k,
    int N) {
    const int tok = static_cast<int>(blockIdx.x);
    const int d4 = static_cast<int>(threadIdx.x);
    if (d4 * 4 >= N) return;
    const uint2* base = reinterpret_cast<const uint2*>(partial_bf16 + static_cast<size_t>(tok) * top_k * N);
    const int n4 = N >> 2;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const uint2 raw = base[static_cast<size_t>(k) * n4 + d4];
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        s0 += lo.x;
        s1 += lo.y;
        s2 += hi.x;
        s3 += hi.y;
    }
    reinterpret_cast<float4*>(y_lat_accum + static_cast<size_t>(tok) * N)[d4] = make_float4(s0, s1, s2, s3);
}

extern "C" __global__ __launch_bounds__(192, 4) void mxfp4_reduce_pairs_rmsnorm_det_kernel(
    const float* __restrict__ partial_pairs,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_normed,
    int top_k,
    int N,
    float eps) {
    __shared__ float s_sum[6];
    const int tok = static_cast<int>(blockIdx.x);
    const int d4 = static_cast<int>(threadIdx.x);
    const int warp = d4 >> 5;
    const int lane = d4 & 31;
    const int n4 = N >> 2;

    const float4 nw = (d4 < n4) ? __ldg(reinterpret_cast<const float4*>(norm_w) + d4)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    pdl_wait();
    pdl_launch_dependents();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (d4 < n4) {
        const float4* base = reinterpret_cast<const float4*>(partial_pairs + static_cast<size_t>(tok) * top_k * N);
        for (int k = 0; k < top_k; ++k) {
            const float4 v = base[static_cast<size_t>(k) * n4 + d4];
            s0 += v.x;
            s1 += v.y;
            s2 += v.z;
            s3 += v.w;
        }
    }

    const __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(s2, s3);
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    float ss = (d4 < n4) ? fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y))) : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();

    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 6; ++w) tot += s_sum[w];
    const float inv_rms = rsqrtf(tot / static_cast<float>(N) + eps);

    if (d4 < n4) {
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(f0.x * inv_rms * nw.x, f0.y * inv_rms * nw.y);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(f1.x * inv_rms * nw.z, f1.y * inv_rms * nw.w);
        uint2 out_u2;
        out_u2.x = *reinterpret_cast<const uint32_t*>(&o0);
        out_u2.y = *reinterpret_cast<const uint32_t*>(&o1);
        reinterpret_cast<uint2*>(y_normed + static_cast<size_t>(tok) * N)[d4] = out_u2;
    }
}

}  // namespace

void launch_mxfp4_reduce_pairs_det(
    const float* partial_pairs,
    float* y_lat_accum,
    int num_tokens,
    int top_k,
    int n_lat,
    cudaStream_t stream) {
    if (num_tokens <= 0 || top_k <= 0 || n_lat <= 0 || (n_lat & 3) != 0) return;
    launch_pdl_kernel(
        mxfp4_reduce_pairs_det_kernel,
        dim3(static_cast<unsigned>(num_tokens)), dim3(static_cast<unsigned>(n_lat >> 2)), stream,
        partial_pairs, y_lat_accum, top_k, n_lat);
}

void launch_mxfp4_reduce_pairs_rmsnorm_det(
    const float* partial_pairs,
    const float* norm_w,
    __nv_bfloat16* y_normed,
    int num_tokens,
    int top_k,
    int n_lat,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || top_k <= 0 || n_lat != 768) return;
    launch_pdl_kernel(
        mxfp4_reduce_pairs_rmsnorm_det_kernel,
        dim3(static_cast<unsigned>(num_tokens)), dim3(192u), stream,
        partial_pairs, norm_w, y_normed, top_k, n_lat, eps);
}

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
    cudaStream_t stream,
    const int32_t* exp_start,
    const int32_t* exp_cnt,
    int num_experts,
    float* partial_pairs_scratch,
    bool run_det_reduce) {
    if (num_tokens <= 0 || max_tiles <= 0) return;

    // Fast path specialized for NemoChonk geometry (n_lat=768, n_ff=4096 for TP=1 or 2048 for TP=2).
    if (n_lat != 768 || (n_ff != 4096 && n_ff != 2048)) {
        launch_mxfp4_grouped_w1_mma(
            layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, h_lat, mid_scratch, max_tiles, tile_m, n_lat, n_ff, clamp_scale, stream);
        launch_mxfp4_grouped_w2_mma(
            layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, sorted_w, mid_scratch, y_lat_accum, max_tiles, tile_m, n_lat, n_ff, stream);
        return;
    }

    // Carve FP8 scratch out of `mid_scratch`:
    //   [0 .. pairs*n_ff): mid_u32
    //   [pairs*n_ff .. pairs*(n_ff + n_ff/32)): mids_u8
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
    if (tile_m >= kMoePrefillTileM && exp_start != nullptr && exp_cnt != nullptr) {
        (void)num_experts;
        if (tile_m >= 128 && n_ff == 4096) {
            const size_t hlat_s8_bytes = static_cast<size_t>(num_tokens) * static_cast<size_t>(n_lat / 32);
            const size_t part_off = ((hlat_off + hlat_u32_bytes + hlat_s8_bytes) + 255u) & ~static_cast<size_t>(255u);
            __nv_bfloat16* partial_bf16 = reinterpret_cast<__nv_bfloat16*>(base + part_off);
            const unsigned z_splits = static_cast<unsigned>((tile_m + 127) / 128);
            static bool w2_m256_attr_set = false;
            if (!w2_m256_attr_set) {
                cudaFuncSetAttribute(mxfp4_native_w2_m256_k512_swapped_det_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(sizeof(W2M256SwappedSmem)));
                w2_m256_attr_set = true;
            }
            mxfp4_native_w1_tile256_coal_kernel<<<dim3(static_cast<unsigned>(max_tiles), 64u, 1u), 256, 0, stream>>>(
                layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, hlat_u32, hlat_s8, mid_u32, reinterpret_cast<uint16_t*>(mids_u8),
                pairs, n_lat, clamp_scale, inv_clamp);
            mxfp4_native_w2_m256_k512_swapped_det_kernel<<<dim3(z_splits, 3u, static_cast<unsigned>(max_tiles)),
                                                           512, sizeof(W2M256SwappedSmem), stream>>>(
                layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_pair, sorted_w, mid_u32, mids_u8, pairs, partial_bf16, n_lat, n_ff);
            mxfp4_reduce_pairs_bf16_det_kernel<<<static_cast<unsigned>(num_tokens), 192u, 0, stream>>>(
                partial_bf16, y_lat_accum, top_k, n_lat);
        } else {
            mxfp4_native_w1_tile128_regepi_kernel<<<dim3(static_cast<unsigned>(max_tiles), static_cast<unsigned>(n_ff / 64), 1), 256, 0, stream>>>(
                layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, hlat_u32, hlat_s8, mid_u32, mids_u8, n_ff, n_lat, clamp_scale, inv_clamp);
            if (partial_pairs_scratch != nullptr && n_ff == 4096 && n_lat == 768) {
                mxfp4_native_w2_m64_k512_det_kernel<<<dim3(3, static_cast<unsigned>(max_tiles), 1), 128, 0, stream>>>(
                    layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                    sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, partial_pairs_scratch, n_lat, n_ff);
                if (run_det_reduce) {
                    mxfp4_reduce_pairs_det_kernel<<<static_cast<unsigned>(num_tokens), 192u, 0, stream>>>(
                        partial_pairs_scratch, y_lat_accum, top_k, n_lat);
                }
            } else {
                mxfp4_native_w2_m64_k512_kernel<<<dim3(3, static_cast<unsigned>(max_tiles), 1), 128, 0, stream>>>(
                    layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                    sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, y_lat_accum, n_lat, n_ff);
            }
        }
    } else {
        if (num_tokens <= 8) {
            launch_pdl_kernel(
                mxfp4_native_w1_m8_fused_fp8_kernel,
                dim3(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(max_tiles), 1), dim3(128), stream,
                layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, sorted_pair, hlat_u32, hlat_s8, mid_u32, mids_u8, n_ff, n_lat, clamp_scale, inv_clamp);
        } else {
            launch_pdl_kernel(
                mxfp4_native_w1_m16_fused_fp8_kernel,
                dim3(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(max_tiles), 1), dim3(128), stream,
                layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, sorted_pair, hlat_u32, hlat_s8, mid_u32, mids_u8, n_ff, n_lat, clamp_scale, inv_clamp);
        }
        if (num_tokens <= 8 && n_ff == 4096 && partial_pairs_scratch != nullptr && n_lat == 768) {
            launch_pdl_kernel(
                mxfp4_native_w2_m16_linear_det_kernel,
                dim3(static_cast<unsigned>(max_tiles), 48u, 1u), dim3(128), stream,
                layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_pair, sorted_w, mid_u32, mids_u8, partial_pairs_scratch, n_lat);
            if (run_det_reduce) {
                launch_pdl_kernel(
                    mxfp4_reduce_pairs_det_kernel,
                    dim3(static_cast<unsigned>(num_tokens)), dim3(192u), stream,
                    partial_pairs_scratch, y_lat_accum, top_k, n_lat);
            }
        } else if (num_tokens <= 8 && n_ff == 4096) {
            launch_pdl_kernel(
                mxfp4_native_w2_m16_linear_kernel,
                dim3(static_cast<unsigned>(max_tiles), 48u, 1u), dim3(128), stream,
                layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, y_lat_accum, n_lat);
        } else if (num_tokens <= 8 && n_ff == 2048) {
            mxfp4_native_w2_m16_linear_k2048_kernel<<<dim3(static_cast<unsigned>(max_tiles), 48u, 1u), 256, 0, stream>>>(
                layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, y_lat_accum, n_lat);
        } else if (tile_m <= 16 && n_ff == 4096 && partial_pairs_scratch != nullptr && n_lat == 768) {
            launch_pdl_kernel(
                mxfp4_native_w2_m16_linear_t16_det_kernel,
                dim3(static_cast<unsigned>(max_tiles), 48u, 1u), dim3(128), stream,
                layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, partial_pairs_scratch, n_lat);
            if (run_det_reduce) {
                launch_pdl_kernel(
                    mxfp4_reduce_pairs_det_kernel,
                    dim3(static_cast<unsigned>(num_tokens)), dim3(192u), stream,
                    partial_pairs_scratch, y_lat_accum, top_k, n_lat);
            }
        } else if (tile_m <= 16 && n_ff == 4096) {
            launch_pdl_kernel(
                mxfp4_native_w2_m16_linear_t16_kernel,
                dim3(static_cast<unsigned>(max_tiles), 48u, 1u), dim3(128), stream,
                layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, y_lat_accum, n_lat);
        } else if (tile_m <= 16 && n_ff == 2048) {
            mxfp4_native_w2_m16_linear_t16_k2048_kernel<<<dim3(static_cast<unsigned>(max_tiles), 48u, 1u), 256, 0, stream>>>(
                layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, y_lat_accum, n_lat);
        } else {
            const int n_kt = n_ff / 1024;
            const int k_splits = (max_tiles <= 160 && n_kt >= 2) ? 2 : 1;
            mxfp4_native_w2_m16_kernel<<<dim3(24, static_cast<unsigned>(max_tiles), static_cast<unsigned>(k_splits)), 64, 0, stream>>>(
                layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
                sorted_tok, sorted_pair, sorted_w, mid_u32, mids_u8, y_lat_accum, n_lat, n_ff);
        }
    }
}

}  // namespace basalt::models::nemochonk
