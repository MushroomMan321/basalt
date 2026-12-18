// src/models/nemochonk/kernels/mxfp8_mma.cu - Blackwell sm_120a/sm_121a native block-scaled MXFP8 Tensor Core
// linear kernel (`mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0`)
// with PDL-overlapped 1x32 activation quantization, 1-warp 128-bit `uint4` 4-block weight streaming (2-stage
// `cp.async.cg` for small-N), ticketed Split-K (zero separate reduction launch), and optional Clamped-ReLU^2 epilogue.
#include "models/nemochonk/kernels/mxfp8_linear.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kMxfp8BlockU32 = 33;  // 132 B / 4
constexpr int kMmaRowsPerWarp = 16;
constexpr int kChunkBlocks = 4;     // 4 * 132 B = 528 B = 33 x uint4 (exact 16B alignment)
constexpr int kChunkU4 = 33;
constexpr int kChunkU32 = 132;

__device__ __forceinline__ float subwarp8_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ float4 bf16x4_to_f4(uint2 raw) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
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

__device__ __forceinline__ __nv_bfloat16 apply_epilogue_bf16(float v, float clamp_scale, float inv_clamp) {
    if (clamp_scale > 0.0f) {
        const float c = clamp_scale * tanhf(v * inv_clamp);
        const float r = fmaxf(0.0f, c);
        v = r * r;
    }
    return __float2bfloat16(v);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

template <int KS>
__device__ __forceinline__ void mma_mxfp8_m16n8k32(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    constexpr unsigned short kBid = static_cast<unsigned short>(KS);
    constexpr unsigned short kTid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}

// Fast 1-warp-per-128-element-block dynamic 1x32 MXFP8 quantizer that launches dependent MMA early via PDL.
__global__ void mxfp8_quant_act_u32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t* __restrict__ x_u32,
    uint32_t* __restrict__ xs_u32,
    int K) {
    basalt::kernels::pdl_launch_dependents();
    const int n_blocks = K / 128;
    const int blk = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int t = blk / n_blocks;
    const int b = blk % n_blocks;
    const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + static_cast<size_t>(t) * K + b * 128 + lane * 4);
    const float4 v = bf16x4_to_f4(raw);
    const float amax = subwarp8_reduce_max(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    uint8_t e8m0 = 0;
    float inv_s = 0.0f;
    ue8m0_from_amax(amax, e8m0, inv_s);
    x_u32[static_cast<size_t>(t) * (K / 4) + b * 32 + lane] =
        f32x4_to_e4m3x4(v.x * inv_s, v.y * inv_s, v.z * inv_s, v.w * inv_s);
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8m0), 24);
    if (lane == 0) {
        xs_u32[static_cast<size_t>(t) * n_blocks + b] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// 1-warp (32-thread) 128-bit `uint4` 4-block MXFP8 Tensor Core MMA with PDL early weight staging, optional 2-stage
// `cp.async.cg` pipelining, and ticketed Split-K (eliminating the separate Split-K reduction launch).
template <int NTILES, bool USE_CPASYNC, bool ALLOW_SPLITK>
__device__ void mxfp8_mma_w1_stage(
    int row_block,
    int tok_block,
    int k_split,
    int grid_x,
    int k_splits,
    int lane,
    const uint32_t* __restrict__ x_u32,
    const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf,
    int32_t* __restrict__ tickets,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    constexpr int kTileT = NTILES * 8;
    constexpr int kStages = USE_CPASYNC ? 2 : 1;
    __shared__ __align__(16) uint4 sw_u4[kStages][kMmaRowsPerWarp][kChunkU4];

    const int tok_base = tok_block * kTileT;
    const int valid_t = min(kTileT, num_tokens - tok_base);
    const int r0 = row_block * kMmaRowsPerWarp;
    if (r0 >= N) {
        basalt::kernels::pdl_wait();
        return;
    }

    const int n_blocks = K / 128;
    const int n_chunks = n_blocks / kChunkBlocks;
    const int c_begin = (n_chunks * k_split) / k_splits;
    const int c_end = (n_chunks * (k_split + 1)) / k_splits;
    const int k_u32 = K / 4;

    const int group = lane >> 2;
    const int tig = lane & 3;
    const int sfa_row = ((lane & 1) << 3) | group;
    const size_t row_stride_u4 = static_cast<size_t>(n_chunks) * kChunkU4;
    const uint4* w_warp_u4 = reinterpret_cast<const uint4*>(w_mxfp8) + static_cast<size_t>(r0) * row_stride_u4;

    auto issue_cpasync = [&](int s, int c) {
        const uint4* bp = w_warp_u4 + static_cast<size_t>(c) * kChunkU4;
#pragma unroll
        for (int rr = 0; rr < kMmaRowsPerWarp; ++rr) {
            cp_async16(&sw_u4[s][rr][lane], bp + static_cast<size_t>(rr) * row_stride_u4 + lane);
        }
        if (lane < kMmaRowsPerWarp) {
            cp_async16(&sw_u4[s][lane][32], bp + static_cast<size_t>(lane) * row_stride_u4 + 32);
        }
        cp_commit();
    };

    auto load_sync_u4 = [&](int c) {
        const uint4* bp = w_warp_u4 + static_cast<size_t>(c) * kChunkU4;
#pragma unroll 1
        for (int g4 = 0; g4 < kMmaRowsPerWarp; g4 += 4) {
            const uint4* rp = bp + static_cast<size_t>(g4) * row_stride_u4;
            const uint4 v0 = __ldcs(rp + 0 * row_stride_u4 + lane);
            const uint4 v1 = __ldcs(rp + 1 * row_stride_u4 + lane);
            const uint4 v2 = __ldcs(rp + 2 * row_stride_u4 + lane);
            const uint4 v3 = __ldcs(rp + 3 * row_stride_u4 + lane);
            sw_u4[0][g4 + 0][lane] = v0;
            sw_u4[0][g4 + 1][lane] = v1;
            sw_u4[0][g4 + 2][lane] = v2;
            sw_u4[0][g4 + 3][lane] = v3;
        }
        if (lane < kMmaRowsPerWarp) {
            sw_u4[0][lane][32] = __ldcs(bp + static_cast<size_t>(lane) * row_stride_u4 + 32);
        }
    };

    // Stage the first constant weight chunk BEFORE pdl_wait() so DRAM fetches overlap with quant_act!
    if (c_begin < c_end) {
        if constexpr (USE_CPASYNC) {
            issue_cpasync(0, c_begin);
        } else {
            load_sync_u4(c_begin);
        }
    }
    basalt::kernels::pdl_wait();

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int c = c_begin; c < c_end; ++c) {
        const int s = USE_CPASYNC ? ((c - c_begin) & 1) : 0;
        if constexpr (USE_CPASYNC) {
            if (c + 1 < c_end) issue_cpasync(s ^ 1, c + 1);
            if (c + 1 < c_end) {
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
        } else {
            if (c > c_begin) load_sync_u4(c);
            __syncthreads();
        }

        const uint32_t* sw_u32 = reinterpret_cast<const uint32_t*>(sw_u4[s]);
        const int b0 = c * kChunkBlocks;
        for (int bc = 0; bc < kChunkBlocks; ++bc) {
            const int boff = bc * kMxfp8BlockU32;
            const uint32_t raw_sfa = sw_u32[sfa_row * kChunkU32 + boff];
            const uint32_t sfa = raw_sfa & ~__vcmpeq4(raw_sfa, 0xFFFFFFFFu);

            uint32_t sfb[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tk = nt * 8 + group;
                sfb[nt] = (tk < valid_t) ? __ldg(&xs_u32[static_cast<size_t>(tok_base + tk) * n_blocks + (b0 + bc)]) : 0u;
            }

            const uint32_t* rl = sw_u32 + group * kChunkU32 + boff + 1;
            const uint32_t* rh = sw_u32 + (group + 8) * kChunkU32 + boff + 1;
            auto do_ks = [&]<int KS>() {
                uint32_t af[4];
                af[0] = rl[KS * 8 + tig];
                af[1] = rh[KS * 8 + tig];
                af[2] = rl[KS * 8 + 4 + tig];
                af[3] = rh[KS * 8 + 4 + tig];
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tk = nt * 8 + group;
                    uint32_t b0v = 0u, b1v = 0u;
                    if (tk < valid_t) {
                        const uint32_t* xp = x_u32 + static_cast<size_t>(tok_base + tk) * k_u32 + (b0 + bc) * 32 + KS * 8;
                        b0v = __ldg(xp + tig);
                        b1v = __ldg(xp + 4 + tig);
                    }
                    mma_mxfp8_m16n8k32<KS>(acc[nt], af, b0v, b1v, sfa, sfb[nt]);
                }
            };
            do_ks.template operator()<0>();
            do_ks.template operator()<1>();
            do_ks.template operator()<2>();
            do_ks.template operator()<3>();
        }
        __syncthreads();
    }

    if constexpr (!ALLOW_SPLITK) {
        auto st = [&](int row, int tl, float v) {
            if (row < N && tl < valid_t) {
                y_bf16[static_cast<size_t>(tok_base + tl) * N + row] = apply_epilogue_bf16(v, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            st(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
            st(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
            st(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
            st(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
        }
        return;
    }

    if (k_splits == 1) {
        auto st = [&](int row, int tl, float v) {
            if (row < N && tl < valid_t) {
                y_bf16[static_cast<size_t>(tok_base + tl) * N + row] = apply_epilogue_bf16(v, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            st(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
            st(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
            st(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
            st(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
        }
        return;
    }

    // Ticketed Split-K epilogue with GPU-scope acquire-release semantics + L1-bypassing __ldcg reads.
    const size_t split_stride = static_cast<size_t>(num_tokens) * N;
    auto st_partial = [&](int row, int tl, float v) {
        if (row < N && tl < valid_t) {
            splitk_buf[static_cast<size_t>(k_split) * split_stride + static_cast<size_t>(tok_base + tl) * N + row] = v;
        }
    };
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        st_partial(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
        st_partial(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
        st_partial(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
        st_partial(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
    }
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    __syncthreads();

    int is_last = 0;
    const int ticket_idx = tok_block * grid_x + row_block;
    if (lane == 0) {
        int prev = 0;
        asm volatile("atom.acq_rel.gpu.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(tickets + ticket_idx) : "memory");
        if (prev + 1 == k_splits) is_last = 1;
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (is_last) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        auto red = [&](int row, int tl) {
            if (row < N && tl < valid_t) {
                const size_t idx = static_cast<size_t>(tok_base + tl) * N + row;
                float sum = 0.0f;
                for (int k = 0; k < k_splits; ++k) sum += __ldcg(&splitk_buf[static_cast<size_t>(k) * split_stride + idx]);
                y_bf16[idx] = apply_epilogue_bf16(sum, clamp_scale, inv_clamp);
            }
        };
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            red(r0 + group,     nt * 8 + tig * 2);
            red(r0 + group,     nt * 8 + tig * 2 + 1);
            red(r0 + group + 8, nt * 8 + tig * 2);
            red(r0 + group + 8, nt * 8 + tig * 2 + 1);
        }
        __syncthreads();
        if (lane == 0) {
            asm volatile("st.release.gpu.s32 [%0], 0;" :: "l"(tickets + ticket_idx) : "memory");
        }
    }
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_mma_w1_n8_sync_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8, __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_mma_w1_stage<1, false, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_mxfp8, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 4) mxfp8_mma_w1_n8_cpa_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8, __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_mma_w1_stage<1, true, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_mxfp8, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 8) mxfp8_mma_w1_n16_sync_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8, __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_mma_w1_stage<2, false, false>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_mxfp8, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ void __launch_bounds__(32, 4) mxfp8_mma_w1_n16_cpa_kernel(
    const uint32_t* __restrict__ x_u32, const uint32_t* __restrict__ xs_u32,
    const uint8_t* __restrict__ w_mxfp8, __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ splitk_buf, int32_t* __restrict__ tickets,
    int num_tokens, int N, int K, int k_splits, float clamp_scale, float inv_clamp) {
    mxfp8_mma_w1_stage<2, true, true>(
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
        static_cast<int>(gridDim.x), k_splits, static_cast<int>(threadIdx.x),
        x_u32, xs_u32, w_mxfp8, y_bf16, splitk_buf, tickets, num_tokens, N, K, clamp_scale, inv_clamp);
}

}  // namespace

void launch_mxfp8_linear_mma_bf16(
    const __nv_bfloat16* x_bf16,
    const uint8_t* w_mxfp8,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    uint32_t* act_u32_scratch,
    uint32_t* act_scale_scratch,
    float* splitk_scratch,
    int32_t* tickets_scratch,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return;

    const int n_blocks = K / 128;
    const bool fast_aligned =
        act_u32_scratch != nullptr && act_scale_scratch != nullptr &&
        (N % kMmaRowsPerWarp == 0) && ((n_blocks & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_mxfp8) & 15u) == 0u);
    if (!fast_aligned) {
        launch_mxfp8_linear_fused_bf16(x_bf16, w_mxfp8, y_bf16, num_tokens, N, K, clamp_relu2_scale, stream);
        return;
    }

    const int n_chunks = n_blocks / kChunkBlocks;
    const bool use_cpa = (N < 8192);
    int k_splits = 1;
    if (use_cpa && splitk_scratch != nullptr && tickets_scratch != nullptr && n_chunks >= 2) {
        k_splits = (K >= 4096) ? 4 : 2;
        if (k_splits > n_chunks) k_splits = n_chunks;
    }

    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;

    // Overlap quant_act with MMA's first weight fetch using Blackwell Programmatic Dependent Launch (PDL).
    basalt::kernels::PdlScope pdl_scope(/*on=*/true, /*first_plain=*/true);
    basalt::kernels::launch_pdl(
        mxfp8_quant_act_u32_kernel, dim3(static_cast<unsigned>(num_tokens * n_blocks)), dim3(32), 0, stream,
        x_bf16, act_u32_scratch, act_scale_scratch, K);

    const int row_blocks = N / kMmaRowsPerWarp;
    if (num_tokens <= 8) {
        const dim3 grid(static_cast<unsigned>(row_blocks), 1u, static_cast<unsigned>(k_splits));
        if (use_cpa) {
            basalt::kernels::launch_pdl(
                mxfp8_mma_w1_n8_cpa_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_mxfp8, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        } else {
            basalt::kernels::launch_pdl(
                mxfp8_mma_w1_n8_sync_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_mxfp8, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        }
    } else {
        const int tok_blocks = (num_tokens + 15) / 16;
        const dim3 grid(static_cast<unsigned>(row_blocks), static_cast<unsigned>(tok_blocks), static_cast<unsigned>(k_splits));
        if (use_cpa) {
            basalt::kernels::launch_pdl(
                mxfp8_mma_w1_n16_cpa_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_mxfp8, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        } else {
            basalt::kernels::launch_pdl(
                mxfp8_mma_w1_n16_sync_kernel, grid, dim3(32), 0, stream,
                act_u32_scratch, act_scale_scratch, w_mxfp8, y_bf16, splitk_scratch, tickets_scratch,
                num_tokens, N, K, k_splits, clamp_relu2_scale, inv_clamp);
        }
    }
}

}  // namespace basalt::models::nemochonk
