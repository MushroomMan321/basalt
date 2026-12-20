// src/models/nemochonk/kernels/latent_moe.cu - Latent Shortcut MoE CUDA kernels for sm_120a / sm_121a.
//
// Implements:
//  1. NORMALIZED_SIGMOID router with score-space `router_biases` and `routed_scale = 3.16` (512 experts, top-10).
//  2. Clamped Squared-ReLU (`16 * tanh(x / 16)` -> relu -> square).
//  3. SMEM-cached, 2-blocks/step non-gated MXFP4 (`block_mxfp4`: 17B/32) W1+ClampedReLU2 & W2+accum
//     (both host-dispatched `expert_blobs` and zero-sync GPU-resident `*_indexed` fast paths).
//  4. Latent RMSNorm (`n_lat = 768`).
#include "models/nemochonk/kernels/latent_moe.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kRouterThreads = 256;
constexpr int kMaxExperts = 512;
constexpr int kMaxTopK = 16;
constexpr int kMxfp4BlockBytes = 17;  // 1 UE8M0 scale + 16 split-half nibble bytes per 32 values
constexpr int kMaxLatSmem = 1024;     // covers n_lat = 768
constexpr int kMaxFfSmem = 4096;      // covers n_ff = 4096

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

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Exact 2-nibble E2M1 -> FP16x2 decode via 2x __byte_perm (all 8 E2M1 magnitudes are exact in FP16 with 0x00 low byte!).
__device__ __forceinline__ uint32_t e2m1x2_half2(uint32_t w) {
    const uint32_t hi = __byte_perm(0x3E3C3800u, 0x46444240u, ((w & 7u) << 4) | ((w & 0x70u) << 8));
    return hi | ((w & 8u) << 12) | ((w & 0x80u) << 24);
}

__device__ __forceinline__ float2 half2_u32_to_f2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

__device__ __forceinline__ void mma_f16_k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Exact UE8M0 exponent byte -> FP32 scale `2^(e - 127)`.
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    const uint32_t u = static_cast<uint32_t>(e);
    const uint32_t bits = (u == 0u) ? 0x00400000u : (u << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float clamped_relu2_scalar(float x, float clamp_scale, float inv_clamp, bool round_bf16) {
    float c = clamp_scale * tanhf(x * inv_clamp);
    if (round_bf16) c = __bfloat162float(__float2bfloat16(c));
    const float r = fmaxf(0.0f, c);
    return r * r;
}

// Stage 1: NORMALIZED_SIGMOID + score-space bias Top-K router (1 block per token, 256 threads).
__device__ void latent_moe_router_topk_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_experts,
    int top_k,
    float routed_scale) {
    __shared__ float s_scores[kMaxExperts];
    __shared__ float s_keys[kMaxExperts];
    __shared__ float s_best_val[8];
    __shared__ int32_t s_best_idx[8];
    __shared__ int32_t s_chosen_id[kMaxTopK];
    __shared__ float s_chosen_score[kMaxTopK];

    const float* row = logits + static_cast<size_t>(tok) * num_experts;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Single-barrier 2-stage top-10 selection for 512 experts: each warp extracts its local top-10 via shuffles,
    // followed by one block barrier and a single warp-0 merge over the 80 surviving candidates.
    if (num_experts == 512 && top_k == 10) {
        __shared__ int32_t s_cand_idx[80];
        const int e0 = tid;
        const int e1 = tid + 256;
        const float s0 = sigmoid_f(row[e0]);
        const float s1 = sigmoid_f(row[e1]);
        float k0 = s0 + ((router_biases != nullptr) ? router_biases[e0] : 0.0f);
        float k1 = s1 + ((router_biases != nullptr) ? router_biases[e1] : 0.0f);

        for (int k = 0; k < 10; ++k) {
            const bool p0 = (k0 >= k1);
            float bv = p0 ? k0 : k1;
            int32_t bi = p0 ? e0 : e1;
            float bs = p0 ? s0 : s1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bs = os;
                }
            }
            if (bi == e0) k0 = -INFINITY;
            else if (bi == e1) k1 = -INFINITY;
            if (lane == 0) {
                const int slot = warp * 10 + k;
                s_keys[slot] = bv;
                s_scores[slot] = bs;
                s_cand_idx[slot] = bi;
            }
        }
        __syncthreads();

        if (warp == 0) {
            float c0k = s_keys[lane];
            int32_t c0i = s_cand_idx[lane];
            float c0s = s_scores[lane];
            float c1k = s_keys[lane + 32];
            int32_t c1i = s_cand_idx[lane + 32];
            float c1s = s_scores[lane + 32];
            float c2k = (lane < 16) ? s_keys[lane + 64] : -INFINITY;
            int32_t c2i = (lane < 16) ? s_cand_idx[lane + 64] : 512;
            float c2s = (lane < 16) ? s_scores[lane + 64] : 0.0f;

            float sum = 0.0f;
            int32_t out_i = 0;
            float out_s = 0.0f;
            for (int k = 0; k < 10; ++k) {
                float bv = c0k;
                int32_t bi = c0i;
                float bs = c0s;
                if (c1k > bv || (c1k == bv && c1i < bi)) { bv = c1k; bi = c1i; bs = c1s; }
                if (c2k > bv || (c2k == bv && c2i < bi)) { bv = c2k; bi = c2i; bs = c2s; }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                        bs = os;
                    }
                }
                if (bi == c0i) c0k = -INFINITY;
                else if (bi == c1i) c1k = -INFINITY;
                else if (bi == c2i) c2k = -INFINITY;
                sum += bs;
                if (lane == k) {
                    out_i = bi;
                    out_s = bs;
                }
            }
            if (lane < 10) {
                const float inv = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
                topk_ids[static_cast<size_t>(tok) * top_k + lane] = out_i;
                topk_weights[static_cast<size_t>(tok) * top_k + lane] = out_s * inv;
            }
        }
        return;
    }

    for (int e = tid; e < num_experts; e += kRouterThreads) {
        const float p = sigmoid_f(row[e]);
        const float b = (router_biases != nullptr) ? router_biases[e] : 0.0f;
        s_scores[e] = p;
        s_keys[e] = p + b;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        int32_t best_i = num_experts;
        for (int e = tid; e < num_experts; e += kRouterThreads) {
            const float kv = s_keys[e];
            if (kv > best_v || (kv == best_v && e < best_i)) {
                best_v = kv;
                best_i = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_best_val[warp] = best_v;
            s_best_idx[warp] = best_i;
        }
        __syncthreads();

        if (tid == 0) {
            float gv = -INFINITY;
            int32_t gi = num_experts;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_best_val[w] > gv || (s_best_val[w] == gv && s_best_idx[w] < gi)) {
                    gv = s_best_val[w];
                    gi = s_best_idx[w];
                }
            }
            s_chosen_id[k] = gi;
            s_chosen_score[k] = (gi < num_experts) ? s_scores[gi] : 0.0f;
            if (gi < num_experts) s_keys[gi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) sum += s_chosen_score[k];
        const float inv = (sum > 0.0f) ? (routed_scale / sum) : 0.0f;
        int32_t* ids_dst = topk_ids + static_cast<size_t>(tok) * top_k;
        float* w_dst = topk_weights + static_cast<size_t>(tok) * top_k;
        for (int k = 0; k < top_k; ++k) {
            ids_dst[k] = s_chosen_id[k];
            w_dst[k] = s_chosen_score[k] * inv;
        }
    }
}

// Stage 2: Clamped Squared-ReLU elementwise.
__device__ void clamped_relu2_stage(
    int64_t idx,
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ y_out,
    int64_t num_elements,
    float clamp_scale,
    float inv_clamp,
    bool round_before_sq) {
    if (idx >= num_elements) return;
    const float x = __bfloat162float(x_in[idx]);
    y_out[idx] = __float2bfloat16(clamped_relu2_scalar(x, clamp_scale, inv_clamp, round_before_sq));
}

// Coalesced zero-overlap 8-blocks/step (136 B = 34 x u32) MXFP4 row dot with branchless e2m1x2_half2 -> float4 SMEM!
__device__ __forceinline__ float mxfp4_row_dot_smem_f32_warp(
    const uint8_t* __restrict__ row_bytes,
    const float* __restrict__ sx,
    uint32_t* warp_w32,
    int n_blocks,
    int lane) {
    float acc = 0.0f;
    int b_base = 0;

    if ((reinterpret_cast<uintptr_t>(row_bytes) & 3u) == 0u) {
        const int sub_b = lane >> 2;        // 0..7 (8 blocks processed in parallel across 32 lanes)
        const int j0 = (lane & 3) * 4;      // 0, 4, 8, 12 inside qs[0..15]
        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(warp_w32);
        const uint8_t* my_blk = w_bytes + sub_b * kMxfp4BlockBytes;

        for (; b_base + 8 <= n_blocks; b_base += 8) {
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(row_bytes + static_cast<size_t>(b_base) * kMxfp4BlockBytes);
            warp_w32[lane] = __ldcs(src32 + lane);
            if (lane < 2) warp_w32[32 + lane] = __ldcs(src32 + 32 + lane);
            __syncwarp();

            const float d = ue8m0_to_f32(my_blk[0]);
            const float4 xlo = *reinterpret_cast<const float4*>(sx + (b_base + sub_b) * 32 + j0);
            const float4 xhi = *reinterpret_cast<const float4*>(sx + (b_base + sub_b) * 32 + 16 + j0);
            const float2 f0 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 0]));
            const float2 f1 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 1]));
            const float2 f2 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 2]));
            const float2 f3 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 3]));

            float sub_acc = f0.x * xlo.x + f0.y * xhi.x;
            sub_acc = fmaf(f1.x, xlo.y, fmaf(f1.y, xhi.y, sub_acc));
            sub_acc = fmaf(f2.x, xlo.z, fmaf(f2.y, xhi.z, sub_acc));
            sub_acc = fmaf(f3.x, xlo.w, fmaf(f3.y, xhi.w, sub_acc));
            acc = fmaf(sub_acc, d, acc);
            __syncwarp();
        }
    }

    const int b_half = lane >> 4;
    const int j = lane & 15;
    for (int b = b_base + b_half; b < n_blocks; b += 2) {
        const uint8_t* blk = row_bytes + static_cast<size_t>(b) * kMxfp4BlockBytes;
        const float d = ue8m0_to_f32(__ldcs(blk));
        const uint8_t packed = __ldcs(blk + 1 + j);
        const float2 f = half2_u32_to_f2(e2m1x2_half2(packed));
        acc = fmaf(fmaf(f.x, sx[b * 32 + j], f.y * sx[b * 32 + 16 + j]), d, acc);
    }
    return warp_reduce_sum(acc);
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

// Shared W1 body: 8 warps x 2 rows/warp = 16 rows/CTA.
constexpr int kW1Warps = 8;
constexpr int kW1RowsPerWarp = 2;
constexpr int kW1RowsPerCta = kW1Warps * kW1RowsPerWarp;

template <bool USE_PDL = false>
__device__ __forceinline__ void mxfp4_w1_body(
    int active_idx,
    int row_block,
    int tid,
    const uint8_t* __restrict__ blob,
    const __nv_bfloat16* __restrict__ x_row,
    __nv_bfloat16* __restrict__ mid_out,
    int n_lat,
    int n_ff,
    float clamp_scale,
    float inv_clamp) {
    if constexpr (USE_PDL) pdl_launch_dependents();
    __shared__ __align__(16) float sx[kMaxLatSmem];
    __shared__ __align__(32) uint32_t s_w_cta[16 * 102];  // 6,528 B = 204 u32x8 for 16 rows x 408 B

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = n_lat / 32;
    const size_t row_stride = static_cast<size_t>(n_blocks) * kMxfp4BlockBytes;
    const int r0_cta = row_block * kW1RowsPerCta;
    const bool fast_v8 = (n_lat == 768) && (r0_cta + kW1RowsPerCta <= n_ff) &&
                         ((reinterpret_cast<uintptr_t>(blob) & 31u) == 0u);

    if (fast_v8) {
        u32x8 w_pre{};
        if (tid < 204) {
            const u32x8* src_v8 = reinterpret_cast<const u32x8*>(blob + static_cast<size_t>(r0_cta) * 408u);
            w_pre = ld_v8_u32_ef(src_v8 + tid);
        }
        if (tid < 192) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x_row + tid * 4);
            const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            *reinterpret_cast<float4*>(sx + tid * 4) = make_float4(lo.x, lo.y, hi.x, hi.y);
        }
        if (tid < 204) {
            reinterpret_cast<u32x8*>(s_w_cta)[tid] = w_pre;
        }
        __syncthreads();

        const int sub_b = lane >> 2;    // 0..7
        const int j0 = (lane & 3) * 4;  // 0, 4, 8, 12
#pragma unroll 1
        for (int r = 0; r < kW1RowsPerWarp; ++r) {
            const int local_r = r * kW1Warps + warp;
            const int row = r0_cta + local_r;
            const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(s_w_cta + local_r * 102);
            float acc = 0.0f;
            for (int b_base = 0; b_base < 24; b_base += 8) {
                const uint8_t* my_blk = w_bytes + (b_base + sub_b) * kMxfp4BlockBytes;
                const float d = ue8m0_to_f32(my_blk[0]);
                const float4 xlo = *reinterpret_cast<const float4*>(sx + (b_base + sub_b) * 32 + j0);
                const float4 xhi = *reinterpret_cast<const float4*>(sx + (b_base + sub_b) * 32 + 16 + j0);
                const float2 f0 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 0]));
                const float2 f1 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 1]));
                const float2 f2 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 2]));
                const float2 f3 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 3]));
                float sub_acc = f0.x * xlo.x + f0.y * xhi.x;
                sub_acc = fmaf(f1.x, xlo.y, fmaf(f1.y, xhi.y, sub_acc));
                sub_acc = fmaf(f2.x, xlo.z, fmaf(f2.y, xhi.z, sub_acc));
                sub_acc = fmaf(f3.x, xlo.w, fmaf(f3.y, xhi.w, sub_acc));
                acc = fmaf(sub_acc, d, acc);
            }
            const float dot = warp_reduce_sum(acc);
            if (lane == 0) {
                const float act = clamped_relu2_scalar(dot, clamp_scale, inv_clamp, true);
                mid_out[static_cast<size_t>(active_idx) * n_ff + row] = __float2bfloat16(act);
            }
        }
        return;
    }

    for (int d = tid; d < n_lat; d += 256) {
        sx[d] = __bfloat162float(x_row[d]);
    }
    __syncthreads();
#pragma unroll 1
    for (int r = 0; r < kW1RowsPerWarp; ++r) {
        const int row = r0_cta + r * kW1Warps + warp;
        if (row < n_ff) {
            const uint8_t* w1_row = blob + static_cast<size_t>(row) * row_stride;
            const float dot = mxfp4_row_dot_smem_f32_warp(w1_row, sx, s_w_cta + warp * 34, n_blocks, lane);
            if (lane == 0) {
                const float act = clamped_relu2_scalar(dot, clamp_scale, inv_clamp, true);
                mid_out[static_cast<size_t>(active_idx) * n_ff + row] = __float2bfloat16(act);
            }
        }
    }
}

// Coalesced zero-overlap 8-blocks/step (136 B = 34 x u32) MXFP4 row dot against BF16 SMEM (8 KB for n_ff=4096 -> 100% occ!).
__device__ __forceinline__ float mxfp4_row_dot_smem_bf16_warp(
    const uint8_t* __restrict__ row_bytes,
    const __nv_bfloat16* __restrict__ sx,
    uint32_t* warp_w32,
    int n_blocks,
    int lane) {
    float acc = 0.0f;
    int b_base = 0;

    if ((reinterpret_cast<uintptr_t>(row_bytes) & 3u) == 0u) {
        const int sub_b = lane >> 2;        // 0..7 (8 blocks in parallel)
        const int j0 = (lane & 3) * 4;      // 0, 4, 8, 12 inside qs[0..15]
        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(warp_w32);
        const uint8_t* my_blk = w_bytes + sub_b * kMxfp4BlockBytes;

        for (; b_base + 8 <= n_blocks; b_base += 8) {
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(row_bytes + static_cast<size_t>(b_base) * kMxfp4BlockBytes);
            warp_w32[lane] = __ldcs(src32 + lane);
            if (lane < 2) warp_w32[32 + lane] = __ldcs(src32 + 32 + lane);
            __syncwarp();

            const float d = ue8m0_to_f32(my_blk[0]);
            const uint2 raw_lo = *reinterpret_cast<const uint2*>(sx + (b_base + sub_b) * 32 + j0);
            const uint2 raw_hi = *reinterpret_cast<const uint2*>(sx + (b_base + sub_b) * 32 + 16 + j0);
            const float2 xl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo.x));
            const float2 xl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo.y));
            const float2 xh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi.x));
            const float2 xh1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi.y));

            const float2 f0 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 0]));
            const float2 f1 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 1]));
            const float2 f2 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 2]));
            const float2 f3 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 3]));

            float sub_acc = f0.x * xl0.x + f0.y * xh0.x;
            sub_acc = fmaf(f1.x, xl0.y, fmaf(f1.y, xh0.y, sub_acc));
            sub_acc = fmaf(f2.x, xl1.x, fmaf(f2.y, xh1.x, sub_acc));
            sub_acc = fmaf(f3.x, xl1.y, fmaf(f3.y, xh1.y, sub_acc));
            acc = fmaf(sub_acc, d, acc);
            __syncwarp();
        }
    }

    const int b_half = lane >> 4;
    const int j = lane & 15;
    for (int b = b_base + b_half; b < n_blocks; b += 2) {
        const uint8_t* blk = row_bytes + static_cast<size_t>(b) * kMxfp4BlockBytes;
        const float d = ue8m0_to_f32(__ldcs(blk));
        const float2 f = half2_u32_to_f2(e2m1x2_half2(__ldcs(blk + 1 + j)));
        acc = fmaf(fmaf(f.x, __bfloat162float(sx[b * 32 + j]), f.y * __bfloat162float(sx[b * 32 + 16 + j])), d, acc);
    }
    return warp_reduce_sum(acc);
}

// Shared W2 body: 4 warps x 1 row/warp = 4 rows/CTA (1920 CTAs at T=1, 8.5 KB SMEM -> 100% occupancy!).
constexpr int kW2Warps = 4;
constexpr int kW2Threads = kW2Warps * 32;
constexpr int kW2RowsPerWarp = 1;
constexpr int kW2RowsPerCta = kW2Warps * kW2RowsPerWarp;

template <bool WRITE_PARTIAL = false, bool USE_PDL = false>
__device__ __forceinline__ void mxfp4_w2_body(
    int active_idx,
    int row_block,
    int tid,
    const uint8_t* __restrict__ blob,
    size_t w2_offset,
    int tok,
    float weight,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int n_lat,
    int n_ff) {
    if constexpr (USE_PDL) pdl_launch_dependents();
    __shared__ __align__(16) __nv_bfloat16 smid[kMaxFfSmem];
    __shared__ __align__(32) uint32_t s_w32[kW2Warps][272];  // 1,088 B = 34 u32x8 (64 MXFP4 blocks) per warp
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blocks = n_ff / 32;
    const size_t row_stride = static_cast<size_t>(n_blocks) * kMxfp4BlockBytes;
    const int row = row_block * kW2RowsPerCta + warp;
    const uint8_t* w2_row = (row < n_lat) ? (blob + w2_offset + static_cast<size_t>(row) * row_stride) : nullptr;
    const bool fast_v8 = (n_ff == 4096) && (row < n_lat) && ((reinterpret_cast<uintptr_t>(w2_row) & 31u) == 0u);

    u32x8 p0{}, p0_extra{};
    if (fast_v8) {
        const u32x8* src0 = reinterpret_cast<const u32x8*>(w2_row);
        p0 = ld_v8_u32_ef(src0 + lane);
        if (lane < 2) p0_extra = ld_v8_u32_ef(src0 + 32 + lane);
    }

    if constexpr (USE_PDL) pdl_wait();

    const __nv_bfloat16* mid = mid_in + static_cast<size_t>(active_idx) * n_ff;
    const int n_ff_u4 = n_ff >> 3;
    const uint4* src_u4 = reinterpret_cast<const uint4*>(mid);
    uint4* dst_u4 = reinterpret_cast<uint4*>(smid);
    for (int i = tid; i < n_ff_u4; i += kW2Threads) {
        dst_u4[i] = src_u4[i];
    }
    if (fast_v8) {
        u32x8* dst_v8 = reinterpret_cast<u32x8*>(s_w32[warp]);
        dst_v8[lane] = p0;
        if (lane < 2) dst_v8[32 + lane] = p0_extra;
    }
    __syncthreads();
    if (row < n_lat) {
        float dot = 0.0f;
        if (fast_v8) {
            const u32x8* src1 = reinterpret_cast<const u32x8*>(w2_row + 1088u);
            u32x8 p1 = ld_v8_u32_ef(src1 + lane);
            u32x8 p1_extra{};
            if (lane < 2) p1_extra = ld_v8_u32_ef(src1 + 32 + lane);

            const int sub_b = lane >> 2;    // 0..7
            const int j0 = (lane & 3) * 4;  // 0, 4, 8, 12
            const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(s_w32[warp]);
            u32x8* dst_v8 = reinterpret_cast<u32x8*>(s_w32[warp]);
            float acc = 0.0f;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (half == 1) {
                    __syncwarp();
                    dst_v8[lane] = p1;
                    if (lane < 2) dst_v8[32 + lane] = p1_extra;
                    __syncwarp();
                }
                for (int b_off = 0; b_off < 64; b_off += 8) {
                    const int b_cur = half * 64 + b_off + sub_b;
                    const uint8_t* my_blk = w_bytes + (b_off + sub_b) * kMxfp4BlockBytes;
                    const float d = ue8m0_to_f32(my_blk[0]);
                    const uint2 raw_lo = *reinterpret_cast<const uint2*>(smid + b_cur * 32 + j0);
                    const uint2 raw_hi = *reinterpret_cast<const uint2*>(smid + b_cur * 32 + 16 + j0);
                    const float2 xl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo.x));
                    const float2 xl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_lo.y));
                    const float2 xh0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi.x));
                    const float2 xh1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw_hi.y));
                    const float2 f0 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 0]));
                    const float2 f1 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 1]));
                    const float2 f2 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 2]));
                    const float2 f3 = half2_u32_to_f2(e2m1x2_half2(my_blk[1 + j0 + 3]));
                    float sub_acc = f0.x * xl0.x + f0.y * xh0.x;
                    sub_acc = fmaf(f1.x, xl0.y, fmaf(f1.y, xh0.y, sub_acc));
                    sub_acc = fmaf(f2.x, xl1.x, fmaf(f2.y, xh1.x, sub_acc));
                    sub_acc = fmaf(f3.x, xl1.y, fmaf(f3.y, xh1.y, sub_acc));
                    acc = fmaf(sub_acc, d, acc);
                }
            }
            dot = warp_reduce_sum(acc);
        } else {
            dot = mxfp4_row_dot_smem_bf16_warp(w2_row, smid, s_w32[warp], n_blocks, lane);
        }
        if (lane == 0) {
            if constexpr (WRITE_PARTIAL) {
                y_lat_accum[static_cast<size_t>(active_idx) * n_lat + row] = dot * weight;
            } else {
                atomicAdd(&y_lat_accum[static_cast<size_t>(tok) * n_lat + row], dot * weight);
            }
        }
    }
}

// Stage 6: Zero-sync GPU expert grouper & tile planner (1 block x 512 threads, <= 512 experts, TILE_M = 16 or 32).
__device__ void latent_moe_group_tiles_stage(
    int tid,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int num_tokens,
    int top_k,
    int num_experts,
    int tile_m,
    int32_t* __restrict__ tile_eid,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_cnt,
    int32_t* __restrict__ d_n_tiles,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_pair,
    float* __restrict__ sorted_w,
    int32_t* __restrict__ exp_start,
    int32_t* __restrict__ exp_cnt) {
    __shared__ int32_t s_count[kMaxExperts];
    __shared__ int32_t s_next[kMaxExperts];
    __shared__ int32_t s_wsum_c[16];
    __shared__ int32_t s_wsum_t[16];
    __shared__ int32_t s_woff_c[16];
    __shared__ int32_t s_woff_t[16];

    s_count[tid] = 0;
    __syncthreads();

    const int pairs = num_tokens * top_k;
    for (int i = tid; i < pairs; i += kMaxExperts) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < num_experts) atomicAdd(&s_count[e], 1);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = (tid < num_experts) ? s_count[tid] : 0;
    const int nt = (c + tile_m - 1) / tile_m;

    int sc = c;
    int st = nt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int pc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
        const int pt = __shfl_up_sync(0xFFFFFFFFu, st, off);
        if (lane >= off) { sc += pc; st += pt; }
    }
    if (lane == 31) {
        s_wsum_c[warp] = sc;
        s_wsum_t[warp] = st;
    }
    __syncthreads();

    if (warp == 0) {
        int wc = (lane < 16) ? s_wsum_c[lane] : 0;
        int wt = (lane < 16) ? s_wsum_t[lane] : 0;
        const int orig_c = wc;
        const int orig_t = wt;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int pc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
            const int pt = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) { wc += pc; wt += pt; }
        }
        if (lane < 16) {
            s_woff_c[lane] = wc - orig_c;
            s_woff_t[lane] = wt - orig_t;
        }
        if (lane == 15) {
            d_n_tiles[0] = wt;
        }
    }
    __syncthreads();

    if (tid < num_experts) {
        const int first = s_woff_c[warp] + sc - c;
        const int tbase = s_woff_t[warp] + st - nt;
        s_next[tid] = first;
        if (exp_start != nullptr) exp_start[tid] = first;
        if (exp_cnt != nullptr) exp_cnt[tid] = c;
        for (int m = 0; m < nt; ++m) {
            const int off = m * tile_m;
            tile_eid[tbase + m] = tid;
            tile_start[tbase + m] = first + off;
            tile_cnt[tbase + m] = min(tile_m, c - off);
        }
    }
    __syncthreads();

    for (int i = tid; i < pairs; i += kMaxExperts) {
        const int32_t e = topk_ids[i];
        if (e >= 0 && e < num_experts) {
            const int pos = atomicAdd(&s_next[e], 1);
            sorted_tok[pos] = i / top_k;
            sorted_pair[pos] = i;
            sorted_w[pos] = topk_weights[i];
        }
    }
}

// Stage 7: Grouped Blackwell Tensor Core (`mma.m16n8k16.f32.f16.f16.f32`) MXFP4 W1 & W2!
// 4 warps (128 threads) = 64 weight rows/CTA x up to 16 tokens/tile, k_tile = 128 (4 MXFP4 blocks).
constexpr int kMmaWarps = 4;
constexpr int kMmaThreads = kMmaWarps * 32;  // 128
constexpr int kMmaRowsPerWarp = 16;
constexpr int kMmaRowsPerCta = kMmaWarps * kMmaRowsPerWarp;  // 64
constexpr int kMmaKTile = 128;                               // 4 MXFP4 blocks = 68 bytes/row
constexpr int kMmaXStride = 136;                             // padded half stride for bank-conflict-free SMEM reads

template <bool IS_W2, int TILE_M>
__device__ void mxfp4_grouped_mma_stage(
    int row_block,
    int tile_idx,
    int k_split_idx,
    int k_splits,
    int tid,
    const uint8_t* const* __restrict__ layer_expert_table,
    size_t w_offset,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_w,
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ mid_out,
    float* __restrict__ y_lat_accum,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    if (tile_idx >= d_n_tiles[0]) return;

    __shared__ __align__(16) __half s_x[TILE_M][kMmaXStride];
    __shared__ __align__(16) uint32_t s_w32[kMmaWarps][kMmaRowsPerWarp][17];
    __shared__ int32_t s_tok[TILE_M];
    __shared__ int32_t s_pair[TILE_M];
    __shared__ float s_rw[TILE_M];

    const int32_t eid = tile_eid[tile_idx];
    const int start = tile_start[tile_idx];
    const int cnt = tile_cnt[tile_idx];
    const uint8_t* w_base_exp = layer_expert_table[eid] + w_offset;

    if (tid < cnt) {
        s_tok[tid] = sorted_tok[start + tid];
        s_pair[tid] = sorted_pair[start + tid];
        if constexpr (IS_W2) s_rw[tid] = sorted_w[start + tid];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;  // 0..7
    const int t = lane & 3;       // 0..3
    const int r0 = row_block * kMmaRowsPerCta + warp * kMmaRowsPerWarp;
    const bool warp_valid = (r0 < N);

    const int n_kt = K / kMmaKTile;
    const int kt_begin = (IS_W2 && k_splits > 1) ? ((n_kt * k_split_idx) / k_splits) : 0;
    const int kt_end = (IS_W2 && k_splits > 1) ? ((n_kt * (k_split_idx + 1)) / k_splits) : n_kt;
    const size_t row_stride = static_cast<size_t>(K / 32) * kMxfp4BlockBytes;
    const uint8_t* w_warp_base = w_base_exp + static_cast<size_t>(r0) * row_stride;

    constexpr int kNTiles = TILE_M / 8;
    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int kt = kt_begin; kt < kt_end; ++kt) {
        // 1. Cooperative BF16 -> FP16 activation tile load (`cnt` rows x 128 cols, 4 elems per iteration).
        const int total_vec = cnt * 32;
        for (int idx = tid; idx < total_vec; idx += kMmaThreads) {
            const int m = idx >> 5;
            const int c4 = (idx & 31) << 2;
            const int src_row = IS_W2 ? s_pair[m] : s_tok[m];
            const uint2 raw = *reinterpret_cast<const uint2*>(
                x_in + static_cast<size_t>(src_row) * K + kt * kMmaKTile + c4);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const __half2 h0 = __floats2half2_rn(fminf(fmaxf(f0.x, -65504.0f), 65504.0f),
                                                 fminf(fmaxf(f0.y, -65504.0f), 65504.0f));
            const __half2 h1 = __floats2half2_rn(fminf(fmaxf(f1.x, -65504.0f), 65504.0f),
                                                 fminf(fmaxf(f1.y, -65504.0f), 65504.0f));
            uint2 hpack;
            hpack.x = *reinterpret_cast<const uint32_t*>(&h0);
            hpack.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(&s_x[m][c4]) = hpack;
        }

        // 2. Per-warp coalesced streaming load of 16 rows x 4 MXFP4 blocks (16 * 17 = 272 uint32_t -> 47 regs, 83.3% occ!).
        if (warp_valid) {
            const size_t kt_off = static_cast<size_t>(kt) * 68u;
            for (int idx = lane; idx < kMmaRowsPerWarp * 17; idx += 32) {
                const int rr = idx / 17;
                const int ww = idx - rr * 17;
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(
                    w_warp_base + static_cast<size_t>(rr) * row_stride + kt_off);
                s_w32[warp][rr][ww] = __ldcs(src32 + ww);
            }
        }
        __syncthreads();

        // 3. 4 MXFP4 blocks -> 8 Tensor Core `mma.m16n8k16` per active N-tile (exact FP16xFP16 -> FP32!).
        if (warp_valid) {
            const uint8_t* row_p0 = reinterpret_cast<const uint8_t*>(s_w32[warp][group]);
            const uint8_t* row_p1 = reinterpret_cast<const uint8_t*>(s_w32[warp][group + 8]);

#pragma unroll
            for (int bk = 0; bk < 4; ++bk) {
                const uint8_t* p0 = row_p0 + bk * kMxfp4BlockBytes;
                const uint8_t* p1 = row_p1 + bk * kMxfp4BlockBytes;
                const float sc0 = ue8m0_to_f32(p0[0]);
                const float sc1 = ue8m0_to_f32(p1[0]);

                const uint32_t b00 = p0[1 + 2 * t];
                const uint32_t b01 = p0[1 + 2 * t + 1];
                const uint32_t b02 = p0[1 + 2 * t + 8];
                const uint32_t b03 = p0[1 + 2 * t + 9];
                const uint32_t b10 = p1[1 + 2 * t];
                const uint32_t b11 = p1[1 + 2 * t + 1];
                const uint32_t b12 = p1[1 + 2 * t + 8];
                const uint32_t b13 = p1[1 + 2 * t + 9];

                uint32_t a_lo[4];
                a_lo[0] = e2m1x2_half2((b00 & 0xFu) | ((b01 & 0xFu) << 4));
                a_lo[1] = e2m1x2_half2((b10 & 0xFu) | ((b11 & 0xFu) << 4));
                a_lo[2] = e2m1x2_half2((b02 & 0xFu) | ((b03 & 0xFu) << 4));
                a_lo[3] = e2m1x2_half2((b12 & 0xFu) | ((b13 & 0xFu) << 4));

                uint32_t a_hi[4];
                a_hi[0] = e2m1x2_half2((b00 >> 4) | (b01 & 0xF0u));
                a_hi[1] = e2m1x2_half2((b10 >> 4) | (b11 & 0xF0u));
                a_hi[2] = e2m1x2_half2((b02 >> 4) | (b03 & 0xF0u));
                a_hi[3] = e2m1x2_half2((b12 >> 4) | (b13 & 0xF0u));

#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
                    const int base_m = nt * 8;
                    if (nt == 0 || cnt > base_m) {
                        uint32_t blo0 = 0u, blo1 = 0u, bhi0 = 0u, bhi1 = 0u;
                        if (base_m + group < cnt) {
                            const __half* xp = &s_x[base_m + group][bk * 32];
                            blo0 = *reinterpret_cast<const uint32_t*>(xp + 2 * t);
                            blo1 = *reinterpret_cast<const uint32_t*>(xp + 2 * t + 8);
                            bhi0 = *reinterpret_cast<const uint32_t*>(xp + 16 + 2 * t);
                            bhi1 = *reinterpret_cast<const uint32_t*>(xp + 16 + 2 * t + 8);
                        }
                        float tmp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma_f16_k16(tmp, a_lo, blo0, blo1);
                        mma_f16_k16(tmp, a_hi, bhi0, bhi1);
                        acc[nt][0] = fmaf(tmp[0], sc0, acc[nt][0]);
                        acc[nt][1] = fmaf(tmp[1], sc0, acc[nt][1]);
                        acc[nt][2] = fmaf(tmp[2], sc1, acc[nt][2]);
                        acc[nt][3] = fmaf(tmp[3], sc1, acc[nt][3]);
                    }
                }
            }
        }
        if (kt + 1 < kt_end) __syncthreads();
    }

    if (!warp_valid) return;

    auto emit_tile = [&](int col_base, const float (&acc)[4]) {
        const int c0 = col_base + 2 * t;
        const int c1 = c0 + 1;
        const int row0 = r0 + group;
        const int row1 = r0 + group + 8;
        if constexpr (!IS_W2) {
            if (c0 < cnt) {
                const size_t p0 = static_cast<size_t>(s_pair[c0]) * N;
                mid_out[p0 + row0] = __float2bfloat16(clamped_relu2_scalar(acc[0], clamp_scale, inv_clamp, true));
                mid_out[p0 + row1] = __float2bfloat16(clamped_relu2_scalar(acc[2], clamp_scale, inv_clamp, true));
            }
            if (c1 < cnt) {
                const size_t p1 = static_cast<size_t>(s_pair[c1]) * N;
                mid_out[p1 + row0] = __float2bfloat16(clamped_relu2_scalar(acc[1], clamp_scale, inv_clamp, true));
                mid_out[p1 + row1] = __float2bfloat16(clamped_relu2_scalar(acc[3], clamp_scale, inv_clamp, true));
            }
        } else {
            if (c0 < cnt) {
                const size_t t0 = static_cast<size_t>(s_tok[c0]) * N;
                const float w0 = s_rw[c0];
                atomicAdd(&y_lat_accum[t0 + row0], acc[0] * w0);
                atomicAdd(&y_lat_accum[t0 + row1], acc[2] * w0);
            }
            if (c1 < cnt) {
                const size_t t1 = static_cast<size_t>(s_tok[c1]) * N;
                const float w1 = s_rw[c1];
                atomicAdd(&y_lat_accum[t1 + row0], acc[1] * w1);
                atomicAdd(&y_lat_accum[t1 + row1], acc[3] * w1);
            }
        }
    };

#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        if (nt == 0 || cnt > nt * 8) emit_tile(nt * 8, acc[nt]);
    }
}

// Stage 5: Latent RMSNorm (n_lat = 768, 1 block per token, 256 threads -> 3 elements/thread).
__device__ void latent_rmsnorm_stage(
    int tok,
    int tid,
    const float* __restrict__ y_lat_accum,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_normed,
    int n_lat,
    float eps) {
    __shared__ float s_sum[8];
    const float* src = y_lat_accum + static_cast<size_t>(tok) * n_lat;
    float ss = 0.0f;
    for (int d = tid; d < n_lat; d += 256) {
        const float x = __bfloat162float(__float2bfloat16(src[d]));
        ss = fmaf(x, x, ss);
    }
    const float wsum = warp_reduce_sum(ss);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_sum[warp] = wsum;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_sum[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) s_sum[0] = tot;
    }
    __syncthreads();
    const float inv_rms = rsqrtf(s_sum[0] / static_cast<float>(n_lat) + eps);
    __nv_bfloat16* dst = y_normed + static_cast<size_t>(tok) * n_lat;
    for (int d = tid; d < n_lat; d += 256) {
        const float x = __bfloat162float(__float2bfloat16(src[d]));
        dst[d] = __float2bfloat16(x * inv_rms * norm_w[d]);
    }
}

__device__ __forceinline__ float lat_subwarp4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ void lat_ue8m0_from_amax(float amax, uint8_t& e8m0_out, float& inv_scale_out) {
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

__device__ __forceinline__ uint32_t lat_f32x4_to_e4m3x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float4 lat_bf16_round4(float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    const float2 fl = __bfloat1622float2(lo);
    const float2 fh = __bfloat1622float2(hi);
    return make_float4(fl.x, fl.y, fh.x, fh.y);
}

// Fused Latent RMSNorm + 128x4 swizzled MXFP8 quant for n_lat == 768 (96 threads = 3 warps, 8 elems/thread).
__device__ void latent_rmsnorm_quant_swz_768_stage(
    int tok,
    int tid,
    const float* __restrict__ y_lat_accum,
    const float* __restrict__ norm_w,
    uint32_t* __restrict__ q_u32,
    uint8_t* __restrict__ scale_swz,
    int num_tokens,
    float eps) {
    constexpr int kLat = 768;
    constexpr int kBlocks128 = kLat / 128;  // 6
    if (tok >= num_tokens) {
        if (tid < kBlocks128) {
            const size_t idx =
                (static_cast<size_t>(tok / 128) * kBlocks128 + tid) * 512u +
                static_cast<size_t>(tok % 32) * 16u +
                static_cast<size_t>((tok % 128) / 32) * 4u;
            *reinterpret_cast<uint32_t*>(scale_swz + idx) = 0u;
        }
        return;
    }

    __shared__ float s_sum[3];
    const int d = tid * 8;
    const float* src = y_lat_accum + static_cast<size_t>(tok) * kLat + d;
    const float4 x0 = lat_bf16_round4(*reinterpret_cast<const float4*>(src));
    const float4 x1 = lat_bf16_round4(*reinterpret_cast<const float4*>(src + 4));

    float ss = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, fmaf(x0.w, x0.w,
               fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, x1.w * x1.w)))))));
    ss = warp_reduce_sum(ss);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    const float tot = s_sum[0] + s_sum[1] + s_sum[2];
    const float inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(kLat)) + eps);

    const float4 nw0 = __ldg(reinterpret_cast<const float4*>(norm_w + d));
    const float4 nw1 = __ldg(reinterpret_cast<const float4*>(norm_w + d + 4));
    const float4 y0 = lat_bf16_round4(make_float4(
        x0.x * inv_rms * nw0.x, x0.y * inv_rms * nw0.y,
        x0.z * inv_rms * nw0.z, x0.w * inv_rms * nw0.w));
    const float4 y1 = lat_bf16_round4(make_float4(
        x1.x * inv_rms * nw1.x, x1.y * inv_rms * nw1.y,
        x1.z * inv_rms * nw1.z, x1.w * inv_rms * nw1.w));

    float amax = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                       fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    amax = lat_subwarp4_max(amax);
    uint8_t e8 = 0;
    float inv_s = 0.0f;
    lat_ue8m0_from_amax(amax, e8, inv_s);
    const uint32_t q0 = lat_f32x4_to_e4m3x4(y0.x * inv_s, y0.y * inv_s, y0.z * inv_s, y0.w * inv_s);
    const uint32_t q1 = lat_f32x4_to_e4m3x4(y1.x * inv_s, y1.y * inv_s, y1.z * inv_s, y1.w * inv_s);
    *reinterpret_cast<uint2*>(q_u32 + static_cast<size_t>(tok) * (kLat / 4) + tid * 2) = make_uint2(q0, q1);

    const int half_base = lane & 16;
    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), half_base + 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), half_base + 4);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), half_base + 8);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(e8), half_base + 12);
    if ((lane & 15) == 0) {
        const int b = tid >> 4;
        const size_t idx =
            (static_cast<size_t>(tok / 128) * kBlocks128 + b) * 512u +
            static_cast<size_t>(tok % 32) * 16u +
            static_cast<size_t>((tok % 128) / 32) * 4u;
        *reinterpret_cast<uint32_t*>(scale_swz + idx) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kRouterThreads) void latent_moe_router_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_experts,
    int top_k,
    float routed_scale) {
    latent_moe_router_topk_stage(
        blockIdx.x, threadIdx.x, logits, router_biases, topk_ids, topk_weights, num_experts, top_k, routed_scale);
}

extern "C" __global__ __launch_bounds__(256) void clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    __nv_bfloat16* __restrict__ y_out,
    int64_t num_elements,
    float clamp_scale,
    float inv_clamp,
    bool round_before_sq) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    clamped_relu2_stage(idx, x_in, y_out, num_elements, clamp_scale, inv_clamp, round_before_sq);
}

extern "C" __global__ __launch_bounds__(256) void mxfp4_nongated_w1_clamped_relu2_kernel(
    const uint8_t* const* __restrict__ expert_blobs,
    const int32_t* __restrict__ tok_idx,
    const __nv_bfloat16* __restrict__ h_lat,
    __nv_bfloat16* __restrict__ mid_out,
    int n_lat,
    int n_ff,
    float clamp_scale,
    float inv_clamp) {
    const int active_idx = blockIdx.y;
    const __nv_bfloat16* x_row = h_lat + static_cast<size_t>(tok_idx[active_idx]) * n_lat;
    mxfp4_w1_body(active_idx, blockIdx.x, threadIdx.x, expert_blobs[active_idx], x_row, mid_out,
                  n_lat, n_ff, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(kW2Threads) void mxfp4_nongated_w2_accum_kernel(
    const uint8_t* const* __restrict__ expert_blobs,
    size_t w2_offset,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int n_lat,
    int n_ff) {
    const int active_idx = blockIdx.y;
    mxfp4_w2_body(active_idx, blockIdx.x, threadIdx.x, expert_blobs[active_idx], w2_offset,
                  tok_idx[active_idx], weights[active_idx], mid_in, y_lat_accum, n_lat, n_ff);
}

extern "C" __global__ __launch_bounds__(256) void mxfp4_nongated_w1_indexed_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ h_lat,
    __nv_bfloat16* __restrict__ mid_out,
    int top_k,
    int n_lat,
    int n_ff,
    float clamp_scale,
    float inv_clamp) {
    const int active_idx = blockIdx.y;
    const int tok = active_idx / top_k;
    const int32_t eid = topk_ids[active_idx];
    const __nv_bfloat16* x_row = h_lat + static_cast<size_t>(tok) * n_lat;
    mxfp4_w1_body<true>(active_idx, blockIdx.x, threadIdx.x, layer_expert_table[eid], x_row, mid_out,
                        n_lat, n_ff, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(kW2Threads) void mxfp4_nongated_w2_indexed_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    size_t w2_offset,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int top_k,
    int n_lat,
    int n_ff) {
    const int active_idx = blockIdx.y;
    const int tok = active_idx / top_k;
    const int32_t eid = topk_ids[active_idx];
    mxfp4_w2_body<false, true>(active_idx, blockIdx.x, threadIdx.x, layer_expert_table[eid], w2_offset,
                               tok, topk_weights[active_idx], mid_in, y_lat_accum, n_lat, n_ff);
}

extern "C" __global__ __launch_bounds__(kW2Threads) void mxfp4_nongated_w2_indexed_det_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    size_t w2_offset,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ partial_pairs,
    int top_k,
    int n_lat,
    int n_ff) {
    const int active_idx = blockIdx.y;
    const int32_t eid = topk_ids[active_idx];
    mxfp4_w2_body<true, true>(active_idx, blockIdx.x, threadIdx.x, layer_expert_table[eid], w2_offset,
                              0, topk_weights[active_idx], mid_in, partial_pairs, n_lat, n_ff);
}

extern "C" __global__ __launch_bounds__(256) void latent_rmsnorm_kernel(
    const float* __restrict__ y_lat_accum,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ y_normed,
    int n_lat,
    float eps) {
    latent_rmsnorm_stage(blockIdx.x, threadIdx.x, y_lat_accum, norm_w, y_normed, n_lat, eps);
}

extern "C" __global__ __launch_bounds__(kMaxExperts) void latent_moe_group_tiles_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int num_tokens,
    int top_k,
    int num_experts,
    int tile_m,
    int32_t* __restrict__ tile_eid,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_cnt,
    int32_t* __restrict__ d_n_tiles,
    int32_t* __restrict__ sorted_tok,
    int32_t* __restrict__ sorted_pair,
    float* __restrict__ sorted_w,
    int32_t* __restrict__ exp_start,
    int32_t* __restrict__ exp_cnt) {
    latent_moe_group_tiles_stage(
        threadIdx.x, topk_ids, topk_weights, num_tokens, top_k, num_experts, tile_m,
        tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_tok, sorted_pair, sorted_w,
        exp_start, exp_cnt);
}

extern "C" __global__ __launch_bounds__(kMmaThreads) void mxfp4_grouped_mma_w1_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const __nv_bfloat16* __restrict__ h_lat,
    __nv_bfloat16* __restrict__ mid_out,
    int n_ff,
    int n_lat,
    float clamp_scale,
    float inv_clamp) {
    mxfp4_grouped_mma_stage<false, kMoeDecodeTileM>(
        blockIdx.x, blockIdx.y, 0, 1, threadIdx.x, layer_expert_table, 0u,
        tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_tok, sorted_pair, nullptr,
        h_lat, mid_out, nullptr, n_ff, n_lat, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(kMmaThreads) void mxfp4_grouped_mma_w2_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    size_t w2_offset,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_w,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int n_lat,
    int n_ff) {
    mxfp4_grouped_mma_stage<true, kMoeDecodeTileM>(
        blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z, threadIdx.x, layer_expert_table, w2_offset,
        tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_tok, sorted_pair, sorted_w,
        mid_in, nullptr, y_lat_accum, n_lat, n_ff, 0.0f, 0.0f);
}

extern "C" __global__ __launch_bounds__(kMmaThreads) void mxfp4_grouped_mma_w1_m32_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const __nv_bfloat16* __restrict__ h_lat,
    __nv_bfloat16* __restrict__ mid_out,
    int n_ff,
    int n_lat,
    float clamp_scale,
    float inv_clamp) {
    mxfp4_grouped_mma_stage<false, 32>(
        blockIdx.x, blockIdx.y, 0, 1, threadIdx.x, layer_expert_table, 0u,
        tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_tok, sorted_pair, nullptr,
        h_lat, mid_out, nullptr, n_ff, n_lat, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(kMmaThreads) void mxfp4_grouped_mma_w2_m32_kernel(
    const uint8_t* const* __restrict__ layer_expert_table,
    size_t w2_offset,
    const int32_t* __restrict__ tile_eid,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_cnt,
    const int32_t* __restrict__ d_n_tiles,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_pair,
    const float* __restrict__ sorted_w,
    const __nv_bfloat16* __restrict__ mid_in,
    float* __restrict__ y_lat_accum,
    int n_lat,
    int n_ff) {
    mxfp4_grouped_mma_stage<true, 32>(
        blockIdx.x, blockIdx.y, blockIdx.z, gridDim.z, threadIdx.x, layer_expert_table, w2_offset,
        tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_tok, sorted_pair, sorted_w,
        mid_in, nullptr, y_lat_accum, n_lat, n_ff, 0.0f, 0.0f);
}

void launch_latent_moe_router_topk(
    const float* logits,
    const float* router_biases,
    int32_t* topk_ids,
    float* topk_weights,
    int num_tokens,
    int num_experts,
    int top_k,
    float routed_scale,
    cudaStream_t stream) {
    if (num_tokens <= 0 || num_experts <= 0 || top_k <= 0) return;
    latent_moe_router_topk_kernel<<<num_tokens, kRouterThreads, 0, stream>>>(
        logits, router_biases, topk_ids, topk_weights, num_experts, top_k, routed_scale);
}

void launch_clamped_relu2(
    const __nv_bfloat16* x_in,
    __nv_bfloat16* y_out,
    int64_t num_elements,
    float clamp_scale,
    bool round_before_sq,
    cudaStream_t stream) {
    if (num_elements <= 0) return;
    const int grid = static_cast<int>((num_elements + 255) / 256);
    clamped_relu2_kernel<<<grid, 256, 0, stream>>>(
        x_in, y_out, num_elements, clamp_scale, 1.0f / clamp_scale, round_before_sq);
}

void launch_mxfp4_nongated_w1_clamped_relu2(
    const uint8_t* const* expert_blobs,
    const int32_t* tok_idx,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_out,
    int n_active,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream) {
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_ff + kW1RowsPerCta - 1) / kW1RowsPerCta, n_active);
    mxfp4_nongated_w1_clamped_relu2_kernel<<<grid, 256, 0, stream>>>(
        expert_blobs, tok_idx, h_lat, mid_out, n_lat, n_ff, clamp_scale, 1.0f / clamp_scale);
}

void launch_mxfp4_nongated_w2_accum(
    const uint8_t* const* expert_blobs,
    size_t w2_offset,
    const int32_t* tok_idx,
    const float* weights,
    const __nv_bfloat16* mid_in,
    float* y_lat_accum,
    int n_active,
    int n_lat,
    int n_ff,
    cudaStream_t stream) {
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_lat + kW2RowsPerCta - 1) / kW2RowsPerCta, n_active);
    mxfp4_nongated_w2_accum_kernel<<<grid, kW2Threads, 0, stream>>>(
        expert_blobs, w2_offset, tok_idx, weights, mid_in, y_lat_accum, n_lat, n_ff);
}

void launch_mxfp4_nongated_w1_indexed(
    const uint8_t* const* layer_expert_table,
    const int32_t* topk_ids,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_out,
    int num_tokens,
    int top_k,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream) {
    const int n_active = num_tokens * top_k;
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_ff + kW1RowsPerCta - 1) / kW1RowsPerCta, n_active);
    mxfp4_nongated_w1_indexed_kernel<<<grid, 256, 0, stream>>>(
        layer_expert_table, topk_ids, h_lat, mid_out, top_k, n_lat, n_ff, clamp_scale, 1.0f / clamp_scale);
}

void launch_mxfp4_nongated_w2_indexed(
    const uint8_t* const* layer_expert_table,
    size_t w2_offset,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* mid_in,
    float* y_lat_accum,
    int num_tokens,
    int top_k,
    int n_lat,
    int n_ff,
    cudaStream_t stream) {
    const int n_active = num_tokens * top_k;
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_lat + kW2RowsPerCta - 1) / kW2RowsPerCta, n_active);
    launch_pdl_kernel(
        mxfp4_nongated_w2_indexed_kernel, grid, dim3(kW2Threads), stream,
        layer_expert_table, w2_offset, topk_ids, topk_weights, mid_in, y_lat_accum, top_k, n_lat, n_ff);
}

void launch_mxfp4_nongated_w2_indexed_det(
    const uint8_t* const* layer_expert_table,
    size_t w2_offset,
    const int32_t* topk_ids,
    const float* topk_weights,
    const __nv_bfloat16* mid_in,
    float* partial_pairs,
    int num_tokens,
    int top_k,
    int n_lat,
    int n_ff,
    cudaStream_t stream) {
    const int n_active = num_tokens * top_k;
    if (n_active <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_lat + kW2RowsPerCta - 1) / kW2RowsPerCta, n_active);
    launch_pdl_kernel(
        mxfp4_nongated_w2_indexed_det_kernel, grid, dim3(kW2Threads), stream,
        layer_expert_table, w2_offset, topk_ids, topk_weights, mid_in, partial_pairs, top_k, n_lat, n_ff);
}

void launch_latent_rmsnorm(
    const float* y_lat_accum,
    const float* norm_w,
    __nv_bfloat16* y_normed,
    int num_tokens,
    int n_lat,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || n_lat <= 0) return;
    latent_rmsnorm_kernel<<<num_tokens, 256, 0, stream>>>(y_lat_accum, norm_w, y_normed, n_lat, eps);
}

extern "C" __global__ __launch_bounds__(96, 4) void latent_rmsnorm_quant_swz_768_kernel(
    const float* __restrict__ y_lat_accum,
    const float* __restrict__ norm_w,
    uint32_t* __restrict__ q_u32,
    uint8_t* __restrict__ scale_swz,
    int num_tokens,
    float eps) {
    latent_rmsnorm_quant_swz_768_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        y_lat_accum, norm_w, q_u32, scale_swz, num_tokens, eps);
}

void launch_latent_rmsnorm_quant_swz(
    const float* y_lat_accum,
    const float* norm_w,
    uint8_t* q_fp8,
    uint8_t* scale_swz,
    int num_tokens,
    int n_lat,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || n_lat != 768 || q_fp8 == nullptr || scale_swz == nullptr) return;
    const int m_pad = ((num_tokens + 127) / 128) * 128;
    latent_rmsnorm_quant_swz_768_kernel<<<m_pad, 96, 0, stream>>>(
        y_lat_accum, norm_w, reinterpret_cast<uint32_t*>(q_fp8), scale_swz, num_tokens, eps);
}

void launch_latent_moe_group_tiles(
    const int32_t* topk_ids,
    const float* topk_weights,
    int num_tokens,
    int top_k,
    int num_experts,
    int tile_m,
    int32_t* tile_eid,
    int32_t* tile_start,
    int32_t* tile_cnt,
    int32_t* d_n_tiles,
    int32_t* sorted_tok,
    int32_t* sorted_pair,
    float* sorted_w,
    cudaStream_t stream,
    int32_t* exp_start,
    int32_t* exp_cnt) {
    if (num_tokens <= 0 || top_k <= 0 || num_experts <= 0) return;
    latent_moe_group_tiles_kernel<<<1, kMaxExperts, 0, stream>>>(
        topk_ids, topk_weights, num_tokens, top_k, num_experts, tile_m,
        tile_eid, tile_start, tile_cnt, d_n_tiles, sorted_tok, sorted_pair, sorted_w,
        exp_start, exp_cnt);
}

void launch_mxfp4_grouped_w1_mma(
    const uint8_t* const* layer_expert_table,
    const int32_t* tile_eid,
    const int32_t* tile_start,
    const int32_t* tile_cnt,
    const int32_t* d_n_tiles,
    const int32_t* sorted_tok,
    const int32_t* sorted_pair,
    const __nv_bfloat16* h_lat,
    __nv_bfloat16* mid_out,
    int max_tiles,
    int tile_m,
    int n_lat,
    int n_ff,
    float clamp_scale,
    cudaStream_t stream) {
    if (max_tiles <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const dim3 grid((n_ff + kMmaRowsPerCta - 1) / kMmaRowsPerCta, max_tiles);
    if (tile_m >= kMoePrefillTileM) {
        mxfp4_grouped_mma_w1_m32_kernel<<<grid, kMmaThreads, 0, stream>>>(
            layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, h_lat, mid_out, n_ff, n_lat, clamp_scale, 1.0f / clamp_scale);
    } else {
        mxfp4_grouped_mma_w1_kernel<<<grid, kMmaThreads, 0, stream>>>(
            layer_expert_table, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, h_lat, mid_out, n_ff, n_lat, clamp_scale, 1.0f / clamp_scale);
    }
}

void launch_mxfp4_grouped_w2_mma(
    const uint8_t* const* layer_expert_table,
    size_t w2_offset,
    const int32_t* tile_eid,
    const int32_t* tile_start,
    const int32_t* tile_cnt,
    const int32_t* d_n_tiles,
    const int32_t* sorted_tok,
    const int32_t* sorted_pair,
    const float* sorted_w,
    const __nv_bfloat16* mid_in,
    float* y_lat_accum,
    int max_tiles,
    int tile_m,
    int n_lat,
    int n_ff,
    cudaStream_t stream) {
    if (max_tiles <= 0 || n_lat <= 0 || n_ff <= 0) return;
    const int k_splits = (max_tiles <= 160 && n_ff >= 512) ? 4 : 1;
    const dim3 grid((n_lat + kMmaRowsPerCta - 1) / kMmaRowsPerCta, max_tiles, k_splits);
    if (tile_m >= kMoePrefillTileM) {
        mxfp4_grouped_mma_w2_m32_kernel<<<grid, kMmaThreads, 0, stream>>>(
            layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, sorted_w, mid_in, y_lat_accum, n_lat, n_ff);
    } else {
        mxfp4_grouped_mma_w2_kernel<<<grid, kMmaThreads, 0, stream>>>(
            layer_expert_table, w2_offset, tile_eid, tile_start, tile_cnt, d_n_tiles,
            sorted_tok, sorted_pair, sorted_w, mid_in, y_lat_accum, n_lat, n_ff);
    }
}

}  // namespace basalt::models::nemochonk
