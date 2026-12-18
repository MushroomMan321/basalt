// src/models/nemochonk/kernels/gdp_rank3.cu - Rank-3 Householder Gated Delta Product + conv1d(k=4) + Mamba-2 gated RMSNorm.
//
// Geometry: n_heads=24, qk_dim=128, v_dim=64, num_householder=3, conv_k=4.
// State S_h [64, 128] FP32 is tiled across 1 block per head (256 threads = 64 rows x 4 threads/row,
// 32 floats/thread in registers -> zero spills across all 3 Householder reflections and window tokens).
#include "models/nemochonk/kernels/gdp_rank3.hpp"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kQkDim = 128;
constexpr int kVDim = 64;
constexpr int kNumHH = 3;
constexpr int kThreadsPerRow = 4;
constexpr int kBlockThreads = kVDim * kThreadsPerRow;  // 256 threads
constexpr int kElemsPerThread = kQkDim / kThreadsPerRow;  // 32 floats/thread
constexpr int kConvThreads = 128;
constexpr int kWarpStepWarps = 8;  // 8 warps/CTA x 8 CTAs/head x 24 heads = 192 CTAs (2x less L2 traffic, 100% SMs!)

__device__ __forceinline__ float4 bf16x4_u2_to_f4(uint2 raw) {
    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ float dot4_f4(float4 a, float4 b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float row4_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Causal depthwise conv1d (k=4) + SiLU stage: 1 thread per channel across d_conv=16896.
__device__ void gdp_conv1d_silu_stage(
    int ch,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    int d_conv) {
    if (ch >= d_conv) return;
    const float w0 = __bfloat162float(conv_w[static_cast<size_t>(ch) * 4 + 0]);
    const float w1 = __bfloat162float(conv_w[static_cast<size_t>(ch) * 4 + 1]);
    const float w2 = __bfloat162float(conv_w[static_cast<size_t>(ch) * 4 + 2]);
    const float w3 = __bfloat162float(conv_w[static_cast<size_t>(ch) * 4 + 3]);

    __nv_bfloat16* st = conv_state + static_cast<size_t>(ch) * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < num_tokens; ++t) {
        const float xt = __bfloat162float(x_in[static_cast<size_t>(t) * d_conv + ch]);
        const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, xt * w3)));
        y_out[static_cast<size_t>(t) * d_conv + ch] = __float2bfloat16(silu_f(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + (static_cast<size_t>(t) * d_conv + ch) * 3;
            snap[0] = __float2bfloat16(s0);
            snap[1] = __float2bfloat16(s1);
            snap[2] = __float2bfloat16(s2);
        }
    }
    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

// Rank-3 Householder GDP state update + Mamba-2 gated RMSNorm stage (1 block per head).
__device__ void gdp_rank3_step_stage(
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int n_heads,
    float norm_eps) {
    __shared__ float sk[kNumHH][kQkDim];
    __shared__ float sq[kQkDim];
    __shared__ float sv[kNumHH][kVDim];
    __shared__ float s_gated[kVDim];
    __shared__ float s_norm_reduce[4];
    __shared__ float s_decay;
    __shared__ float s_beta[kNumHH];

    const int v_row = tid / kThreadsPerRow;   // 0..63
    const int k_lane = tid % kThreadsPerRow;  // 0..3
    const int k_base = k_lane * kElemsPerThread;

    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int v_tot = n_heads * kNumHH * kVDim;
    const int d_conv = q_dim + k_dim + v_tot;

    // Load this thread's 32 floats of S_h[v_row, k_base..k_base+31] into registers.
    float* s_ptr = ssm_state + (static_cast<size_t>(head) * kVDim + v_row) * kQkDim + k_base;
    float s_reg[kElemsPerThread];
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        s_reg[i] = s_ptr[i];
    }

    const float neg_exp_a = -expf(a_log[head]);
    const float dt_b = dt_bias[head];
    const float q_scale = 0.08838834764831845f;  // 128^-0.5

    for (int t = 0; t < num_tokens; ++t) {
        const __nv_bfloat16* row_qkv = qkv_silu + static_cast<size_t>(t) * d_conv;

        // 1. Load q, k_0..2, and v_0..2 into shared memory, and compute decay/beta gates in FP32.
        if (tid < kQkDim) {
            sq[tid] = __bfloat162float(row_qkv[static_cast<size_t>(head) * kQkDim + tid]);
            const __nv_bfloat16* k_head = row_qkv + q_dim + static_cast<size_t>(head) * (kNumHH * kQkDim);
#pragma unroll
            for (int r = 0; r < kNumHH; ++r) {
                sk[r][tid] = __bfloat162float(k_head[r * kQkDim + tid]);
            }
        }
        if (tid < kNumHH * kVDim) {
            const int r = tid / kVDim;
            const int vi = tid % kVDim;
            const __nv_bfloat16* v_head = row_qkv + q_dim + k_dim + static_cast<size_t>(head) * (kNumHH * kVDim);
            sv[r][vi] = __bfloat162float(v_head[r * kVDim + vi]);
        }
        if (tid == 0) {
            const float d_val = __bfloat162float(decay_raw[static_cast<size_t>(t) * n_heads + head]);
            s_decay = expf(neg_exp_a * softplus_f(d_val + dt_b));
        }
        if (tid < kNumHH) {
            const float b_val = __bfloat162float(beta_raw[(static_cast<size_t>(t) * n_heads + head) * kNumHH + tid]);
            s_beta[tid] = sigmoid_f(b_val);
        }
        __syncthreads();

        // 2. L2-normalize q (with 128^-0.5 scale) and k_0..2 using first 4 warps (1 warp per 128-vec).
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (warp < 4) {
            float* vec = (warp == 3) ? sq : sk[warp];
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = vec[lane + j * 32];
                ss = fmaf(x, x, ss);
            }
            const float inv = rsqrtf(warp_reduce_sum(ss) + 1e-6f) * ((warp == 3) ? q_scale : 1.0f);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                vec[lane + j * 32] *= inv;
            }
        }
        __syncthreads();

        // 3. Step 0: apply token decay ONCE.
        const float dec = s_decay;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            s_reg[i] *= dec;
        }

        // 4. Three sequential Householder rank-1 updates (zero decay on r=1, 2).
#pragma unroll
        for (int r = 0; r < kNumHH; ++r) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < kElemsPerThread; ++i) {
                dot = fmaf(s_reg[i], sk[r][k_base + i], dot);
            }
            const float sk_val = row4_reduce_sum(dot);
            const float delta = s_beta[r] * (sv[r][v_row] - sk_val);
#pragma unroll
            for (int i = 0; i < kElemsPerThread; ++i) {
                s_reg[i] = fmaf(delta, sk[r][k_base + i], s_reg[i]);
            }
        }

        // 5. Readout ONCE after r=2, apply Mamba-2 SiLU gate BEFORE group RMSNorm (`norm_before_gate=False`).
        float o_dot = 0.0f;
#pragma unroll
        for (int i = 0; i < kElemsPerThread; ++i) {
            o_dot = fmaf(s_reg[i], sq[k_base + i], o_dot);
        }
        const float o_val = row4_reduce_sum(o_dot);
        if (k_lane == 0) {
            const float z_val = __bfloat162float(
                z_gate[(static_cast<size_t>(t) * n_heads + head) * kVDim + v_row]);
            s_gated[v_row] = o_val * silu_f(z_val);
        }
        __syncthreads();

        // Group RMSNorm over v_dim = 64 elements (2 warps)
        if (tid < kVDim) {
            const float gv = s_gated[tid];
            const float wsum = warp_reduce_sum(gv * gv);
            if (lane == 0) s_norm_reduce[warp] = wsum;
        }
        __syncthreads();

        if (tid < kVDim) {
            const float inv_rms = rsqrtf((s_norm_reduce[0] + s_norm_reduce[1]) * (1.0f / static_cast<float>(kVDim)) + norm_eps);
            const float w_o = o_norm_w[static_cast<size_t>(head) * kVDim + tid];
            out[(static_cast<size_t>(t) * n_heads + head) * kVDim + tid] =
                __float2bfloat16(s_gated[tid] * inv_rms * w_o);
        }

        // Optional 4-slot MTP rollback snapshot of S_h after token t
        if (ssm_snapshots != nullptr) {
            float* snap_ptr = ssm_snapshots +
                ((static_cast<size_t>(t) * n_heads + head) * kVDim + v_row) * kQkDim + k_base;
#pragma unroll
            for (int i = 0; i < kElemsPerThread; ++i) {
                snap_ptr[i] = s_reg[i];
            }
        }
        __syncthreads();
    }

    // Write final FP32 SSM state back to global memory.
#pragma unroll
    for (int i = 0; i < kElemsPerThread; ++i) {
        s_ptr[i] = s_reg[i];
    }
}

// Strided causal depthwise conv1d (k=4) + SiLU reading directly from fused gdp_in_buf [T, in_stride].
__device__ void gdp_conv1d_silu_strided_stage(
    int ch,
    const __nv_bfloat16* __restrict__ x_in,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    int d_conv) {
    if (ch >= d_conv) return;
    const float4 w = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(ch) * 4));
    __nv_bfloat16* st = conv_state + static_cast<size_t>(ch) * 3;
    float s0 = __bfloat162float(st[0]);
    float s1 = __bfloat162float(st[1]);
    float s2 = __bfloat162float(st[2]);

    for (int t = 0; t < num_tokens; ++t) {
        const float xt = __bfloat162float(x_in[static_cast<size_t>(t) * in_stride + ch]);
        const float acc = fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xt * w.w)));
        y_out[static_cast<size_t>(t) * d_conv + ch] = __float2bfloat16(acc / (1.0f + __expf(-acc)));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + (static_cast<size_t>(t) * d_conv + ch) * 3;
            snap[0] = __float2bfloat16(s0);
            snap[1] = __float2bfloat16(s1);
            snap[2] = __float2bfloat16(s2);
        }
    }
    st[0] = __float2bfloat16(s0);
    st[1] = __float2bfloat16(s1);
    st[2] = __float2bfloat16(s2);
}

// Parallel per-(head, tok) L2-norm of q/k[0..2] + decay/beta gate prep + head-major [head, T, ...] staging for prefill!
__device__ void gdp_l2norm_prep_stage(
    int head,
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ vz_hm,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    const int warp = tid >> 5;  // 0: q, 1: k0, 2: k1, 3: k2
    const int lane = tid & 31;
    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int z_dim = n_heads * kVDim;
    const __nv_bfloat16* row_qkv = qkv_silu + static_cast<size_t>(tok) * d_conv;

    const __nv_bfloat16* src = (warp == 0)
        ? (row_qkv + static_cast<size_t>(head) * kQkDim)
        : (row_qkv + q_dim + (static_cast<size_t>(head) * kNumHH + (warp - 1)) * kQkDim);
    const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
    const float4 v = bf16x4_u2_to_f4(raw);
    const float ss = warp_reduce_sum(dot4_f4(v, v));
    const float scale = (warp == 0) ? 0.08838834764831845f : 1.0f;
    const float inv = rsqrtf(ss + 1e-6f) * scale;

    // Head-major [head, T, 4, 128] so gdp_rank3_warp_step_hm reads 100% contiguous L1-cached data across t!
    const size_t ht = static_cast<size_t>(head) * num_tokens + tok;
    float* dst = qk_norm_f32 + (ht * 4 + warp) * kQkDim + lane * 4;
    *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);

    // Pack v[0..2] (warps 0..2) and z (warp 3) into head-major vz_hm[head, T, 4, 64] (2 BF16/lane = uint32_t!).
    const __nv_bfloat16* in_row = gdp_in_buf + static_cast<size_t>(tok) * in_stride;
    const __nv_bfloat16* vz_src = (warp < kNumHH)
        ? (row_qkv + q_dim + k_dim + (static_cast<size_t>(head) * kNumHH + warp) * kVDim)
        : (in_row + d_conv + static_cast<size_t>(head) * kVDim);
    __nv_bfloat16* vz_dst = vz_hm + (ht * 4 + warp) * kVDim;
    *reinterpret_cast<uint32_t*>(vz_dst + lane * 2) = *reinterpret_cast<const uint32_t*>(vz_src + lane * 2);

    if (tid == 0) {
        const float d_val = __bfloat162float(in_row[d_conv + z_dim + head]);
        const float dec = expf(-expf(a_log[head]) * softplus_f(d_val + dt_bias[head]));
        const __nv_bfloat16* b_ptr = in_row + d_conv + z_dim + n_heads + head * kNumHH;
        const float b0 = sigmoid_f(__bfloat162float(b_ptr[0]));
        const float b1 = sigmoid_f(__bfloat162float(b_ptr[1]));
        const float b2 = sigmoid_f(__bfloat162float(b_ptr[2]));
        *reinterpret_cast<float4*>(gates_f32 + ht * 4) = make_float4(dec, b0, b1, b2);
    }
}

// Fused conv1d + SiLU + L2-norm + decay/beta for small decode windows (T <= 4): 1 block/head, 256 threads!
__device__ void gdp_conv1d_l2norm_fused_stage(
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ qkv_silu,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    __shared__ float sqk[4][kQkDim];  // [0]=q, [1..3]=k0..k2
    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int z_dim = n_heads * kVDim;

    const float neg_exp_a = -expf(a_log[head]);
    const float dt_b = dt_bias[head];

    auto step_conv_ch = [&](int ch, int t) -> float {
        const float4 w = bf16x4_u2_to_f4(*reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(ch) * 4));
        __nv_bfloat16* st = conv_state + static_cast<size_t>(ch) * 3;
        const float s0 = __bfloat162float(st[0]);
        const float s1 = __bfloat162float(st[1]);
        const float s2 = __bfloat162float(st[2]);
        const float xt = __bfloat162float(gdp_in_buf[static_cast<size_t>(t) * in_stride + ch]);
        const float out_v = __bfloat162float(__float2bfloat16(silu_f(fmaf(s0, w.x, fmaf(s1, w.y, fmaf(s2, w.z, xt * w.w))))));
        st[0] = __float2bfloat16(s1);
        st[1] = __float2bfloat16(s2);
        st[2] = __float2bfloat16(xt);
        if (conv_snapshots != nullptr) {
            __nv_bfloat16* snap = conv_snapshots + (static_cast<size_t>(t) * d_conv + ch) * 3;
            snap[0] = __float2bfloat16(s1);
            snap[1] = __float2bfloat16(s2);
            snap[2] = __float2bfloat16(xt);
        }
        return out_v;
    };

    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int t = 0; t < num_tokens; ++t) {
        if (tid < kQkDim) {
            sqk[0][tid] = step_conv_ch(head * kQkDim + tid, t);
            const int k_base = q_dim + head * (kNumHH * kQkDim);
#pragma unroll
            for (int r = 0; r < kNumHH; ++r) {
                sqk[1 + r][tid] = step_conv_ch(k_base + r * kQkDim + tid, t);
            }
        }
        if (tid < kNumHH * kVDim) {
            const int v_ch = q_dim + k_dim + head * (kNumHH * kVDim) + tid;
            const float vv = step_conv_ch(v_ch, t);
            qkv_silu[static_cast<size_t>(t) * d_conv + v_ch] = __float2bfloat16(vv);
        }
        if (tid == 0) {
            const __nv_bfloat16* in_row = gdp_in_buf + static_cast<size_t>(t) * in_stride;
            const float d_val = __bfloat162float(in_row[d_conv + z_dim + head]);
            const float dec = expf(neg_exp_a * softplus_f(d_val + dt_b));
            const __nv_bfloat16* b_ptr = in_row + d_conv + z_dim + n_heads + head * kNumHH;
            *reinterpret_cast<float4*>(gates_f32 + (static_cast<size_t>(t) * n_heads + head) * 4) =
                make_float4(dec, sigmoid_f(__bfloat162float(b_ptr[0])),
                            sigmoid_f(__bfloat162float(b_ptr[1])),
                            sigmoid_f(__bfloat162float(b_ptr[2])));
        }
        __syncthreads();

        if (warp < 4) {
            const float4 v = *reinterpret_cast<const float4*>(&sqk[warp][lane * 4]);
            const float ss = warp_reduce_sum(dot4_f4(v, v));
            const float scale = (warp == 0) ? 0.08838834764831845f : 1.0f;
            const float inv = rsqrtf(ss + 1e-6f) * scale;
            float* dst = qk_norm_f32 + ((static_cast<size_t>(t) * n_heads + head) * 4 + warp) * kQkDim + lane * 4;
            *reinterpret_cast<float4*>(dst) = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
        if (t + 1 < num_tokens) __syncthreads();
    }
}

// Zero-sync warp-per-vrow rank-3 Householder state update!
// Grid = (n_heads=24, 16) = 384 CTAs across all 188 SMs; 4 warps/CTA -> 1 warp per v_row, 32 lanes x float4 = 128 K!
__device__ void gdp_rank3_warp_step_stage(
    int head,
    int v_chunk,
    int tid,
    const float* __restrict__ qk_norm_f32,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ gates_f32,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_row = v_chunk * kWarpStepWarps + warp;
    if (v_row >= kVDim) return;

    const int q_dim = n_heads * kQkDim;
    const int k_dim = n_heads * kNumHH * kQkDim;
    const int v_base_head = q_dim + k_dim + head * (kNumHH * kVDim);
    const int z_off = d_conv + head * kVDim + v_row;

    float4* s_ptr = reinterpret_cast<float4*>(
        ssm_state + (static_cast<size_t>(head) * kVDim + v_row) * kQkDim + lane * 4);
    float4 s = *s_ptr;

    for (int t = 0; t < num_tokens; ++t) {
        const float4 g = __ldg(reinterpret_cast<const float4*>(gates_f32 + (static_cast<size_t>(t) * n_heads + head) * 4));
        const float dec = g.x;
        const float beta[3] = {g.y, g.z, g.w};

        s.x *= dec;
        s.y *= dec;
        s.z *= dec;
        s.w *= dec;

        const float* qk_t = qk_norm_f32 + (static_cast<size_t>(t) * n_heads + head) * (4 * kQkDim);
        const __nv_bfloat16* v_t = qkv_silu + static_cast<size_t>(t) * d_conv + v_base_head;

#pragma unroll
        for (int r = 0; r < kNumHH; ++r) {
            const float4 kr = __ldg(reinterpret_cast<const float4*>(qk_t + (1 + r) * kQkDim + lane * 4));
            const float sk_val = warp_reduce_sum(dot4_f4(s, kr));
            const float vr = __bfloat162float(__ldg(v_t + r * kVDim + v_row));
            const float delta = beta[r] * (vr - sk_val);
            s.x = fmaf(delta, kr.x, s.x);
            s.y = fmaf(delta, kr.y, s.y);
            s.z = fmaf(delta, kr.z, s.z);
            s.w = fmaf(delta, kr.w, s.w);
        }

        const float4 qv = __ldg(reinterpret_cast<const float4*>(qk_t + lane * 4));
        const float o_val = warp_reduce_sum(dot4_f4(s, qv));
        if (lane == 0) {
            const float z_val = __bfloat162float(__ldg(gdp_in_buf + static_cast<size_t>(t) * in_stride + z_off));
            gated_out_f32[(static_cast<size_t>(t) * n_heads + head) * kVDim + v_row] = o_val * silu_f(z_val);
        }

        if (ssm_snapshots != nullptr) {
            float4* snap_ptr = reinterpret_cast<float4*>(
                ssm_snapshots + ((static_cast<size_t>(t) * n_heads + head) * kVDim + v_row) * kQkDim + lane * 4);
            *snap_ptr = s;
        }
    }

    *s_ptr = s;
}

// Head-major contiguous zero-sync warp-per-vrow rank-3 Householder state update for prefill (T > 4)!
__device__ void gdp_rank3_warp_step_hm_stage(
    int head,
    int v_chunk,
    int tid,
    const float* __restrict__ qk_norm_hm,
    const __nv_bfloat16* __restrict__ vz_hm,
    const float* __restrict__ gates_hm,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int v_row = v_chunk * kWarpStepWarps + warp;
    if (v_row >= kVDim) return;

    float4* s_ptr = reinterpret_cast<float4*>(
        ssm_state + (static_cast<size_t>(head) * kVDim + v_row) * kQkDim + lane * 4);
    float4 s = *s_ptr;

    const size_t h_base = static_cast<size_t>(head) * num_tokens;
    for (int t = 0; t < num_tokens; ++t) {
        const size_t ht = h_base + t;
        const float* qk_t = qk_norm_hm + ht * (4 * kQkDim);
        const __nv_bfloat16* vz_t = vz_hm + ht * (4 * kVDim);

        // Issue all 4 float4 Q/K loads + gates + V/Z loads upfront in one parallel wave (collapses 4 serial latencies!).
        const float4 g = __ldg(reinterpret_cast<const float4*>(gates_hm + ht * 4));
        const float4 qv = __ldg(reinterpret_cast<const float4*>(qk_t + 0 * kQkDim + lane * 4));
        const float4 k0 = __ldg(reinterpret_cast<const float4*>(qk_t + 1 * kQkDim + lane * 4));
        const float4 k1 = __ldg(reinterpret_cast<const float4*>(qk_t + 2 * kQkDim + lane * 4));
        const float4 k2 = __ldg(reinterpret_cast<const float4*>(qk_t + 3 * kQkDim + lane * 4));
        const float v0 = __bfloat162float(__ldg(vz_t + 0 * kVDim + v_row));
        const float v1 = __bfloat162float(__ldg(vz_t + 1 * kVDim + v_row));
        const float v2 = __bfloat162float(__ldg(vz_t + 2 * kVDim + v_row));

        s.x *= g.x;
        s.y *= g.x;
        s.z *= g.x;
        s.w *= g.x;

        {
            const float delta = g.y * (v0 - warp_reduce_sum(dot4_f4(s, k0)));
            s.x = fmaf(delta, k0.x, s.x);
            s.y = fmaf(delta, k0.y, s.y);
            s.z = fmaf(delta, k0.z, s.z);
            s.w = fmaf(delta, k0.w, s.w);
        }
        {
            const float delta = g.z * (v1 - warp_reduce_sum(dot4_f4(s, k1)));
            s.x = fmaf(delta, k1.x, s.x);
            s.y = fmaf(delta, k1.y, s.y);
            s.z = fmaf(delta, k1.z, s.z);
            s.w = fmaf(delta, k1.w, s.w);
        }
        {
            const float delta = g.w * (v2 - warp_reduce_sum(dot4_f4(s, k2)));
            s.x = fmaf(delta, k2.x, s.x);
            s.y = fmaf(delta, k2.y, s.y);
            s.z = fmaf(delta, k2.z, s.z);
            s.w = fmaf(delta, k2.w, s.w);
        }

        const float o_val = warp_reduce_sum(dot4_f4(s, qv));
        if (lane == 0) {
            const float z_val = __bfloat162float(__ldg(vz_t + 3 * kVDim + v_row));
            gated_out_f32[(static_cast<size_t>(t) * n_heads + head) * kVDim + v_row] =
                o_val * (z_val / (1.0f + __expf(-z_val)));
        }

        if (ssm_snapshots != nullptr) {
            float4* snap_ptr = reinterpret_cast<float4*>(
                ssm_snapshots + ((static_cast<size_t>(t) * n_heads + head) * kVDim + v_row) * kQkDim + lane * 4);
            *snap_ptr = s;
        }
    }

    *s_ptr = s;
}

// 2-row-ILP SMEM-tiled head-major Rank-3 Householder state update for prefill (T > 4, no snapshots).
// Grid = (4, n_heads), Block = 256 (8 warps x 2 v_rows/warp = 16 v_rows/CTA -> 4 CTAs/head = 96 CTAs).
// Stages TOK_TILE=8 tokens of q/k/gates/vz once in SMEM and interleaves 2 v_rows per warp to hide serial recurrence latency.
template <int kTokTile>
__device__ void gdp_rank3_warp_step_hm_ilp_stage(
    int v_blk,
    int head,
    int tid,
    const float* __restrict__ qk_norm_hm,
    const __nv_bfloat16* __restrict__ vz_hm,
    const float* __restrict__ gates_hm,
    float* __restrict__ ssm_state,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads) {
    constexpr int kWarps = 8;
    constexpr int kVPerWarp = 2;
    constexpr int kVPerCta = kWarps * kVPerWarp;  // 16

    __shared__ __align__(16) float4 s_qk[kTokTile][4][32];
    __shared__ float4 s_g[kTokTile];
    __shared__ __nv_bfloat16 s_vz[kTokTile][4][kVDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;

    int vr[kVPerWarp];
    float4* sp[kVPerWarp];
    float4 s[kVPerWarp];
#pragma unroll
    for (int i = 0; i < kVPerWarp; ++i) {
        vr[i] = v_blk * kVPerCta + i * kWarps + warp;
        sp[i] = reinterpret_cast<float4*>(
            ssm_state + (static_cast<size_t>(head) * kVDim + vr[i]) * kQkDim + lane * 4);
        s[i] = *sp[i];
    }

    const size_t h_base = static_cast<size_t>(head) * num_tokens;
    for (int t0 = 0; t0 < num_tokens; t0 += kTokTile) {
        const int tn = min(kTokTile, num_tokens - t0);
        const int total_f4 = tn * 128;
        const float4* qk_src = reinterpret_cast<const float4*>(qk_norm_hm + (h_base + t0) * (4 * kQkDim));
        float4* qk_dst = &s_qk[0][0][0];
        for (int i = tid; i < total_f4; i += kWarps * 32) {
            qk_dst[i] = __ldg(qk_src + i);
        }
        if (tid < tn) {
            s_g[tid] = __ldg(reinterpret_cast<const float4*>(gates_hm + (h_base + t0 + tid) * 4));
        }
        const int total_u2 = tn * 64;
        const uint2* vz_src = reinterpret_cast<const uint2*>(vz_hm + (h_base + t0) * (4 * kVDim));
        uint2* vz_dst = reinterpret_cast<uint2*>(&s_vz[0][0][0]);
        for (int i = tid; i < total_u2; i += kWarps * 32) {
            vz_dst[i] = __ldg(vz_src + i);
        }
        __syncthreads();

        for (int dt = 0; dt < tn; ++dt) {
            const float4 g = s_g[dt];
            const float4 qv = s_qk[dt][0][lane];
            const float4 k0 = s_qk[dt][1][lane];
            const float4 k1 = s_qk[dt][2][lane];
            const float4 k2 = s_qk[dt][3][lane];
#pragma unroll
            for (int i = 0; i < kVPerWarp; ++i) {
                s[i].x *= g.x;
                s[i].y *= g.x;
                s[i].z *= g.x;
                s[i].w *= g.x;
            }
            {
                float dot[kVPerWarp];
#pragma unroll
                for (int i = 0; i < kVPerWarp; ++i) dot[i] = dot4_f4(s[i], k0);
#pragma unroll
                for (int i = 0; i < kVPerWarp; ++i) {
                    const float d = g.y * (__bfloat162float(s_vz[dt][0][vr[i]]) - warp_reduce_sum(dot[i]));
                    s[i].x = fmaf(d, k0.x, s[i].x);
                    s[i].y = fmaf(d, k0.y, s[i].y);
                    s[i].z = fmaf(d, k0.z, s[i].z);
                    s[i].w = fmaf(d, k0.w, s[i].w);
                }
            }
            {
                float dot[kVPerWarp];
#pragma unroll
                for (int i = 0; i < kVPerWarp; ++i) dot[i] = dot4_f4(s[i], k1);
#pragma unroll
                for (int i = 0; i < kVPerWarp; ++i) {
                    const float d = g.z * (__bfloat162float(s_vz[dt][1][vr[i]]) - warp_reduce_sum(dot[i]));
                    s[i].x = fmaf(d, k1.x, s[i].x);
                    s[i].y = fmaf(d, k1.y, s[i].y);
                    s[i].z = fmaf(d, k1.z, s[i].z);
                    s[i].w = fmaf(d, k1.w, s[i].w);
                }
            }
            {
                float dot[kVPerWarp];
#pragma unroll
                for (int i = 0; i < kVPerWarp; ++i) dot[i] = dot4_f4(s[i], k2);
#pragma unroll
                for (int i = 0; i < kVPerWarp; ++i) {
                    const float d = g.w * (__bfloat162float(s_vz[dt][2][vr[i]]) - warp_reduce_sum(dot[i]));
                    s[i].x = fmaf(d, k2.x, s[i].x);
                    s[i].y = fmaf(d, k2.y, s[i].y);
                    s[i].z = fmaf(d, k2.z, s[i].z);
                    s[i].w = fmaf(d, k2.w, s[i].w);
                }
            }
            float od[kVPerWarp];
#pragma unroll
            for (int i = 0; i < kVPerWarp; ++i) od[i] = dot4_f4(s[i], qv);
#pragma unroll
            for (int i = 0; i < kVPerWarp; ++i) {
                const float o = warp_reduce_sum(od[i]);
                if (lane == 0) {
                    const float z = __bfloat162float(s_vz[dt][3][vr[i]]);
                    gated_out_f32[(static_cast<size_t>(t0 + dt) * n_heads + head) * kVDim + vr[i]] =
                        o * (z / (1.0f + __expf(-z)));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < kVPerWarp; ++i) {
        *sp[i] = s[i];
    }
}

// Group RMSNorm over v_dim = 64 -> BF16 [T, n_heads * 64] (2 warps = 64 threads per (head, tok)).
__device__ void gdp_o_rmsnorm_stage(
    int head,
    int tok,
    int tid,
    const float* __restrict__ gated_out_f32,
    const float* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    float norm_eps) {
    __shared__ float s_sum[2];
    const size_t idx = (static_cast<size_t>(tok) * n_heads + head) * kVDim + tid;
    const float gv = gated_out_f32[idx];
    const float wsum = warp_reduce_sum(gv * gv);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_sum[warp] = wsum;
    __syncthreads();
    const float inv_rms = rsqrtf((s_sum[0] + s_sum[1]) * (1.0f / static_cast<float>(kVDim)) + norm_eps);
    const float w_o = o_norm_w[static_cast<size_t>(head) * kVDim + tid];
    out[idx] = __float2bfloat16(gv * inv_rms * w_o);
}

}  // namespace

extern "C" __global__ __launch_bounds__(kConvThreads) void gdp_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    int d_conv) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    gdp_conv1d_silu_stage(ch, x_in, conv_w, conv_state, conv_snapshots, y_out, num_tokens, d_conv);
}

extern "C" __global__ __launch_bounds__(kBlockThreads) void gdp_rank3_step_kernel(
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ z_gate,
    const __nv_bfloat16* __restrict__ decay_raw,
    const __nv_bfloat16* __restrict__ beta_raw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int n_heads,
    float norm_eps) {
    gdp_rank3_step_stage(
        blockIdx.x, threadIdx.x, qkv_silu, z_gate, decay_raw, beta_raw,
        a_log, dt_bias, o_norm_w, ssm_state, ssm_snapshots, out, num_tokens, n_heads, norm_eps);
}

extern "C" __global__ __launch_bounds__(256) void gdp_rollback_kernel(
    const float* __restrict__ ssm_snapshots,
    float* __restrict__ ssm_state,
    const __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ conv_state,
    int accept_idx,
    int ssm_elems,
    int conv_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < ssm_elems) {
        ssm_state[idx] = ssm_snapshots[static_cast<size_t>(accept_idx) * ssm_elems + idx];
    }
    if (idx < conv_elems) {
        conv_state[idx] = conv_snapshots[static_cast<size_t>(accept_idx) * conv_elems + idx];
    }
}

extern "C" __global__ __launch_bounds__(kConvThreads) void gdp_conv1d_silu_strided_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    __nv_bfloat16* __restrict__ y_out,
    int num_tokens,
    int d_conv) {
    gdp_conv1d_silu_strided_stage(blockIdx.x * blockDim.x + threadIdx.x, x_in, in_stride, conv_w,
                                  conv_state, conv_snapshots, y_out, num_tokens, d_conv);
}

extern "C" __global__ __launch_bounds__(128) void gdp_l2norm_prep_kernel(
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ vz_hm,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    gdp_l2norm_prep_stage(blockIdx.x, blockIdx.y, threadIdx.x, qkv_silu, gdp_in_buf, in_stride,
                          a_log, dt_bias, vz_hm, qk_norm_f32, gates_f32, num_tokens, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(256) void gdp_conv1d_l2norm_fused_kernel(
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_state,
    __nv_bfloat16* __restrict__ conv_snapshots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ qkv_silu,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    gdp_conv1d_l2norm_fused_stage(blockIdx.x, threadIdx.x, gdp_in_buf, in_stride, conv_w, conv_state, conv_snapshots,
                                  a_log, dt_bias, qkv_silu, qk_norm_f32, gates_f32, num_tokens, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(256) void gdp_conv1d_l2norm_fused_batch_kernel(
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* __restrict__ conv_w,
    GdpBatchSlots slots,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ qkv_silu,
    float* __restrict__ qk_norm_f32,
    float* __restrict__ gates_f32,
    int tokens_per_slot,
    int n_heads,
    int d_conv) {
    const int s = blockIdx.z;
    const size_t row_off = static_cast<size_t>(s) * tokens_per_slot;
    gdp_conv1d_l2norm_fused_stage(
        blockIdx.x, threadIdx.x,
        gdp_in_buf + row_off * in_stride, in_stride, conv_w,
        slots.s[s].conv_state, slots.s[s].conv_snapshots,
        a_log, dt_bias,
        qkv_silu + row_off * d_conv,
        qk_norm_f32 + row_off * (n_heads * 4 * kQkDim),
        gates_f32 + row_off * (n_heads * 4),
        tokens_per_slot, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(kWarpStepWarps * 32) void gdp_rank3_warp_step_kernel(
    const float* __restrict__ qk_norm_f32,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ gates_f32,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads,
    int d_conv) {
    gdp_rank3_warp_step_stage(blockIdx.x, blockIdx.y, threadIdx.x, qk_norm_f32, qkv_silu, gdp_in_buf, in_stride,
                              gates_f32, ssm_state, ssm_snapshots, gated_out_f32, num_tokens, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(kWarpStepWarps * 32) void gdp_rank3_warp_step_batch_kernel(
    const float* __restrict__ qk_norm_f32,
    const __nv_bfloat16* __restrict__ qkv_silu,
    const __nv_bfloat16* __restrict__ gdp_in_buf,
    int in_stride,
    const float* __restrict__ gates_f32,
    GdpBatchSlots slots,
    float* __restrict__ gated_out_f32,
    int tokens_per_slot,
    int n_heads,
    int d_conv) {
    const int s = blockIdx.z;
    const size_t row_off = static_cast<size_t>(s) * tokens_per_slot;
    gdp_rank3_warp_step_stage(
        blockIdx.x, blockIdx.y, threadIdx.x,
        qk_norm_f32 + row_off * (n_heads * 4 * kQkDim),
        qkv_silu + row_off * d_conv,
        gdp_in_buf + row_off * in_stride, in_stride,
        gates_f32 + row_off * (n_heads * 4),
        slots.s[s].ssm_state, slots.s[s].ssm_snapshots,
        gated_out_f32 + row_off * (n_heads * kVDim),
        tokens_per_slot, n_heads, d_conv);
}

extern "C" __global__ __launch_bounds__(kWarpStepWarps * 32) void gdp_rank3_warp_step_hm_kernel(
    const float* __restrict__ qk_norm_hm,
    const __nv_bfloat16* __restrict__ vz_hm,
    const float* __restrict__ gates_hm,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_snapshots,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads) {
    gdp_rank3_warp_step_hm_stage(blockIdx.x, blockIdx.y, threadIdx.x, qk_norm_hm, vz_hm, gates_hm,
                                 ssm_state, ssm_snapshots, gated_out_f32, num_tokens, n_heads);
}

extern "C" __global__ __launch_bounds__(256) void gdp_rank3_warp_step_hm_ilp_kernel(
    const float* __restrict__ qk_norm_hm,
    const __nv_bfloat16* __restrict__ vz_hm,
    const float* __restrict__ gates_hm,
    float* __restrict__ ssm_state,
    float* __restrict__ gated_out_f32,
    int num_tokens,
    int n_heads) {
    gdp_rank3_warp_step_hm_ilp_stage<8>(blockIdx.x, blockIdx.y, threadIdx.x, qk_norm_hm, vz_hm, gates_hm,
                                        ssm_state, gated_out_f32, num_tokens, n_heads);
}

extern "C" __global__ __launch_bounds__(64) void gdp_o_rmsnorm_kernel(
    const float* __restrict__ gated_out_f32,
    const float* __restrict__ o_norm_w,
    __nv_bfloat16* __restrict__ out,
    int n_heads,
    float norm_eps) {
    gdp_o_rmsnorm_stage(blockIdx.x, blockIdx.y, threadIdx.x, gated_out_f32, o_norm_w, out, n_heads, norm_eps);
}

void launch_gdp_conv1d_silu(
    const __nv_bfloat16* x_in,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    __nv_bfloat16* y_out,
    int num_tokens,
    int d_conv,
    cudaStream_t stream) {
    if (num_tokens <= 0 || d_conv <= 0) return;
    const int grid = (d_conv + kConvThreads - 1) / kConvThreads;
    gdp_conv1d_silu_kernel<<<grid, kConvThreads, 0, stream>>>(
        x_in, conv_w, conv_state, conv_snapshots, y_out, num_tokens, d_conv);
}

void launch_gdp_rank3_step(
    const __nv_bfloat16* qkv_silu,
    const __nv_bfloat16* z_gate,
    const __nv_bfloat16* decay_raw,
    const __nv_bfloat16* beta_raw,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* out,
    int num_tokens,
    int n_heads,
    float norm_eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || n_heads <= 0) return;
    gdp_rank3_step_kernel<<<n_heads, kBlockThreads, 0, stream>>>(
        qkv_silu, z_gate, decay_raw, beta_raw, a_log, dt_bias, o_norm_w,
        ssm_state, ssm_snapshots, out, num_tokens, n_heads, norm_eps);
}

void launch_gdp_rollback(
    const float* ssm_snapshots,
    float* ssm_state,
    const __nv_bfloat16* conv_snapshots,
    __nv_bfloat16* conv_state,
    int accept_idx,
    int ssm_elems,
    int conv_elems,
    cudaStream_t stream) {
    const int n = ssm_elems > conv_elems ? ssm_elems : conv_elems;
    if (n <= 0 || accept_idx < 0) return;
    const int grid = (n + 255) / 256;
    gdp_rollback_kernel<<<grid, 256, 0, stream>>>(
        ssm_snapshots, ssm_state, conv_snapshots, conv_state, accept_idx, ssm_elems, conv_elems);
}

void launch_gdp_rank3_fast(
    const __nv_bfloat16* gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* conv_w,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* conv_snapshots,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    float* ssm_state,
    float* ssm_snapshots,
    __nv_bfloat16* qkv_silu,
    __nv_bfloat16* vz_hm,
    float* qk_norm_f32,
    float* gates_f32,
    float* gated_out_f32,
    __nv_bfloat16* out,
    int num_tokens,
    int n_heads,
    int d_conv,
    float norm_eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || n_heads <= 0) return;
    const dim3 wgrid(n_heads, kVDim / kWarpStepWarps);
    if (num_tokens <= 4) {
        gdp_conv1d_l2norm_fused_kernel<<<n_heads, 256, 0, stream>>>(
            gdp_in_buf, in_stride, conv_w, conv_state, conv_snapshots, a_log, dt_bias,
            qkv_silu, qk_norm_f32, gates_f32, num_tokens, n_heads, d_conv);
        gdp_rank3_warp_step_kernel<<<wgrid, kWarpStepWarps * 32, 0, stream>>>(
            qk_norm_f32, qkv_silu, gdp_in_buf, in_stride, gates_f32,
            ssm_state, ssm_snapshots, gated_out_f32, num_tokens, n_heads, d_conv);
    } else {
        const int cgrid = (d_conv + kConvThreads - 1) / kConvThreads;
        gdp_conv1d_silu_strided_kernel<<<cgrid, kConvThreads, 0, stream>>>(
            gdp_in_buf, in_stride, conv_w, conv_state, conv_snapshots, qkv_silu, num_tokens, d_conv);
        const dim3 lgrid(n_heads, num_tokens);
        gdp_l2norm_prep_kernel<<<lgrid, 128, 0, stream>>>(
            qkv_silu, gdp_in_buf, in_stride, a_log, dt_bias, vz_hm, qk_norm_f32, gates_f32, num_tokens, n_heads, d_conv);
        if (ssm_snapshots == nullptr) {
            const dim3 ilp_grid(kVDim / 16, n_heads);
            gdp_rank3_warp_step_hm_ilp_kernel<<<ilp_grid, 256, 0, stream>>>(
                qk_norm_f32, vz_hm, gates_f32, ssm_state, gated_out_f32, num_tokens, n_heads);
        } else {
            gdp_rank3_warp_step_hm_kernel<<<wgrid, kWarpStepWarps * 32, 0, stream>>>(
                qk_norm_f32, vz_hm, gates_f32, ssm_state, ssm_snapshots, gated_out_f32, num_tokens, n_heads);
        }
    }
    const dim3 ngrid(n_heads, num_tokens);
    gdp_o_rmsnorm_kernel<<<ngrid, kVDim, 0, stream>>>(
        gated_out_f32, o_norm_w, out, n_heads, norm_eps);
}

void launch_gdp_rank3_fast_batch(
    const __nv_bfloat16* gdp_in_buf,
    int in_stride,
    const __nv_bfloat16* conv_w,
    const float* a_log,
    const float* dt_bias,
    const float* o_norm_w,
    GdpBatchSlots slots,
    int n_slots,
    int tokens_per_slot,
    __nv_bfloat16* qkv_silu,
    float* qk_norm_f32,
    float* gates_f32,
    float* gated_out_f32,
    __nv_bfloat16* out,
    int n_heads,
    int d_conv,
    float norm_eps,
    cudaStream_t stream) {
    if (n_slots <= 0 || tokens_per_slot <= 0 || n_heads <= 0) return;
    const dim3 fgrid(n_heads, 1, n_slots);
    gdp_conv1d_l2norm_fused_batch_kernel<<<fgrid, 256, 0, stream>>>(
        gdp_in_buf, in_stride, conv_w, slots, a_log, dt_bias,
        qkv_silu, qk_norm_f32, gates_f32, tokens_per_slot, n_heads, d_conv);
    const dim3 wgrid(n_heads, kVDim / kWarpStepWarps, n_slots);
    gdp_rank3_warp_step_batch_kernel<<<wgrid, kWarpStepWarps * 32, 0, stream>>>(
        qk_norm_f32, qkv_silu, gdp_in_buf, in_stride, gates_f32,
        slots, gated_out_f32, tokens_per_slot, n_heads, d_conv);
    const dim3 ngrid(n_heads, n_slots * tokens_per_slot);
    gdp_o_rmsnorm_kernel<<<ngrid, kVDim, 0, stream>>>(
        gated_out_f32, o_norm_w, out, n_heads, norm_eps);
}

}  // namespace basalt::models::nemochonk
