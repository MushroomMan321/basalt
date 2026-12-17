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
constexpr int kConvThreads = 256;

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

        // 1. Load q and k_0..2 into shared memory, and compute decay/beta gates in FP32.
        if (tid < kQkDim) {
            sq[tid] = __bfloat162float(row_qkv[static_cast<size_t>(head) * kQkDim + tid]);
            const __nv_bfloat16* k_head = row_qkv + q_dim + static_cast<size_t>(head) * (kNumHH * kQkDim);
#pragma unroll
            for (int r = 0; r < kNumHH; ++r) {
                sk[r][tid] = __bfloat162float(k_head[r * kQkDim + tid]);
            }
        } else if (tid < kQkDim + kNumHH * kVDim) {
            const int idx = tid - kQkDim;
            const int r = idx / kVDim;
            const int vi = idx % kVDim;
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

}  // namespace basalt::models::nemochonk
