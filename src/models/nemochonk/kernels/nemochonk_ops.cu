// src/models/nemochonk/kernels/nemochonk_ops.cu - Auxiliary NemoChonk GPU ops (sm_120a / sm_121a, 0 spills).
#include "models/nemochonk/kernels/nemochonk_ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <cstdint>

namespace basalt::models::nemochonk {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kMqaHeads = 16;
constexpr int kMqaDim = 256;
constexpr float kMqaScale = 0.0625f;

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

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem, int tid) {
    v = warp_reduce_sum(v);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < kWarps) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float out = smem[0];
    __syncthreads();
    return out;
}

__device__ void embed_tile_wide_stage(
    int tok,
    int tid,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    __nv_bfloat16* __restrict__ wide_streams,
    int hidden_size,
    int num_streams) {
    const int32_t id = token_ids[tok];
    const __nv_bfloat16* src = emb_table + static_cast<size_t>(id) * hidden_size;
    __nv_bfloat16* dst = wide_streams + static_cast<size_t>(tok) * (num_streams * hidden_size);
    for (int d = tid; d < hidden_size; d += kThreads) {
        const __nv_bfloat16 v = src[d];
        for (int s = 0; s < num_streams; ++s) {
            dst[static_cast<size_t>(s) * hidden_size + d] = v;
        }
    }
}

__device__ __forceinline__ void ops_bf16x8_load(const __nv_bfloat16* ptr, float (&out)[8]) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
}

__device__ __forceinline__ void ops_bf16x8_store(__nv_bfloat16* ptr, const float (&v)[8]) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    uint4 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&b0);
    raw.y = *reinterpret_cast<const uint32_t*>(&b1);
    raw.z = *reinterpret_cast<const uint32_t*>(&b2);
    raw.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(ptr) = raw;
}

__device__ __forceinline__ float ops_reduce_sum_384(float v, float* smem, int tid) {
    v = warp_reduce_sum(v);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    return warp_reduce_sum((lane < 12) ? smem[lane] : 0.0f);
}

// Single-pass 384-thread 128-bit LayerNorm for hidden_size == 3072 (1 global read instead of 3, 2 barriers instead of 6).
__device__ void layernorm_bf16_3072_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_out,
    float eps) {
    constexpr int kHidden = 3072;
    __shared__ float sm_mean[12];
    __shared__ float sm_var[12];
    const int d = tid * 8;
    float x[8];
    ops_bf16x8_load(x_in + static_cast<size_t>(tok) * kHidden + d, x);
    const float sum = (x[0] + x[1]) + (x[2] + x[3]) + (x[4] + x[5]) + (x[6] + x[7]);
    const float mean = ops_reduce_sum_384(sum, sm_mean, tid) * (1.0f / static_cast<float>(kHidden));
    float vs = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i] -= mean;
        vs = fmaf(x[i], x[i], vs);
    }
    const float inv_std = rsqrtf(ops_reduce_sum_384(vs, sm_var, tid) * (1.0f / static_cast<float>(kHidden)) + eps);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + d));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(weight + d + 4));
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias + d));
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(bias + d + 4));
    float y[8] = {
        fmaf(x[0] * inv_std, w0.x, b0.x), fmaf(x[1] * inv_std, w0.y, b0.y),
        fmaf(x[2] * inv_std, w0.z, b0.z), fmaf(x[3] * inv_std, w0.w, b0.w),
        fmaf(x[4] * inv_std, w1.x, b1.x), fmaf(x[5] * inv_std, w1.y, b1.y),
        fmaf(x[6] * inv_std, w1.z, b1.z), fmaf(x[7] * inv_std, w1.w, b1.w)};
    ops_bf16x8_store(y_out + static_cast<size_t>(tok) * kHidden + d, y);
}

__device__ void rmsnorm_bf16_3072_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ y_out,
    float eps) {
    constexpr int kHidden = 3072;
    __shared__ float sm[12];
    const int d = tid * 8;
    float x[8];
    ops_bf16x8_load(x_in + static_cast<size_t>(tok) * kHidden + d, x);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
    const float inv_rms = rsqrtf(ops_reduce_sum_384(ss, sm, tid) * (1.0f / static_cast<float>(kHidden)) + eps);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + d));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(weight + d + 4));
    float y[8] = {
        x[0] * inv_rms * w0.x, x[1] * inv_rms * w0.y, x[2] * inv_rms * w0.z, x[3] * inv_rms * w0.w,
        x[4] * inv_rms * w1.x, x[5] * inv_rms * w1.y, x[6] * inv_rms * w1.z, x[7] * inv_rms * w1.w};
    ops_bf16x8_store(y_out + static_cast<size_t>(tok) * kHidden + d, y);
}

__device__ void dual_rmsnorm_bf16_3072_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w1,
    __nv_bfloat16* __restrict__ y1,
    const float* __restrict__ w2,
    __nv_bfloat16* __restrict__ y2,
    float eps) {
    constexpr int kHidden = 3072;
    __shared__ float sm[12];
    const int d = tid * 8;
    float x[8];
    ops_bf16x8_load(x_in + static_cast<size_t>(tok) * kHidden + d, x);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
    const float inv_rms = rsqrtf(ops_reduce_sum_384(ss, sm, tid) * (1.0f / static_cast<float>(kHidden)) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv_rms;
    const float4 a0 = __ldg(reinterpret_cast<const float4*>(w1 + d));
    const float4 a1 = __ldg(reinterpret_cast<const float4*>(w1 + d + 4));
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(w2 + d));
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(w2 + d + 4));
    float o1[8] = {x[0] * a0.x, x[1] * a0.y, x[2] * a0.z, x[3] * a0.w, x[4] * a1.x, x[5] * a1.y, x[6] * a1.z, x[7] * a1.w};
    float o2[8] = {x[0] * b0.x, x[1] * b0.y, x[2] * b0.z, x[3] * b0.w, x[4] * b1.x, x[5] * b1.y, x[6] * b1.z, x[7] * b1.w};
    ops_bf16x8_store(y1 + static_cast<size_t>(tok) * kHidden + d, o1);
    ops_bf16x8_store(y2 + static_cast<size_t>(tok) * kHidden + d, o2);
}

__device__ void bf16_add_rmsnorm_3072_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    float eps) {
    constexpr int kHidden = 3072;
    __shared__ float sm[12];
    const int d = tid * 8;
    const size_t off = static_cast<size_t>(tok) * kHidden + d;
    float av[8], bv[8], rv[8];
    ops_bf16x8_load(a + off, av);
    ops_bf16x8_load(b + off, bv);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        rv[i] = __bfloat162float(__float2bfloat16(av[i] + bv[i]));
        ss = fmaf(rv[i], rv[i], ss);
    }
    ops_bf16x8_store(res_out + off, rv);
    const float inv_rms = rsqrtf(ops_reduce_sum_384(ss, sm, tid) * (1.0f / static_cast<float>(kHidden)) + eps);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + d));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(weight + d + 4));
    float y[8] = {
        rv[0] * inv_rms * w0.x, rv[1] * inv_rms * w0.y, rv[2] * inv_rms * w0.z, rv[3] * inv_rms * w0.w,
        rv[4] * inv_rms * w1.x, rv[5] * inv_rms * w1.y, rv[6] * inv_rms * w1.z, rv[7] * inv_rms * w1.w};
    ops_bf16x8_store(norm_out + off, y);
}

__device__ void bf16_add3_rmsnorm_3072_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ base_in,
    const __nv_bfloat16* __restrict__ u1,
    const __nv_bfloat16* __restrict__ u2,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_bf16,
    float* __restrict__ norm_f32,
    float eps) {
    constexpr int kHidden = 3072;
    __shared__ float sm[12];
    const int d = tid * 8;
    const size_t off = static_cast<size_t>(tok) * kHidden + d;
    float bv[8], v1[8], v2[8], rv[8];
    ops_bf16x8_load(base_in + off, bv);
    ops_bf16x8_load(u1 + off, v1);
    ops_bf16x8_load(u2 + off, v2);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float us = __bfloat162float(__float2bfloat16(v1[i] + v2[i]));
        rv[i] = __bfloat162float(__float2bfloat16(bv[i] + us));
        ss = fmaf(rv[i], rv[i], ss);
    }
    ops_bf16x8_store(res_out + off, rv);
    const float inv_rms = rsqrtf(ops_reduce_sum_384(ss, sm, tid) * (1.0f / static_cast<float>(kHidden)) + eps);
    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + d));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(weight + d + 4));
    float y[8] = {
        __bfloat162float(__float2bfloat16(rv[0] * inv_rms * w0.x)),
        __bfloat162float(__float2bfloat16(rv[1] * inv_rms * w0.y)),
        __bfloat162float(__float2bfloat16(rv[2] * inv_rms * w0.z)),
        __bfloat162float(__float2bfloat16(rv[3] * inv_rms * w0.w)),
        __bfloat162float(__float2bfloat16(rv[4] * inv_rms * w1.x)),
        __bfloat162float(__float2bfloat16(rv[5] * inv_rms * w1.y)),
        __bfloat162float(__float2bfloat16(rv[6] * inv_rms * w1.z)),
        __bfloat162float(__float2bfloat16(rv[7] * inv_rms * w1.w))};
    if (norm_bf16 != nullptr) ops_bf16x8_store(norm_bf16 + off, y);
    if (norm_f32 != nullptr) {
        *reinterpret_cast<float4*>(norm_f32 + off) = make_float4(y[0], y[1], y[2], y[3]);
        *reinterpret_cast<float4*>(norm_f32 + off + 4) = make_float4(y[4], y[5], y[6], y[7]);
    }
}

__device__ void mtp_megatron_concat_norm_3072_stage(
    int tok,
    int tid,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    const __nv_bfloat16* __restrict__ h_prev,
    const float* __restrict__ norm_e_w,
    const float* __restrict__ norm_h_w,
    __nv_bfloat16* __restrict__ out_2d,
    float eps) {
    constexpr int kHidden = 3072;
    __shared__ float sm_e[12];
    __shared__ float sm_h[12];
    const int d = tid * 8;
    const int32_t id = token_ids[tok];
    float ev[8], hv[8];
    ops_bf16x8_load(emb_table + static_cast<size_t>(id) * kHidden + d, ev);
    ops_bf16x8_load(h_prev + static_cast<size_t>(tok) * kHidden + d, hv);
    float ss_e = 0.0f, ss_h = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ss_e = fmaf(ev[i], ev[i], ss_e);
        ss_h = fmaf(hv[i], hv[i], ss_h);
    }
    ss_e = warp_reduce_sum(ss_e);
    ss_h = warp_reduce_sum(ss_h);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sm_e[warp] = ss_e;
        sm_h[warp] = ss_h;
    }
    __syncthreads();
    const float tot_e = warp_reduce_sum((lane < 12) ? sm_e[lane] : 0.0f);
    const float tot_h = warp_reduce_sum((lane < 12) ? sm_h[lane] : 0.0f);
    const float inv_e = rsqrtf(tot_e * (1.0f / static_cast<float>(kHidden)) + eps);
    const float inv_h = rsqrtf(tot_h * (1.0f / static_cast<float>(kHidden)) + eps);
    const float4 ew0 = __ldg(reinterpret_cast<const float4*>(norm_e_w + d));
    const float4 ew1 = __ldg(reinterpret_cast<const float4*>(norm_e_w + d + 4));
    const float4 hw0 = __ldg(reinterpret_cast<const float4*>(norm_h_w + d));
    const float4 hw1 = __ldg(reinterpret_cast<const float4*>(norm_h_w + d + 4));
    float oe[8] = {
        ev[0] * inv_e * ew0.x, ev[1] * inv_e * ew0.y, ev[2] * inv_e * ew0.z, ev[3] * inv_e * ew0.w,
        ev[4] * inv_e * ew1.x, ev[5] * inv_e * ew1.y, ev[6] * inv_e * ew1.z, ev[7] * inv_e * ew1.w};
    float oh[8] = {
        hv[0] * inv_h * hw0.x, hv[1] * inv_h * hw0.y, hv[2] * inv_h * hw0.z, hv[3] * inv_h * hw0.w,
        hv[4] * inv_h * hw1.x, hv[5] * inv_h * hw1.y, hv[6] * inv_h * hw1.z, hv[7] * inv_h * hw1.w};
    __nv_bfloat16* dst = out_2d + static_cast<size_t>(tok) * (2 * kHidden);
    ops_bf16x8_store(dst + d, oe);
    ops_bf16x8_store(dst + kHidden + d, oh);
}

__device__ void layernorm_bf16_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_out,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const __nv_bfloat16* src = x_in + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst = y_out + static_cast<size_t>(tok) * hidden_size;

    float sum = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        sum += __bfloat162float(src[d]);
    }
    const float mean = block_reduce_sum(sum, smem, tid) / static_cast<float>(hidden_size);

    float var_sum = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float diff = __bfloat162float(src[d]) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(block_reduce_sum(var_sum, smem, tid) / static_cast<float>(hidden_size) + eps);

    for (int d = tid; d < hidden_size; d += kThreads) {
        const float v = (__bfloat162float(src[d]) - mean) * inv_std * weight[d] + bias[d];
        dst[d] = __float2bfloat16(v);
    }
}

__device__ __forceinline__ float ln_subwarp4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return v;
}

__device__ __forceinline__ void ln_ue8m0_from_amax(float amax, uint8_t& e8m0_out, float& inv_scale_out) {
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

__device__ __forceinline__ uint32_t ln_f32x4_to_e4m3x4(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float4 ln_bf16_round4(float a, float b, float c, float d) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
    const float2 fl = __bfloat1622float2(lo);
    const float2 fh = __bfloat1622float2(hi);
    return make_float4(fl.x, fl.y, fh.x, fh.y);
}

// Single-read LayerNorm + direct 128x4 swizzled MXFP8 quant for hidden_size == 3072 (384 threads, 8 BF16s/thread).
__device__ void layernorm_quant_swz_3072_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    uint32_t* __restrict__ q_u32,
    uint8_t* __restrict__ scale_swz,
    int num_tokens,
    float eps) {
    constexpr int kHidden = 3072;
    constexpr int kBlocks128 = kHidden / 128;  // 24
    constexpr int kWarps384 = 12;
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

    __shared__ float sm_mean[kWarps384];
    __shared__ float sm_var[kWarps384];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = tid * 8;

    const uint4 raw = *reinterpret_cast<const uint4*>(x_in + static_cast<size_t>(tok) * kHidden + d);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));

    float sum = (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
    sum = warp_reduce_sum(sum);
    if (lane == 0) sm_mean[warp] = sum;
    __syncthreads();
    const float mean = warp_reduce_sum((lane < kWarps384) ? sm_mean[lane] : 0.0f) * (1.0f / static_cast<float>(kHidden));

    const float d0 = f0.x - mean, d1 = f0.y - mean, d2 = f1.x - mean, d3 = f1.y - mean;
    const float d4 = f2.x - mean, d5 = f2.y - mean, d6 = f3.x - mean, d7 = f3.y - mean;
    float vs = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
               fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    vs = warp_reduce_sum(vs);
    if (lane == 0) sm_var[warp] = vs;
    __syncthreads();
    const float var_tot = warp_reduce_sum((lane < kWarps384) ? sm_var[lane] : 0.0f);
    const float inv_std = rsqrtf(var_tot * (1.0f / static_cast<float>(kHidden)) + eps);

    const float4 w0 = __ldg(reinterpret_cast<const float4*>(weight + d));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(weight + d + 4));
    const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias + d));
    const float4 b1 = __ldg(reinterpret_cast<const float4*>(bias + d + 4));
    const float4 y0 = ln_bf16_round4(
        fmaf(d0 * inv_std, w0.x, b0.x), fmaf(d1 * inv_std, w0.y, b0.y),
        fmaf(d2 * inv_std, w0.z, b0.z), fmaf(d3 * inv_std, w0.w, b0.w));
    const float4 y1 = ln_bf16_round4(
        fmaf(d4 * inv_std, w1.x, b1.x), fmaf(d5 * inv_std, w1.y, b1.y),
        fmaf(d6 * inv_std, w1.z, b1.z), fmaf(d7 * inv_std, w1.w, b1.w));

    float amax = fmaxf(fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))),
                       fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    amax = ln_subwarp4_max(amax);
    uint8_t e8 = 0;
    float inv_s = 0.0f;
    ln_ue8m0_from_amax(amax, e8, inv_s);
    const uint32_t q0 = ln_f32x4_to_e4m3x4(y0.x * inv_s, y0.y * inv_s, y0.z * inv_s, y0.w * inv_s);
    const uint32_t q1 = ln_f32x4_to_e4m3x4(y1.x * inv_s, y1.y * inv_s, y1.z * inv_s, y1.w * inv_s);
    *reinterpret_cast<uint2*>(q_u32 + static_cast<size_t>(tok) * (kHidden / 4) + tid * 2) = make_uint2(q0, q1);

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

__device__ void rmsnorm_bf16_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ y_out,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const __nv_bfloat16* src = x_in + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst = y_out + static_cast<size_t>(tok) * hidden_size;

    float ss = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem, tid) / static_cast<float>(hidden_size) + eps);
    for (int d = tid; d < hidden_size; d += kThreads) {
        dst[d] = __float2bfloat16(__bfloat162float(src[d]) * inv_rms * weight[d]);
    }
}

__device__ void dual_rmsnorm_bf16_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w1,
    __nv_bfloat16* __restrict__ y1,
    const float* __restrict__ w2,
    __nv_bfloat16* __restrict__ y2,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const __nv_bfloat16* src = x_in + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst1 = y1 + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst2 = y2 + static_cast<size_t>(tok) * hidden_size;

    float ss = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem, tid) / static_cast<float>(hidden_size) + eps);
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float v = __bfloat162float(src[d]) * inv_rms;
        dst1[d] = __float2bfloat16(v * w1[d]);
        dst2[d] = __float2bfloat16(v * w2[d]);
    }
}

__device__ void bf16_add_rmsnorm_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const size_t base = static_cast<size_t>(tok) * hidden_size;
    float ss = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const __nv_bfloat16 r = __float2bfloat16(__bfloat162float(a[base + d]) + __bfloat162float(b[base + d]));
        res_out[base + d] = r;
        const float rv = __bfloat162float(r);
        ss = fmaf(rv, rv, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem, tid) / static_cast<float>(hidden_size) + eps);
    for (int d = tid; d < hidden_size; d += kThreads) {
        norm_out[base + d] = __float2bfloat16(__bfloat162float(res_out[base + d]) * inv_rms * weight[d]);
    }
}

__device__ void bf16_add3_rmsnorm_stage(
    int tok,
    int tid,
    const __nv_bfloat16* __restrict__ base_in,
    const __nv_bfloat16* __restrict__ u1,
    const __nv_bfloat16* __restrict__ u2,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_bf16,
    float* __restrict__ norm_f32,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const size_t off = static_cast<size_t>(tok) * hidden_size;
    float ss = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const __nv_bfloat16 u_sum = __float2bfloat16(__bfloat162float(u1[off + d]) + __bfloat162float(u2[off + d]));
        const __nv_bfloat16 r = __float2bfloat16(__bfloat162float(base_in[off + d]) + __bfloat162float(u_sum));
        res_out[off + d] = r;
        const float rv = __bfloat162float(r);
        ss = fmaf(rv, rv, ss);
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss, smem, tid) / static_cast<float>(hidden_size) + eps);
    for (int d = tid; d < hidden_size; d += kThreads) {
        const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(res_out[off + d]) * inv_rms * weight[d]);
        if (norm_bf16 != nullptr) norm_bf16[off + d] = nv;
        if (norm_f32 != nullptr) norm_f32[off + d] = __bfloat162float(nv);
    }
}

__device__ void mtp_megatron_concat_norm_stage(
    int tok,
    int tid,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    const __nv_bfloat16* __restrict__ h_prev,
    const float* __restrict__ norm_e_w,
    const float* __restrict__ norm_h_w,
    __nv_bfloat16* __restrict__ out_2d,
    int hidden_size,
    float eps) {
    __shared__ float smem[kWarps];
    const __nv_bfloat16* esrc = emb_table + static_cast<size_t>(token_ids[tok]) * hidden_size;
    const __nv_bfloat16* hsrc = h_prev + static_cast<size_t>(tok) * hidden_size;
    __nv_bfloat16* dst = out_2d + static_cast<size_t>(tok) * (2 * hidden_size);

    float ss_e = 0.0f;
    float ss_h = 0.0f;
    for (int d = tid; d < hidden_size; d += kThreads) {
        const float ev = __bfloat162float(esrc[d]);
        const float hv = __bfloat162float(hsrc[d]);
        ss_e = fmaf(ev, ev, ss_e);
        ss_h = fmaf(hv, hv, ss_h);
    }
    const float inv_e = rsqrtf(block_reduce_sum(ss_e, smem, tid) / static_cast<float>(hidden_size) + eps);
    const float inv_h = rsqrtf(block_reduce_sum(ss_h, smem, tid) / static_cast<float>(hidden_size) + eps);
    for (int d = tid; d < hidden_size; d += kThreads) {
        dst[d] = __float2bfloat16(__bfloat162float(esrc[d]) * inv_e * norm_e_w[d]);
        dst[hidden_size + d] = __float2bfloat16(__bfloat162float(hsrc[d]) * inv_h * norm_h_w[d]);
    }
}

__device__ void bf16_to_q8_0_rows_stage(
    int64_t row,
    int blk_group,
    int tid,
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_q8_0,
    int n_cols) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb = n_cols / 32;
    const int b = blk_group * kWarps + warp;
    if (b >= nb) return;

    const float v = __bfloat162float(w_bf16[row * n_cols + b * 32 + lane]);
    const float amax = warp_reduce_max(fabsf(v));
    const float d = amax / 127.0f;
    const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv_d)));

    uint8_t* dst = w_q8_0 + (row * nb + b) * 34;
    if (lane == 0) {
        const __half dh = __float2half(d);
        *reinterpret_cast<uint16_t*>(dst) = *reinterpret_cast<const uint16_t*>(&dh);
    }
    dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
}

constexpr int kMtpAttnWarps = 16;
constexpr int kMtpAttnThreads = kMtpAttnWarps * 32;  // 512
constexpr int kMtpSplitK = 8;
constexpr int kMtpSplitWarps = 8;
constexpr int kMtpSplitThreads = kMtpSplitWarps * 32;  // 256
constexpr int kMtpSplitRowFloats = kMqaDim + 2;

__device__ void dsa_sparse_mqa_attn_bf16_splitk_stage(
    int tok,
    int head,
    int split,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride = 0) {
    __shared__ float s_m[kMtpSplitWarps];
    __shared__ float s_l[kMtpSplitWarps];
    __shared__ float s_acc[kMtpSplitWarps][kMqaDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = lane * 8;  // 32 lanes x 8 BF16 (uint4) = 256!
    const int qs = (q_stride > 0) ? q_stride : (n_heads * kMqaDim);

    const __nv_bfloat16* q_row = q_mqa + static_cast<size_t>(tok) * qs + static_cast<size_t>(head) * kMqaDim;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_row + c);
    const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.x));
    const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.y));
    const float2 q45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.z));
    const float2 q67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&q_raw.w));
    const float q0 = q01.x * kMqaScale, q1 = q01.y * kMqaScale;
    const float q2 = q23.x * kMqaScale, q3 = q23.y * kMqaScale;
    const float q4 = q45.x * kMqaScale, q5 = q45.y * kMqaScale;
    const float q6 = q67.x * kMqaScale, q7 = q67.y * kMqaScale;

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    const int stride = kMtpSplitK * kMtpSplitWarps;
    for (int i = split * kMtpSplitWarps + warp; i < topk; i += stride) {
        const int32_t slot = sel[i];
        if (slot < 0) break;
        const __nv_bfloat16* row = kv_cache_bf16 + static_cast<size_t>(slot) * (2 * kMqaDim);
        const uint4 k_raw = __ldcs(reinterpret_cast<const uint4*>(row + c));
        const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.x));
        const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.y));
        const float2 k45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.z));
        const float2 k67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k_raw.w));

        float dot = q0 * k01.x + q1 * k01.y;
        dot = fmaf(q2, k23.x, fmaf(q3, k23.y, dot));
        dot = fmaf(q4, k45.x, fmaf(q5, k45.y, dot));
        dot = fmaf(q6, k67.x, fmaf(q7, k67.y, dot));
        const float score = warp_reduce_sum(dot);

        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
            const uint4 v_raw = __ldcs(reinterpret_cast<const uint4*>(row + kMqaDim + c));
            const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
            const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
            const float2 v45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.z));
            const float2 v67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.w));
            a0 = fmaf(a0, alpha, v01.x); a1 = fmaf(a1, alpha, v01.y);
            a2 = fmaf(a2, alpha, v23.x); a3 = fmaf(a3, alpha, v23.y);
            a4 = fmaf(a4, alpha, v45.x); a5 = fmaf(a5, alpha, v45.y);
            a6 = fmaf(a6, alpha, v67.x); a7 = fmaf(a7, alpha, v67.y);
            l_sum = fmaf(l_sum, alpha, 1.0f);
            m_max = score;
        } else if (score > m_max - 18.0f) {
            const float beta = __expf(score - m_max);
            const uint4 v_raw = __ldcs(reinterpret_cast<const uint4*>(row + kMqaDim + c));
            const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.x));
            const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.y));
            const float2 v45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.z));
            const float2 v67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v_raw.w));
            a0 = fmaf(beta, v01.x, a0); a1 = fmaf(beta, v01.y, a1);
            a2 = fmaf(beta, v23.x, a2); a3 = fmaf(beta, v23.y, a3);
            a4 = fmaf(beta, v45.x, a4); a5 = fmaf(beta, v45.y, a5);
            a6 = fmaf(beta, v67.x, a6); a7 = fmaf(beta, v67.y, a7);
            l_sum += beta;
        }
    }

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
    s_acc[warp][c + 0] = a0; s_acc[warp][c + 1] = a1;
    s_acc[warp][c + 2] = a2; s_acc[warp][c + 3] = a3;
    s_acc[warp][c + 4] = a4; s_acc[warp][c + 5] = a5;
    s_acc[warp][c + 6] = a6; s_acc[warp][c + 7] = a7;
    __syncthreads();

    float gm = -INFINITY;
#pragma unroll
    for (int w = 0; w < kMtpSplitWarps; ++w) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f;
    float ga = 0.0f;
#pragma unroll
    for (int w = 0; w < kMtpSplitWarps; ++w) {
        if (s_l[w] > 0.0f) {
            const float fac = __expf(s_m[w] - gm);
            gl = fmaf(s_l[w], fac, gl);
            ga = fmaf(s_acc[w][tid], fac, ga);
        }
    }
    float* dst = split_buf + ((static_cast<size_t>(tok) * n_heads + head) * kMtpSplitK + split) * kMtpSplitRowFloats;
    dst[tid] = ga;
    if (tid == 0) {
        dst[kMqaDim] = gm;
        dst[kMqaDim + 1] = gl;
    }
}

// Q-head-shared Split-K BF16 MQA attention: 16 warps (16 Q heads) cooperatively load 16 BF16 KV rows
// once per tile via 256-bit v8.u32 streaming loads into 16 KiB SMEM, eliminating 16x redundant KV traffic.
template <int SPLITS>
__device__ void dsa_sparse_mqa_attn_bf16_shared16_splitk_stage(
    int tok,
    int split,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride = 0) {
    __shared__ __align__(32) uint4 s_kv[16][64];  // 16 rows x 1024 B (32 uint4 K + 32 uint4 V)
    __shared__ int32_t s_slots[16];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = lane * 8;
    const bool active = (warp < n_heads);
    const int qs = (q_stride > 0) ? q_stride : (n_heads * kMqaDim);

    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f, q4 = 0.f, q5 = 0.f, q6 = 0.f, q7 = 0.f;
    if (active) {
        const uint4 qr = *reinterpret_cast<const uint4*>(
            q_mqa + static_cast<size_t>(tok) * qs + static_cast<size_t>(warp) * kMqaDim + c);
        const float2 q01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.x));
        const float2 q23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.y));
        const float2 q45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.z));
        const float2 q67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr.w));
        q0 = q01.x * kMqaScale; q1 = q01.y * kMqaScale;
        q2 = q23.x * kMqaScale; q3 = q23.y * kMqaScale;
        q4 = q45.x * kMqaScale; q5 = q45.y * kMqaScale;
        q6 = q67.x * kMqaScale; q7 = q67.y * kMqaScale;
    }

    const bool kv_aligned32 = ((reinterpret_cast<uintptr_t>(kv_cache_bf16) & 31u) == 0u);
    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;
    const int per_split = ((topk + SPLITS - 1) / SPLITS + 15) & ~15;
    const int i_begin = split * per_split;
    const int i_end = min(topk, i_begin + per_split);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    for (int base = i_begin; base < i_end; base += 16) {
        const int tile_n = min(16, i_end - base);
        if (tid < 16) s_slots[tid] = (tid < tile_n) ? sel[base + tid] : -1;
        __syncthreads();

        const int32_t slot = s_slots[warp];
        if (slot >= 0) {
            const __nv_bfloat16* row = kv_cache_bf16 + static_cast<size_t>(slot) * (2 * kMqaDim);
            if (kv_aligned32) {
                const u32x8* src = reinterpret_cast<const u32x8*>(row);
                reinterpret_cast<u32x8*>(s_kv[warp])[lane] = ld_v8_u32_ef(src + lane);
            } else {
                const uint4* src = reinterpret_cast<const uint4*>(row);
                s_kv[warp][lane] = __ldcs(src + lane);
                s_kv[warp][32 + lane] = __ldcs(src + 32 + lane);
            }
        }
        __syncthreads();

        bool saw_end = false;
        for (int k = 0; k < tile_n; ++k) {
            if (s_slots[k] < 0) { saw_end = true; break; }
            const uint4 kr = s_kv[k][lane];
            const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
            const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
            const float2 k45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.z));
            const float2 k67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.w));
            float dot = q0 * k01.x + q1 * k01.y;
            dot = fmaf(q2, k23.x, fmaf(q3, k23.y, dot));
            dot = fmaf(q4, k45.x, fmaf(q5, k45.y, dot));
            dot = fmaf(q6, k67.x, fmaf(q7, k67.y, dot));
            const float score = warp_reduce_sum(dot);

            if (score > m_max) {
                const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
                const uint4 vr = s_kv[k][32 + lane];
                const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
                const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
                const float2 v45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.z));
                const float2 v67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.w));
                a0 = fmaf(a0, alpha, v01.x); a1 = fmaf(a1, alpha, v01.y);
                a2 = fmaf(a2, alpha, v23.x); a3 = fmaf(a3, alpha, v23.y);
                a4 = fmaf(a4, alpha, v45.x); a5 = fmaf(a5, alpha, v45.y);
                a6 = fmaf(a6, alpha, v67.x); a7 = fmaf(a7, alpha, v67.y);
                l_sum = fmaf(l_sum, alpha, 1.0f);
                m_max = score;
            } else if (score > m_max - 18.0f) {
                const float beta = __expf(score - m_max);
                const uint4 vr = s_kv[k][32 + lane];
                const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
                const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
                const float2 v45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.z));
                const float2 v67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.w));
                a0 = fmaf(beta, v01.x, a0); a1 = fmaf(beta, v01.y, a1);
                a2 = fmaf(beta, v23.x, a2); a3 = fmaf(beta, v23.y, a3);
                a4 = fmaf(beta, v45.x, a4); a5 = fmaf(beta, v45.y, a5);
                a6 = fmaf(beta, v67.x, a6); a7 = fmaf(beta, v67.y, a7);
                l_sum += beta;
            }
        }
        if (saw_end) break;
        if (base + 16 < i_end) __syncthreads();
    }

    if (active) {
        float* dst = split_buf + ((static_cast<size_t>(tok) * n_heads + warp) * SPLITS + split) * kMtpSplitRowFloats;
        dst[c + 0] = a0; dst[c + 1] = a1; dst[c + 2] = a2; dst[c + 3] = a3;
        dst[c + 4] = a4; dst[c + 5] = a5; dst[c + 6] = a6; dst[c + 7] = a7;
        if (lane == 0) {
            dst[kMqaDim] = m_max;
            dst[kMqaDim + 1] = l_sum;
        }
    }
}

template <int SPLITS>
__device__ void dsa_sparse_mqa_attn_bf16_reduce_n_stage(
    int tok,
    int head,
    int tid,
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    const float* base = split_buf + (static_cast<size_t>(tok) * n_heads + head) * SPLITS * kMtpSplitRowFloats;
    float gm = -INFINITY;
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) gm = fmaxf(gm, base[s * kMtpSplitRowFloats + kMqaDim]);
    float gl = 0.0f;
    float ga = 0.0f;
#pragma unroll
    for (int s = 0; s < SPLITS; ++s) {
        const float* row = base + s * kMtpSplitRowFloats;
        const float sl = row[kMqaDim + 1];
        if (sl > 0.0f) {
            const float fac = __expf(row[kMqaDim] - gm);
            gl = fmaf(sl, fac, gl);
            ga = fmaf(row[tid], fac, ga);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    out[(static_cast<size_t>(tok) * n_heads + head) * kMqaDim + tid] = __float2bfloat16(ga * inv_l);
}

__device__ void dsa_sparse_mqa_attn_bf16_reduce_stage(
    int tok,
    int head,
    int tid,
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_attn_bf16_reduce_n_stage<kMtpSplitK>(tok, head, tid, split_buf, out, n_heads);
}

__device__ void dsa_sparse_mqa_attn_bf16_stage(
    int tok,
    int head,
    int tid,
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk,
    int n_heads,
    int q_stride = 0) {
    __shared__ float s_m[kMtpAttnWarps];
    __shared__ float s_l[kMtpAttnWarps];
    __shared__ float s_acc[kMtpAttnWarps][kMqaDim];

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qs = (q_stride > 0) ? q_stride : (n_heads * kMqaDim);
    const __nv_bfloat16* q_row = q_mqa + static_cast<size_t>(tok) * qs + static_cast<size_t>(head) * kMqaDim;

    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i] = __bfloat162float(q_row[lane + i * 32]) * kMqaScale;
    }

    const int32_t* sel = topk_indices + static_cast<size_t>(tok) * topk;
    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float av[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int idx = warp; idx < topk; idx += kMtpAttnWarps) {
        const int32_t slot = sel[idx];
        if (slot < 0) break;
        const __nv_bfloat16* row = kv_cache_bf16 + static_cast<size_t>(slot) * (2 * kMqaDim);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            dot = fmaf(qv[i], __bfloat162float(__ldcs(row + lane + i * 32)), dot);
        }
        const float score = warp_reduce_sum(dot);
        if (score > m_max) {
            const float alpha = (m_max == -INFINITY) ? 0.0f : __expf(m_max - score);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                av[i] = fmaf(av[i], alpha, __bfloat162float(__ldcs(row + kMqaDim + lane + i * 32)));
            }
            l_sum = fmaf(l_sum, alpha, 1.0f);
            m_max = score;
        } else if (score > m_max - 18.0f) {
            const float beta = __expf(score - m_max);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                av[i] = fmaf(beta, __bfloat162float(__ldcs(row + kMqaDim + lane + i * 32)), av[i]);
            }
            l_sum += beta;
        }
    }

    if (lane == 0) {
        s_m[warp] = m_max;
        s_l[warp] = l_sum;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[warp][lane + i * 32] = av[i];
    }
    __syncthreads();

    if (tid < kMqaDim) {
        float gm = -INFINITY;
#pragma unroll
        for (int w = 0; w < kMtpAttnWarps; ++w) gm = fmaxf(gm, s_m[w]);
        float gl = 0.0f, ga = 0.0f;
#pragma unroll
        for (int w = 0; w < kMtpAttnWarps; ++w) {
            if (s_l[w] > 0.0f) {
                const float fac = expf(s_m[w] - gm);
                gl = fmaf(s_l[w], fac, gl);
                ga = fmaf(s_acc[w][tid], fac, ga);
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        out[(static_cast<size_t>(tok) * n_heads + head) * kMqaDim + tid] = __float2bfloat16(ga * inv_l);
    }
}

// Vectorized 128-bit float4 512-thread argmax (4x wider loads, 2x threads vs legacy scalar 256-thread argmax).
__device__ void argmax_f32_v4_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];

    const float* row = logits + static_cast<size_t>(tok) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    const int v4 = vocab_size >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = tid; i4 < v4; i4 += 512) {
        const float4 v = __ldcs(row4 + i4);
        const int base = i4 << 2;
        if (v.x > best_v || (v.x == best_v && base < best_i)) { best_v = v.x; best_i = base; }
        if (v.y > best_v || (v.y == best_v && base + 1 < best_i)) { best_v = v.y; best_i = base + 1; }
        if (v.z > best_v || (v.z == best_v && base + 2 < best_i)) { best_v = v.z; best_i = base + 2; }
        if (v.w > best_v || (v.w == best_v && base + 3 < best_i)) { best_v = v.w; best_i = base + 3; }
    }
    for (int i = (v4 << 2) + tid; i < vocab_size; i += 512) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
        }
        out_ids[tok] = gi;
    }
}

// Single-pass float4 online-softmax + argmax (1 global read of 512 KB logits instead of 2 scalar passes!).
__device__ void argmax_softmax_f32_v4_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int vocab_size) {
    __shared__ float s_val[16];
    __shared__ int32_t s_idx[16];
    __shared__ float s_sum[16];

    const float* row = logits + static_cast<size_t>(tok) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    float sum_e = 0.0f;

    auto update_online = [&](float v, int32_t idx) {
        if (v > best_v) {
            sum_e = (best_v == -INFINITY) ? 1.0f : fmaf(sum_e, __expf(best_v - v), 1.0f);
            best_v = v;
            best_i = idx;
        } else {
            if (v == best_v && idx < best_i) best_i = idx;
            sum_e += __expf(v - best_v);
        }
    };

    const int v4 = vocab_size >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = tid; i4 < v4; i4 += 512) {
        const float4 v = __ldcs(row4 + i4);
        const int base = i4 << 2;
        update_online(v.x, base);
        update_online(v.y, base + 1);
        update_online(v.z, base + 2);
        update_online(v.w, base + 3);
    }
    for (int i = (v4 << 2) + tid; i < vocab_size; i += 512) {
        update_online(row[i], i);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        const float os = __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
        if (ov > best_v) {
            sum_e = fmaf(sum_e, (best_v == -INFINITY) ? 0.0f : __expf(best_v - ov), os);
            best_v = ov;
            best_i = oi;
        } else if (best_v > -INFINITY) {
            if (ov == best_v && oi < best_i) best_i = oi;
            sum_e += os * ((ov == -INFINITY) ? 0.0f : __expf(ov - best_v));
        }
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
        s_sum[warp] = sum_e;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
        }
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            if (s_val[w] > -INFINITY) tot = fmaf(s_sum[w], __expf(s_val[w] - gv), tot);
        }
        out_ids[tok] = gi;
        out_probs[tok] = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
}

__device__ void argmax_f32_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];

    const float* row = logits + static_cast<size_t>(tok) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    for (int i = tid; i < vocab_size; i += kThreads) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        out_ids[tok] = gi;
    }
}

__device__ void argmax_f32_part_stage(
    int split_idx,
    int tok,
    int tid,
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int vocab_size) {
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];

    const int chunk = (((vocab_size + kArgmaxSplits - 1) / kArgmaxSplits) + 3) & ~3;
    const int start = split_idx * chunk;
    const int end = min(vocab_size, start + chunk);
    const float* row = logits + static_cast<size_t>(tok) * vocab_size;

    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    if (start < end) {
        const bool aligned4 = ((reinterpret_cast<uintptr_t>(row + start) & 15u) == 0u);
        const int vec_n = aligned4 ? ((end - start) >> 2) : 0;
        const float4* row4 = aligned4 ? reinterpret_cast<const float4*>(row + start) : nullptr;
        for (int vi = tid; vi < vec_n; vi += kThreads) {
            const float4 q = row4[vi];
            const int base_i = start + (vi << 2);
            if (q.x > best_v || (q.x == best_v && base_i < best_i)) { best_v = q.x; best_i = base_i; }
            if (q.y > best_v || (q.y == best_v && (base_i + 1) < best_i)) { best_v = q.y; best_i = base_i + 1; }
            if (q.z > best_v || (q.z == best_v && (base_i + 2) < best_i)) { best_v = q.z; best_i = base_i + 2; }
            if (q.w > best_v || (q.w == best_v && (base_i + 3) < best_i)) { best_v = q.w; best_i = base_i + 3; }
        }
        const int tail_start = start + (vec_n << 2);
        for (int i = tail_start + tid; i < end; i += kThreads) {
            const float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = vocab_size;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        const int out_off = tok * kArgmaxSplits + split_idx;
        part_vals[out_off] = gv;
        part_ids[out_off] = gi;
    }
}

__device__ void argmax_f32_reduce_stage(
    int tok,
    int lane,
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    const int off0 = tok * kArgmaxSplits + lane;
    float best_v = part_vals[off0];
    int32_t best_i = part_ids[off0];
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
        out_ids[tok] = (best_i < vocab_size) ? best_i : 0;
    }
}

__device__ void argmax_softmax_f32_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int vocab_size) {
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];
    __shared__ float s_max;

    const float* row = logits + static_cast<size_t>(tok) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    for (int i = tid; i < vocab_size; i += kThreads) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        out_ids[tok] = gi;
        s_max = gv;
    }
    __syncthreads();

    const float m = s_max;
    float sum = 0.0f;
    for (int i = tid; i < vocab_size; i += kThreads) {
        sum += __expf(row[i] - m);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_val[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += s_val[w];
        out_probs[tok] = (tot > 0.0f) ? (1.0f / tot) : 1.0f;
    }
}

__device__ void argmax_val_idx_f32_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int vocab_size,
    int vocab_offset) {
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];

    const float* row = logits + static_cast<size_t>(tok) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    for (int i = tid; i < vocab_size; i += kThreads) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        out_vals[tok] = gv;
        out_ids[tok] = gi + vocab_offset;
    }
}

__device__ void argmax_softmax_partial_f32_stage(
    int tok,
    int tid,
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_z,
    int vocab_size) {
    __shared__ float s_val[kWarps];
    __shared__ int32_t s_idx[kWarps];
    __shared__ float s_max;

    const float* row = logits + static_cast<size_t>(tok) * vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = vocab_size;
    for (int i = tid; i < vocab_size; i += kThreads) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = -INFINITY;
        int32_t gi = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                gv = s_val[w];
                gi = s_idx[w];
            }
        }
        out_vals[tok] = gv;
        out_ids[tok] = gi;
        s_max = gv;
    }
    __syncthreads();
    const float m = s_max;
    float sum = 0.0f;
    for (int i = tid; i < vocab_size; i += kThreads) {
        sum += __expf(row[i] - m);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) s_val[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) tot += s_val[w];
        out_z[tok] = tot;
    }
}

__device__ __forceinline__ uint4 ld_u4_stream(const uint4* ptr) {
    return __ldcs(ptr);
}

__device__ __forceinline__ float dot_bf16x8_u4(uint4 w, uint4 x) {
    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
    const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.z));
    const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.w));
    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.x));
    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.y));
    const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.z));
    const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x.w));
    float s = w0.x * x0.x;
    s = fmaf(w0.y, x0.y, s);
    s = fmaf(w1.x, x1.x, s);
    s = fmaf(w1.y, x1.y, s);
    s = fmaf(w2.x, x2.x, s);
    s = fmaf(w2.y, x2.y, s);
    s = fmaf(w3.x, x3.x, s);
    s = fmaf(w3.y, x3.y, s);
    return s;
}

// Vectorized 256-bit `v8.u32 L1::no_allocate.L2::evict_first` BF16 GEMV (TILE_T tokens share each weight load; exact FP32 accumulation).
template <int TILE_T, int WARPS, bool OUT_F32>
__device__ void bf16_gemv_tiled_stage(
    int tok_base,
    int row_block,
    int tid,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    void* __restrict__ y_out,
    int num_tokens,
    int N,
    int K,
    float clamp_scale,
    float inv_clamp) {
    extern __shared__ uint4 sx_u4[];
    const int n_vec = K / 8;  // 8 BF16s per uint4
    const int valid_t = min(TILE_T, num_tokens - tok_base);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = row_block * WARPS + warp;
    const __nv_bfloat16* w_row_bf = (row < N) ? (w_bf16 + static_cast<size_t>(row) * K) : nullptr;
    const bool use_v8 = (row < N) && ((K & 15) == 0) && ((reinterpret_cast<uintptr_t>(w_row_bf) & 31u) == 0u);
    const int n_v8 = K / 16;
    const u32x8* w_row_v8 = use_v8 ? reinterpret_cast<const u32x8*>(w_row_bf) : nullptr;

    u32x8 wv_next{};
    if (use_v8 && lane < n_v8) {
        wv_next = ld_v8_u32_ef(w_row_v8 + lane);
    }

    for (int t = 0; t < valid_t; ++t) {
        const uint4* x_row = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(tok_base + t) * K);
        uint4* dst = sx_u4 + static_cast<size_t>(t) * n_vec;
        for (int i = tid; i < n_vec; i += WARPS * 32) dst[i] = x_row[i];
    }
    __syncthreads();
    if (row >= N) return;

    float acc[TILE_T];
#pragma unroll
    for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

    if (use_v8) {
        for (int i = lane; i < n_v8; i += 32) {
            const u32x8 wv = wv_next;
            if (i + 32 < n_v8) {
                wv_next = ld_v8_u32_ef(w_row_v8 + i + 32);
            }
            const uint4 w0 = make_uint4(wv.v[0], wv.v[1], wv.v[2], wv.v[3]);
            const uint4 w1 = make_uint4(wv.v[4], wv.v[5], wv.v[6], wv.v[7]);
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < valid_t) {
                    const size_t off = static_cast<size_t>(t) * n_vec + static_cast<size_t>(i) * 2u;
                    acc[t] += dot_bf16x8_u4(w0, sx_u4[off]) + dot_bf16x8_u4(w1, sx_u4[off + 1]);
                }
            }
        }
    } else {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_row_bf);
        int i = lane;
        for (; i + 32 < n_vec; i += 64) {
            const uint4 w0 = ld_u4_stream(w_row + i);
            const uint4 w1 = ld_u4_stream(w_row + i + 32);
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < valid_t) {
                    const size_t off = static_cast<size_t>(t) * n_vec;
                    acc[t] += dot_bf16x8_u4(w0, sx_u4[off + i]) + dot_bf16x8_u4(w1, sx_u4[off + i + 32]);
                }
            }
        }
        if (i < n_vec) {
            const uint4 w0 = ld_u4_stream(w_row + i);
#pragma unroll
            for (int t = 0; t < TILE_T; ++t) {
                if (t < valid_t) {
                    acc[t] += dot_bf16x8_u4(w0, sx_u4[static_cast<size_t>(t) * n_vec + i]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TILE_T; ++t) {
        if (t < valid_t) {
            float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    static_cast<float*>(y_out)[static_cast<size_t>(tok_base + t) * N + row] = sum;
                } else {
                    if (clamp_scale > 0.0f) {
                        const float c = clamp_scale * tanhf(sum * inv_clamp);
                        const float r = fmaxf(0.0f, c);
                        sum = r * r;
                    }
                    static_cast<__nv_bfloat16*>(y_out)[static_cast<size_t>(tok_base + t) * N + row] = __float2bfloat16(sum);
                }
            }
        }
    }
}

__device__ __forceinline__ void mma_bf16_m16n8k16_f32(
    float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 1-warp (32-thread) 16-row x (NTILES*8)-tok BF16->FP32 Tensor Core MMA with 256-bit v8.u32 ef streaming.
template <int NTILES>
__device__ void bf16_mma_v8_f32_stage(
    int row_block,
    int tok_block,
    int lane,
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens,
    int N,
    int K) {
    constexpr int kTileT = NTILES * 8;
    __shared__ __align__(32) uint32_t sw[16][68];
    const int r0 = row_block * 16;
    const int tok_base = tok_block * kTileT;
    if (r0 >= N) return;
    const int valid_t = min(kTileT, num_tokens - tok_base);
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int k_u32 = K / 2;
    const int n_chunks = K / 128;
    const uint32_t* w_base = reinterpret_cast<const uint32_t*>(w_bf16) + static_cast<size_t>(r0) * k_u32;
    const uint32_t* x_base = reinterpret_cast<const uint32_t*>(x_bf16);

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const int rsub = lane >> 3;
    const int lsub = lane & 7;
    const int valid_rows = min(16, N - r0);
    for (int c = 0; c < n_chunks; ++c) {
        const size_t col_u32 = static_cast<size_t>(c) * 64u;
        if (valid_rows == 16) {
#pragma unroll
            for (int rr = 0; rr < 16; rr += 4) {
                reinterpret_cast<u32x8*>(sw[rr + rsub])[lsub] =
                    ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + rsub) * k_u32 + col_u32) + lsub);
            }
        } else {
            for (int rr = 0; rr < 16; rr += 4) {
                if (rr + rsub < valid_rows) {
                    reinterpret_cast<u32x8*>(sw[rr + rsub])[lsub] =
                        ld_v8_u32_ef(reinterpret_cast<const u32x8*>(w_base + static_cast<size_t>(rr + rsub) * k_u32 + col_u32) + lsub);
                }
            }
        }
        __syncwarp();
        const uint32_t* rl = sw[group];
        const uint32_t* rh = sw[group + 8];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t af[4] = {
                rl[ks * 8 + tig], rh[ks * 8 + tig],
                rl[ks * 8 + 4 + tig], rh[ks * 8 + 4 + tig]
            };
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tk = nt * 8 + group;
                uint32_t b0 = 0u, b1 = 0u;
                if (tk < valid_t) {
                    const uint32_t* xp = x_base + static_cast<size_t>(tok_base + tk) * k_u32 + col_u32 + ks * 8;
                    b0 = __ldg(xp + tig);
                    b1 = __ldg(xp + 4 + tig);
                }
                mma_bf16_m16n8k16_f32(acc[nt], af, b0, b1);
            }
        }
        __syncwarp();
    }

    auto st = [&](int row, int tl, float v) {
        if (row < N && tl < valid_t) {
            y_f32[static_cast<size_t>(tok_base + tl) * N + row] = v;
        }
    };
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        st(r0 + group,     nt * 8 + tig * 2,     acc[nt][0]);
        st(r0 + group,     nt * 8 + tig * 2 + 1, acc[nt][1]);
        st(r0 + group + 8, nt * 8 + tig * 2,     acc[nt][2]);
        st(r0 + group + 8, nt * 8 + tig * 2 + 1, acc[nt][3]);
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kThreads) void embed_tile_wide_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    __nv_bfloat16* __restrict__ wide_streams,
    int hidden_size,
    int num_streams) {
    embed_tile_wide_stage(blockIdx.x, threadIdx.x, token_ids, emb_table, wide_streams, hidden_size, num_streams);
}

extern "C" __global__ __launch_bounds__(384, 2) void layernorm_bf16_3072_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_out,
    float eps) {
    layernorm_bf16_3072_stage(blockIdx.x, threadIdx.x, x_in, weight, bias, y_out, eps);
}

extern "C" __global__ __launch_bounds__(384, 2) void rmsnorm_bf16_3072_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ y_out,
    float eps) {
    rmsnorm_bf16_3072_stage(blockIdx.x, threadIdx.x, x_in, weight, y_out, eps);
}

extern "C" __global__ __launch_bounds__(384, 2) void dual_rmsnorm_bf16_3072_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w1,
    __nv_bfloat16* __restrict__ y1,
    const float* __restrict__ w2,
    __nv_bfloat16* __restrict__ y2,
    float eps) {
    dual_rmsnorm_bf16_3072_stage(blockIdx.x, threadIdx.x, x_in, w1, y1, w2, y2, eps);
}

extern "C" __global__ __launch_bounds__(384, 2) void bf16_add_rmsnorm_3072_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    float eps) {
    bf16_add_rmsnorm_3072_stage(blockIdx.x, threadIdx.x, a, b, res_out, weight, norm_out, eps);
}

extern "C" __global__ __launch_bounds__(384, 2) void bf16_add3_rmsnorm_3072_kernel(
    const __nv_bfloat16* __restrict__ base_in,
    const __nv_bfloat16* __restrict__ u1,
    const __nv_bfloat16* __restrict__ u2,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_bf16,
    float* __restrict__ norm_f32,
    float eps) {
    bf16_add3_rmsnorm_3072_stage(blockIdx.x, threadIdx.x, base_in, u1, u2, res_out, weight, norm_bf16, norm_f32, eps);
}

extern "C" __global__ __launch_bounds__(384, 2) void mtp_megatron_concat_norm_3072_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    const __nv_bfloat16* __restrict__ h_prev,
    const float* __restrict__ norm_e_w,
    const float* __restrict__ norm_h_w,
    __nv_bfloat16* __restrict__ out_2d,
    float eps) {
    mtp_megatron_concat_norm_3072_stage(
        blockIdx.x, threadIdx.x, token_ids, emb_table, h_prev, norm_e_w, norm_h_w, out_2d, eps);
}

extern "C" __global__ __launch_bounds__(512, 2) void argmax_f32_v4_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    argmax_f32_v4_stage(blockIdx.x, threadIdx.x, logits, out_ids, vocab_size);
}

extern "C" __global__ __launch_bounds__(512, 2) void argmax_softmax_f32_v4_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int vocab_size) {
    argmax_softmax_f32_v4_stage(blockIdx.x, threadIdx.x, logits, out_ids, out_probs, vocab_size);
}

extern "C" __global__ __launch_bounds__(kThreads) void layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    __nv_bfloat16* __restrict__ y_out,
    int hidden_size,
    float eps) {
    layernorm_bf16_stage(blockIdx.x, threadIdx.x, x_in, weight, bias, y_out, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ y_out,
    int hidden_size,
    float eps) {
    rmsnorm_bf16_stage(blockIdx.x, threadIdx.x, x_in, weight, y_out, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void dual_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ w1,
    __nv_bfloat16* __restrict__ y1,
    const float* __restrict__ w2,
    __nv_bfloat16* __restrict__ y2,
    int hidden_size,
    float eps) {
    dual_rmsnorm_bf16_stage(blockIdx.x, threadIdx.x, x_in, w1, y1, w2, y2, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void bf16_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    int hidden_size,
    float eps) {
    bf16_add_rmsnorm_stage(blockIdx.x, threadIdx.x, a, b, res_out, weight, norm_out, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void bf16_add3_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ base_in,
    const __nv_bfloat16* __restrict__ u1,
    const __nv_bfloat16* __restrict__ u2,
    __nv_bfloat16* __restrict__ res_out,
    const float* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_bf16,
    float* __restrict__ norm_f32,
    int hidden_size,
    float eps) {
    bf16_add3_rmsnorm_stage(blockIdx.x, threadIdx.x, base_in, u1, u2, res_out, weight, norm_bf16, norm_f32, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void mtp_megatron_concat_norm_kernel(
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ emb_table,
    const __nv_bfloat16* __restrict__ h_prev,
    const float* __restrict__ norm_e_w,
    const float* __restrict__ norm_h_w,
    __nv_bfloat16* __restrict__ out_2d,
    int hidden_size,
    float eps) {
    mtp_megatron_concat_norm_stage(
        blockIdx.x, threadIdx.x, token_ids, emb_table, h_prev, norm_e_w, norm_h_w, out_2d, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(kThreads) void bf16_add_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

extern "C" __global__ __launch_bounds__(kThreads) void bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ in,
    float* __restrict__ out,
    int64_t count) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __bfloat162float(in[i]);
}

extern "C" __global__ __launch_bounds__(kThreads) void cpu_rows_weighted_accum_kernel(
    const float* __restrict__ h_rows_dev,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ row_idx,
    const float* __restrict__ weights,
    float* __restrict__ y_lat_accum,
    int n_lat) {
    const int e = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_lat) return;
    const int tok = tok_idx[e];
    const int row = row_idx[e];
    const float v = h_rows_dev[static_cast<size_t>(row) * n_lat + d] * weights[e];
    atomicAdd(&y_lat_accum[static_cast<size_t>(tok) * n_lat + d], v);
}

extern "C" __global__ __launch_bounds__(kThreads) void bf16_to_q8_0_rows_kernel(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ w_q8_0,
    int n_cols) {
    bf16_to_q8_0_rows_stage(blockIdx.x, blockIdx.y, threadIdx.x, w_bf16, w_q8_0, n_cols);
}

extern "C" __global__ __launch_bounds__(kMqaDim) void dsa_kv_write_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    int kv_stride,
    const int32_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ kv_cache_bf16) {
    const int tok = blockIdx.x;
    const int d = threadIdx.x;
    const int32_t slot = slot_mapping[tok];
    if (slot < 0) return;
    __nv_bfloat16* dst = kv_cache_bf16 + static_cast<size_t>(slot) * (2 * kMqaDim);
    dst[d] = k_mqa[static_cast<size_t>(tok) * kv_stride + d];
    dst[kMqaDim + d] = v_mqa[static_cast<size_t>(tok) * kv_stride + d];
}

extern "C" __global__ __launch_bounds__(kMtpAttnThreads) void dsa_sparse_mqa_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_attn_bf16_stage(blockIdx.y, blockIdx.x, threadIdx.x, q_mqa, kv_cache_bf16, topk_indices, out, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(kThreads) void argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    argmax_f32_stage(blockIdx.x, threadIdx.x, logits, out_ids, vocab_size);
}

extern "C" __global__ __launch_bounds__(64) void bf16_gemv_bf16_t1_w2_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    bf16_gemv_tiled_stage<1, 2, false>(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128) void bf16_gemv_bf16_t1_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    bf16_gemv_tiled_stage<1, 4, false>(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(64) void bf16_gemv_bf16_t4_w2_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    bf16_gemv_tiled_stage<4, 2, false>(blockIdx.y * 4, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(128) void bf16_gemv_bf16_t4_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ y_bf16,
    int num_tokens, int N, int K, float clamp_scale, float inv_clamp) {
    bf16_gemv_tiled_stage<4, 4, false>(blockIdx.y * 4, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_scale, inv_clamp);
}

extern "C" __global__ __launch_bounds__(64) void bf16_gemv_f32_t1_w2_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    bf16_gemv_tiled_stage<1, 2, true>(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K, 0.0f, 0.0f);
}

extern "C" __global__ __launch_bounds__(128) void bf16_gemv_f32_t1_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    bf16_gemv_tiled_stage<1, 4, true>(blockIdx.y, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K, 0.0f, 0.0f);
}

extern "C" __global__ __launch_bounds__(128) void bf16_gemv_f32_t4_w4_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens, int N, int K) {
    bf16_gemv_tiled_stage<4, 4, true>(blockIdx.y * 4, blockIdx.x, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K, 0.0f, 0.0f);
}

void launch_embed_tile_wide(
    const int32_t* token_ids,
    const __nv_bfloat16* emb_table,
    __nv_bfloat16* wide_streams,
    int num_tokens,
    int hidden_size,
    int num_streams,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    embed_tile_wide_kernel<<<num_tokens, kThreads, 0, stream>>>(
        token_ids, emb_table, wide_streams, hidden_size, num_streams);
}

void launch_layernorm_bf16(
    const __nv_bfloat16* x_in,
    const float* weight,
    const float* bias,
    __nv_bfloat16* y_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    if (hidden_size == 3072) {
        layernorm_bf16_3072_kernel<<<num_tokens, 384, 0, stream>>>(x_in, weight, bias, y_out, eps);
        return;
    }
    layernorm_bf16_kernel<<<num_tokens, kThreads, 0, stream>>>(x_in, weight, bias, y_out, hidden_size, eps);
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x_in,
    const float* weight,
    __nv_bfloat16* y_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    if (hidden_size == 3072) {
        rmsnorm_bf16_3072_kernel<<<num_tokens, 384, 0, stream>>>(x_in, weight, y_out, eps);
        return;
    }
    rmsnorm_bf16_kernel<<<num_tokens, kThreads, 0, stream>>>(x_in, weight, y_out, hidden_size, eps);
}

void launch_mtp_megatron_concat_norm(
    const int32_t* token_ids,
    const __nv_bfloat16* emb_table,
    const __nv_bfloat16* h_prev,
    const float* norm_e_w,
    const float* norm_h_w,
    __nv_bfloat16* out_2d,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    if (hidden_size == 3072) {
        mtp_megatron_concat_norm_3072_kernel<<<num_tokens, 384, 0, stream>>>(
            token_ids, emb_table, h_prev, norm_e_w, norm_h_w, out_2d, eps);
        return;
    }
    mtp_megatron_concat_norm_kernel<<<num_tokens, kThreads, 0, stream>>>(
        token_ids, emb_table, h_prev, norm_e_w, norm_h_w, out_2d, hidden_size, eps);
}

void launch_bf16_add(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) return;
    const int grid = static_cast<int>((count + kThreads - 1) / kThreads);
    bf16_add_kernel<<<grid, kThreads, 0, stream>>>(a, b, out, count);
}

void launch_bf16_to_f32(
    const __nv_bfloat16* in,
    float* out,
    int64_t count,
    cudaStream_t stream) {
    if (count <= 0) return;
    const int grid = static_cast<int>((count + kThreads - 1) / kThreads);
    bf16_to_f32_kernel<<<grid, kThreads, 0, stream>>>(in, out, count);
}

void launch_cpu_rows_weighted_accum(
    const float* h_rows_dev,
    const int32_t* tok_idx,
    const int32_t* row_idx,
    const float* weights,
    float* y_lat_accum,
    int n_cpu_entries,
    int n_lat,
    cudaStream_t stream) {
    if (n_cpu_entries <= 0 || n_lat <= 0) return;
    const dim3 grid((n_lat + kThreads - 1) / kThreads, n_cpu_entries);
    cpu_rows_weighted_accum_kernel<<<grid, kThreads, 0, stream>>>(
        h_rows_dev, tok_idx, row_idx, weights, y_lat_accum, n_lat);
}

void launch_bf16_to_q8_0_rows(
    const __nv_bfloat16* w_bf16,
    uint8_t* w_q8_0,
    int64_t n_rows,
    int n_cols,
    cudaStream_t stream) {
    if (n_rows <= 0 || n_cols <= 0) return;
    const int nb = n_cols / 32;
    const dim3 grid(static_cast<unsigned int>(n_rows), (nb + kWarps - 1) / kWarps);
    bf16_to_q8_0_rows_kernel<<<grid, kThreads, 0, stream>>>(w_bf16, w_q8_0, n_cols);
}

void launch_dsa_kv_write_bf16(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    __nv_bfloat16* kv_cache_bf16,
    int num_tokens,
    cudaStream_t stream,
    int kv_stride) {
    if (num_tokens <= 0) return;
    dsa_kv_write_bf16_kernel<<<num_tokens, kMqaDim, 0, stream>>>(k_mqa, v_mqa, kv_stride, slot_mapping, kv_cache_bf16);
}

extern "C" __global__ __launch_bounds__(kMtpSplitThreads) void dsa_sparse_mqa_attn_bf16_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_attn_bf16_splitk_stage(blockIdx.z, blockIdx.x, blockIdx.y, threadIdx.x,
                                          q_mqa, kv_cache_bf16, topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(kMqaDim) void dsa_sparse_mqa_attn_bf16_reduce_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_attn_bf16_reduce_stage(blockIdx.y, blockIdx.x, threadIdx.x, split_buf, out, n_heads);
}

extern "C" __global__ __launch_bounds__(512, 2) void dsa_sparse_mqa_attn_bf16_shared16_s48_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    const __nv_bfloat16* __restrict__ kv_cache_bf16,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    dsa_sparse_mqa_attn_bf16_shared16_splitk_stage<48>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        q_mqa, kv_cache_bf16, topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(kMqaDim) void dsa_sparse_mqa_attn_bf16_reduce_s48_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ out,
    int n_heads) {
    dsa_sparse_mqa_attn_bf16_reduce_n_stage<48>(
        static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        split_buf, out, n_heads);
}

void launch_dsa_sparse_mqa_attn_bf16(
    const __nv_bfloat16* q_mqa,
    const __nv_bfloat16* kv_cache_bf16,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch,
    int n_heads,
    int q_stride) {
    if (num_tokens <= 0 || topk <= 0 || n_heads <= 0) return;
    if (split_scratch != nullptr && topk >= 256 && num_tokens == 1 && n_heads <= kMqaHeads) {
        const dim3 grid_split(48u, 1u);
        dsa_sparse_mqa_attn_bf16_shared16_s48_kernel<<<grid_split, 512, 0, stream>>>(
            q_mqa, kv_cache_bf16, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), 1u);
        dsa_sparse_mqa_attn_bf16_reduce_s48_kernel<<<grid_red, kMqaDim, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    if (split_scratch != nullptr && topk >= 256) {
        const dim3 grid_split(static_cast<unsigned>(n_heads), kMtpSplitK, static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_attn_bf16_splitk_kernel<<<grid_split, kMtpSplitThreads, 0, stream>>>(
            q_mqa, kv_cache_bf16, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_attn_bf16_reduce_kernel<<<grid_red, kMqaDim, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
    dsa_sparse_mqa_attn_bf16_kernel<<<grid, kMtpAttnThreads, 0, stream>>>(q_mqa, kv_cache_bf16, topk_indices, out, topk, n_heads, q_stride);
}

namespace {

__device__ __forceinline__ int mtp_kv_batch_session(const MtpKvBatchCaches& c, int tok) {
    int s = 0;
#pragma unroll
    for (int i = 0; i < 15; ++i) {
        if (i + 1 < c.n_sessions && tok >= c.row_end[i]) ++s;
    }
    return s;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
__global__ void mtp_draft_cond_kernel(
    float* __restrict__ conf, int32_t* __restrict__ mtp_slots, int batch_size,
    int step, int max_d, float thresh, float drop0_thresh, unsigned long long h_next) {
    bool any_keep = false;
    for (int b = 0; b < batch_size; ++b) {
        bool alive = (mtp_slots == nullptr || mtp_slots[step * batch_size + b] >= 0);
        float prod = 1.0f;
        if (alive) {
            for (int i = 0; i <= step; ++i) {
                const float c = conf[i * batch_size + b];
                if (c < 0.0f) {
                    alive = false;
                    break;
                }
                prod *= c;
            }
        }
        if (!alive) {
            conf[step * batch_size + b] = -1.0f;
        }
        if (step == 0 && alive && drop0_thresh > 0.0f && prod < drop0_thresh) {
            conf[b] = -1.0f;
            alive = false;
        }
        if (alive && prod >= thresh) {
            any_keep = true;
        } else {
            for (int k = step + 1; k < max_d; ++k) {
                conf[k * batch_size + b] = -1.0f;
                if (mtp_slots != nullptr) mtp_slots[k * batch_size + b] = -1;
            }
        }
    }
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(h_next), any_keep ? 1u : 0u);
}
#endif

}  // namespace

extern "C" __global__ __launch_bounds__(kMqaDim) void dsa_kv_write_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ k_mqa,
    const __nv_bfloat16* __restrict__ v_mqa,
    int kv_stride,
    const int32_t* __restrict__ slot_mapping,
    MtpKvBatchCaches caches) {
    const int tok = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const int32_t slot = slot_mapping[tok];
    if (slot < 0) return;
    const int s = mtp_kv_batch_session(caches, tok);
    __nv_bfloat16* dst = caches.kv[s] + static_cast<size_t>(slot) * (2 * kMqaDim);
    dst[d] = k_mqa[static_cast<size_t>(tok) * kv_stride + d];
    dst[kMqaDim + d] = v_mqa[static_cast<size_t>(tok) * kv_stride + d];
}

extern "C" __global__ __launch_bounds__(kMtpSplitThreads) void dsa_sparse_mqa_attn_bf16_splitk_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    MtpKvBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ split_buf,
    int topk,
    int n_heads,
    int q_stride) {
    const int tok = static_cast<int>(blockIdx.z);
    const int s = mtp_kv_batch_session(caches, tok);
    dsa_sparse_mqa_attn_bf16_splitk_stage(tok, blockIdx.x, blockIdx.y, threadIdx.x,
                                          q_mqa, caches.kv[s], topk_indices, split_buf, topk, n_heads, q_stride);
}

extern "C" __global__ __launch_bounds__(kMtpAttnThreads) void dsa_sparse_mqa_attn_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ q_mqa,
    MtpKvBatchCaches caches,
    const int32_t* __restrict__ topk_indices,
    __nv_bfloat16* __restrict__ out,
    int topk,
    int n_heads,
    int q_stride) {
    const int tok = static_cast<int>(blockIdx.y);
    const int s = mtp_kv_batch_session(caches, tok);
    dsa_sparse_mqa_attn_bf16_stage(tok, blockIdx.x, threadIdx.x, q_mqa, caches.kv[s], topk_indices, out, topk, n_heads, q_stride);
}

void launch_dsa_kv_write_bf16_batch(
    const __nv_bfloat16* k_mqa,
    const __nv_bfloat16* v_mqa,
    const int32_t* slot_mapping,
    MtpKvBatchCaches caches,
    int num_tokens,
    cudaStream_t stream,
    int kv_stride) {
    if (num_tokens <= 0) return;
    dsa_kv_write_bf16_batch_kernel<<<num_tokens, kMqaDim, 0, stream>>>(k_mqa, v_mqa, kv_stride, slot_mapping, caches);
}

void launch_dsa_sparse_mqa_attn_bf16_batch(
    const __nv_bfloat16* q_mqa,
    MtpKvBatchCaches caches,
    const int32_t* topk_indices,
    __nv_bfloat16* out,
    int num_tokens,
    int topk,
    cudaStream_t stream,
    float* split_scratch,
    int n_heads,
    int q_stride) {
    if (num_tokens <= 0 || topk <= 0 || n_heads <= 0) return;
    if (split_scratch != nullptr && topk >= 256) {
        const dim3 grid_split(static_cast<unsigned>(n_heads), kMtpSplitK, static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_attn_bf16_splitk_batch_kernel<<<grid_split, kMtpSplitThreads, 0, stream>>>(
            q_mqa, caches, topk_indices, split_scratch, topk, n_heads, q_stride);
        const dim3 grid_red(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
        dsa_sparse_mqa_attn_bf16_reduce_kernel<<<grid_red, kMqaDim, 0, stream>>>(split_scratch, out, n_heads);
        return;
    }
    const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(num_tokens));
    dsa_sparse_mqa_attn_bf16_batch_kernel<<<grid, kMtpAttnThreads, 0, stream>>>(q_mqa, caches, topk_indices, out, topk, n_heads, q_stride);
}

bool launch_mtp_draft_cond(
    float* conf,
    int32_t* mtp_slots,
    int batch_size,
    int step,
    int max_d,
    float thresh,
    unsigned long long h_next,
    cudaStream_t stream,
    float drop0_thresh) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    mtp_draft_cond_kernel<<<1, 1, 0, stream>>>(conf, mtp_slots, batch_size, step, max_d, thresh, drop0_thresh, h_next);
    return true;
#else
    (void) conf; (void) mtp_slots; (void) batch_size; (void) step; (void) max_d; (void) thresh; (void) h_next; (void) stream; (void) drop0_thresh;
    return false;
#endif
}

extern "C" __global__ __launch_bounds__(kThreads) void argmax_f32_part_kernel(
    const float* __restrict__ logits,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int vocab_size) {
    argmax_f32_part_stage(blockIdx.x, blockIdx.y, threadIdx.x, logits, part_vals, part_ids, vocab_size);
}

extern "C" __global__ __launch_bounds__(32) void argmax_f32_reduce_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    int32_t* __restrict__ out_ids,
    int vocab_size) {
    argmax_f32_reduce_stage(blockIdx.x, threadIdx.x, part_vals, part_ids, out_ids, vocab_size);
}

void launch_argmax_f32(
    const float* logits,
    int32_t* out_ids,
    int num_tokens,
    int vocab_size,
    cudaStream_t stream,
    float* part_vals,
    int32_t* part_ids) {
    if (num_tokens <= 0 || vocab_size <= 0) return;
    if (part_vals != nullptr && part_ids != nullptr && vocab_size >= 16384) {
        const dim3 grid(kArgmaxSplits, static_cast<unsigned>(num_tokens));
        argmax_f32_part_kernel<<<grid, kThreads, 0, stream>>>(logits, part_vals, part_ids, vocab_size);
        argmax_f32_reduce_kernel<<<static_cast<unsigned>(num_tokens), 32, 0, stream>>>(
            part_vals, part_ids, out_ids, vocab_size);
        return;
    }
    if ((vocab_size & 3) == 0 && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u)) {
        argmax_f32_v4_kernel<<<num_tokens, 512, 0, stream>>>(logits, out_ids, vocab_size);
        return;
    }
    argmax_f32_kernel<<<num_tokens, kThreads, 0, stream>>>(logits, out_ids, vocab_size);
}

extern "C" __global__ __launch_bounds__(kThreads) void argmax_softmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs,
    int vocab_size) {
    argmax_softmax_f32_stage(blockIdx.x, threadIdx.x, logits, out_ids, out_probs, vocab_size);
}

void launch_argmax_softmax_f32(
    const float* logits,
    int32_t* out_ids,
    float* out_probs,
    int num_tokens,
    int vocab_size,
    cudaStream_t stream) {
    if (num_tokens <= 0 || vocab_size <= 0) return;
    if ((vocab_size & 3) == 0 && ((reinterpret_cast<uintptr_t>(logits) & 15u) == 0u)) {
        argmax_softmax_f32_v4_kernel<<<num_tokens, 512, 0, stream>>>(logits, out_ids, out_probs, vocab_size);
        return;
    }
    argmax_softmax_f32_kernel<<<num_tokens, kThreads, 0, stream>>>(logits, out_ids, out_probs, vocab_size);
}

extern "C" __global__ __launch_bounds__(kThreads) void argmax_val_idx_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int vocab_size,
    int vocab_offset) {
    argmax_val_idx_f32_stage(blockIdx.x, threadIdx.x, logits, out_vals, out_ids, vocab_size, vocab_offset);
}

void launch_argmax_val_idx_f32(
    const float* logits,
    float* out_vals,
    int32_t* out_ids,
    int num_tokens,
    int vocab_size,
    int vocab_offset,
    cudaStream_t stream) {
    if (num_tokens <= 0 || vocab_size <= 0) return;
    argmax_val_idx_f32_kernel<<<num_tokens, kThreads, 0, stream>>>(logits, out_vals, out_ids, vocab_size, vocab_offset);
}

extern "C" __global__ __launch_bounds__(kThreads) void argmax_softmax_partial_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_z,
    int vocab_size) {
    argmax_softmax_partial_f32_stage(blockIdx.x, threadIdx.x, logits, out_vals, out_ids, out_z, vocab_size);
}

void launch_argmax_softmax_partial_f32(
    const float* logits,
    float* out_vals,
    int32_t* out_ids,
    float* out_z,
    int num_tokens,
    int vocab_size,
    cudaStream_t stream) {
    if (num_tokens <= 0 || vocab_size <= 0) return;
    argmax_softmax_partial_f32_kernel<<<num_tokens, kThreads, 0, stream>>>(logits, out_vals, out_ids, out_z, vocab_size);
}

void launch_bf16_gemv_bf16(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_bf16,
    __nv_bfloat16* y_bf16,
    int num_tokens,
    int N,
    int K,
    float clamp_relu2_scale,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0) return;
    const float inv_clamp = (clamp_relu2_scale > 0.0f) ? (1.0f / clamp_relu2_scale) : 0.0f;
    const size_t smem_t1 = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (num_tokens >= 2 && smem_t1 * 4u <= 48000u) {
        if (N <= 1024) {
            const dim3 grid((N + 1) / 2, (num_tokens + 3) / 4);
            bf16_gemv_bf16_t4_w2_kernel<<<grid, 64, smem_t1 * 4u, stream>>>(
                x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
        } else {
            const dim3 grid((N + 3) / 4, (num_tokens + 3) / 4);
            bf16_gemv_bf16_t4_w4_kernel<<<grid, 128, smem_t1 * 4u, stream>>>(
                x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
        }
    } else if (N <= 1024) {
        const dim3 grid((N + 1) / 2, num_tokens);
        bf16_gemv_bf16_t1_w2_kernel<<<grid, 64, smem_t1, stream>>>(
            x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
    } else {
        const dim3 grid((N + 3) / 4, num_tokens);
        bf16_gemv_bf16_t1_w4_kernel<<<grid, 128, smem_t1, stream>>>(
            x_bf16, w_bf16, y_bf16, num_tokens, N, K, clamp_relu2_scale, inv_clamp);
    }
}

void launch_bf16_gemv_f32(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_bf16,
    float* y_f32,
    int num_tokens,
    int N,
    int K,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0) return;
    const size_t smem_t1 = static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (num_tokens >= 2 && smem_t1 * 4u <= 48000u) {
        const dim3 grid((N + 3) / 4, (num_tokens + 3) / 4);
        bf16_gemv_f32_t4_w4_kernel<<<grid, 128, smem_t1 * 4u, stream>>>(
            x_bf16, w_bf16, y_f32, num_tokens, N, K);
    } else if (N <= 1024) {
        const dim3 grid((N + 1) / 2, num_tokens);
        bf16_gemv_f32_t1_w2_kernel<<<grid, 64, smem_t1, stream>>>(
            x_bf16, w_bf16, y_f32, num_tokens, N, K);
    } else {
        const dim3 grid((N + 3) / 4, num_tokens);
        bf16_gemv_f32_t1_w4_kernel<<<grid, 128, smem_t1, stream>>>(
            x_bf16, w_bf16, y_f32, num_tokens, N, K);
    }
}

extern "C" __global__ __launch_bounds__(32, 8) void bf16_mma_v8_f32_n8_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens,
    int N,
    int K) {
    bf16_mma_v8_f32_stage<1>(blockIdx.x, blockIdx.y, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(32, 8) void bf16_mma_v8_f32_n16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens,
    int N,
    int K) {
    bf16_mma_v8_f32_stage<2>(blockIdx.x, blockIdx.y, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K);
}

extern "C" __global__ __launch_bounds__(32, 8) void bf16_mma_v8_f32_n32_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ y_f32,
    int num_tokens,
    int N,
    int K) {
    bf16_mma_v8_f32_stage<4>(blockIdx.x, blockIdx.y, threadIdx.x, x_bf16, w_bf16, y_f32, num_tokens, N, K);
}

void launch_bf16_mma_f32(
    const __nv_bfloat16* x_bf16,
    const __nv_bfloat16* w_bf16,
    float* y_f32,
    int num_tokens,
    int N,
    int K,
    cudaStream_t stream) {
    if (num_tokens <= 0 || N <= 0 || K <= 0 || (K % 128) != 0) return;
    const unsigned row_blocks = static_cast<unsigned>((N + 15) / 16);
    if (num_tokens <= 8) {
        bf16_mma_v8_f32_n8_kernel<<<dim3(row_blocks, 1u), 32, 0, stream>>>(x_bf16, w_bf16, y_f32, num_tokens, N, K);
    } else if (num_tokens <= 16) {
        bf16_mma_v8_f32_n16_kernel<<<dim3(row_blocks, 1u), 32, 0, stream>>>(x_bf16, w_bf16, y_f32, num_tokens, N, K);
    } else {
        const unsigned tok_blocks = static_cast<unsigned>((num_tokens + 31) / 32);
        bf16_mma_v8_f32_n32_kernel<<<dim3(row_blocks, tok_blocks), 32, 0, stream>>>(x_bf16, w_bf16, y_f32, num_tokens, N, K);
    }
}

void launch_dual_rmsnorm_bf16(
    const __nv_bfloat16* x_in,
    const float* weight1,
    __nv_bfloat16* y_out1,
    const float* weight2,
    __nv_bfloat16* y_out2,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    if (hidden_size == 3072) {
        dual_rmsnorm_bf16_3072_kernel<<<num_tokens, 384, 0, stream>>>(x_in, weight1, y_out1, weight2, y_out2, eps);
        return;
    }
    dual_rmsnorm_bf16_kernel<<<num_tokens, kThreads, 0, stream>>>(
        x_in, weight1, y_out1, weight2, y_out2, hidden_size, eps);
}

void launch_bf16_add_rmsnorm(
    const __nv_bfloat16* a,
    const __nv_bfloat16* b,
    __nv_bfloat16* res_out,
    const float* weight,
    __nv_bfloat16* norm_out,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    if (hidden_size == 3072) {
        bf16_add_rmsnorm_3072_kernel<<<num_tokens, 384, 0, stream>>>(a, b, res_out, weight, norm_out, eps);
        return;
    }
    bf16_add_rmsnorm_kernel<<<num_tokens, kThreads, 0, stream>>>(
        a, b, res_out, weight, norm_out, hidden_size, eps);
}

void launch_bf16_add3_rmsnorm(
    const __nv_bfloat16* base,
    const __nv_bfloat16* u1,
    const __nv_bfloat16* u2,
    __nv_bfloat16* res_out,
    const float* weight,
    __nv_bfloat16* norm_bf16,
    float* norm_f32,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size <= 0) return;
    if (hidden_size == 3072) {
        bf16_add3_rmsnorm_3072_kernel<<<num_tokens, 384, 0, stream>>>(
            base, u1, u2, res_out, weight, norm_bf16, norm_f32, eps);
        return;
    }
    bf16_add3_rmsnorm_kernel<<<num_tokens, kThreads, 0, stream>>>(
        base, u1, u2, res_out, weight, norm_bf16, norm_f32, hidden_size, eps);
}

extern "C" __global__ __launch_bounds__(384, 2) void layernorm_quant_swz_3072_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    uint32_t* __restrict__ q_u32,
    uint8_t* __restrict__ scale_swz,
    int num_tokens,
    float eps) {
    layernorm_quant_swz_3072_stage(
        static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
        x_in, weight, bias, q_u32, scale_swz, num_tokens, eps);
}

void launch_layernorm_quant_swz(
    const __nv_bfloat16* x_in,
    const float* weight,
    const float* bias,
    uint8_t* q_fp8,
    uint8_t* scale_swz,
    int num_tokens,
    int hidden_size,
    float eps,
    cudaStream_t stream) {
    if (num_tokens <= 0 || hidden_size != 3072 || q_fp8 == nullptr || scale_swz == nullptr) return;
    const int m_pad = ((num_tokens + 127) / 128) * 128;
    layernorm_quant_swz_3072_kernel<<<m_pad, 384, 0, stream>>>(
        x_in, weight, bias, reinterpret_cast<uint32_t*>(q_fp8), scale_swz, num_tokens, eps);
}

}  // namespace basalt::models::nemochonk
