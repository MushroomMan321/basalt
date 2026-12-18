// src/core/tp_comm_kernels.cu - lightweight GPU helpers for TpComm (BF16/FP32 sum, sortable argmax key pack, 2-rank softmax merge).
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::core::tp_detail {
namespace {

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_f32(uint32_t ord) {
    const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    return __uint_as_float(u);
}

__device__ void bf16_add_inplace_stage(int64_t idx, __nv_bfloat16* __restrict__ dst,
                                       const __nv_bfloat16* __restrict__ peer, int64_t count) {
    if (idx < count) {
        dst[idx] = __float2bfloat16(__bfloat162float(dst[idx]) + __bfloat162float(peer[idx]));
    }
}

__device__ void f32_add_inplace_stage(int64_t idx, float* __restrict__ dst,
                                      const float* __restrict__ peer, int64_t count) {
    if (idx < count) {
        dst[idx] += peer[idx];
    }
}

__device__ void pack_argmax_u64_stage(int i, const float* __restrict__ vals, const int32_t* __restrict__ ids,
                                      uint64_t* __restrict__ keys, int count) {
    if (i < count) {
        const uint64_t hi = static_cast<uint64_t>(f32_to_ordered_u32(vals[i]));
        const uint64_t lo = static_cast<uint64_t>(~static_cast<uint32_t>(ids[i]));
        keys[i] = (hi << 32) | lo;
    }
}

__device__ void unpack_argmax_u64_stage(int i, const uint64_t* __restrict__ keys,
                                        float* __restrict__ vals, int32_t* __restrict__ ids, int count) {
    if (i < count) {
        const uint64_t k = keys[i];
        vals[i] = ordered_u32_to_f32(static_cast<uint32_t>(k >> 32));
        ids[i] = static_cast<int32_t>(~static_cast<uint32_t>(k & 0xFFFFFFFFull));
    }
}

__device__ void pack_softmax_part_stage(int i, const float* __restrict__ vals, const int32_t* __restrict__ ids,
                                        const float* __restrict__ z_or_prob, int32_t vocab_offset, int z_is_prob,
                                        uint4* __restrict__ out_part, int count) {
    if (i < count) {
        const float v = vals[i];
        const int32_t gid = ids[i] + vocab_offset;
        float z = z_or_prob[i];
        if (z_is_prob) {
            z = (z > 1e-12f) ? (1.0f / z) : 1e12f;
        }
        out_part[i] = make_uint4(__float_as_uint(v), static_cast<uint32_t>(gid), __float_as_uint(z), 0u);
    }
}

__device__ void combine_softmax_parts_stage(int i, const uint4* __restrict__ all_parts, int world_size,
                                            int32_t* __restrict__ out_ids, float* __restrict__ out_probs, int count) {
    if (i >= count) return;
    float best_v = -INFINITY;
    int32_t best_id = 0;
    for (int r = 0; r < world_size; ++r) {
        const uint4 p = all_parts[r * count + i];
        const float v = __uint_as_float(p.x);
        const int32_t id = static_cast<int32_t>(p.y);
        if (r == 0 || v > best_v || (v == best_v && id < best_id)) {
            best_v = v;
            best_id = id;
        }
    }
    float total_z = 0.0f;
    for (int r = 0; r < world_size; ++r) {
        const uint4 p = all_parts[r * count + i];
        const float v = __uint_as_float(p.x);
        const float z = __uint_as_float(p.z);
        total_z += z * __expf(v - best_v);
    }
    out_ids[i] = best_id;
    out_probs[i] = (total_z > 0.0f) ? (1.0f / total_z) : 1.0f;
}

}  // namespace

extern "C" __global__ void tp_bf16_add_inplace_kernel(__nv_bfloat16* __restrict__ dst,
                                                      const __nv_bfloat16* __restrict__ peer, int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    bf16_add_inplace_stage(idx, dst, peer, count);
}

extern "C" __global__ void tp_f32_add_inplace_kernel(float* __restrict__ dst,
                                                     const float* __restrict__ peer, int64_t count) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    f32_add_inplace_stage(idx, dst, peer, count);
}

extern "C" __global__ void tp_pack_argmax_u64_kernel(const float* __restrict__ vals, const int32_t* __restrict__ ids,
                                                     uint64_t* __restrict__ keys, int count) {
    pack_argmax_u64_stage(static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), vals, ids, keys, count);
}

extern "C" __global__ void tp_unpack_argmax_u64_kernel(const uint64_t* __restrict__ keys,
                                                       float* __restrict__ vals, int32_t* __restrict__ ids, int count) {
    unpack_argmax_u64_stage(static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x), keys, vals, ids, count);
}

extern "C" __global__ void tp_pack_softmax_part_kernel(const float* __restrict__ vals, const int32_t* __restrict__ ids,
                                                       const float* __restrict__ z_or_prob, int32_t vocab_offset,
                                                       int z_is_prob, uint4* __restrict__ out_part, int count) {
    pack_softmax_part_stage(static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x),
                            vals, ids, z_or_prob, vocab_offset, z_is_prob, out_part, count);
}

extern "C" __global__ void tp_combine_softmax_parts_kernel(const uint4* __restrict__ all_parts, int world_size,
                                                           int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                                           int count) {
    combine_softmax_parts_stage(static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x),
                                all_parts, world_size, out_ids, out_probs, count);
}

void launch_bf16_add_inplace(void* dst, const void* peer, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
    tp_bf16_add_inplace_kernel<<<blocks, kThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(dst), static_cast<const __nv_bfloat16*>(peer), static_cast<int64_t>(count));
}

void launch_f32_add_inplace(float* dst, const float* peer, size_t count, cudaStream_t stream) {
    if (count == 0) return;
    constexpr int kThreads = 256;
    const unsigned blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
    tp_f32_add_inplace_kernel<<<blocks, kThreads, 0, stream>>>(dst, peer, static_cast<int64_t>(count));
}

void launch_pack_argmax_u64(const float* vals, const int32_t* ids, uint64_t* keys, int count, cudaStream_t stream) {
    if (count <= 0) return;
    const int threads = (count < 256) ? count : 256;
    const int blocks = (count + threads - 1) / threads;
    tp_pack_argmax_u64_kernel<<<blocks, threads, 0, stream>>>(vals, ids, keys, count);
}

void launch_unpack_argmax_u64(const uint64_t* keys, float* vals, int32_t* ids, int count, cudaStream_t stream) {
    if (count <= 0) return;
    const int threads = (count < 256) ? count : 256;
    const int blocks = (count + threads - 1) / threads;
    tp_unpack_argmax_u64_kernel<<<blocks, threads, 0, stream>>>(keys, vals, ids, count);
}

void launch_pack_softmax_part(const float* vals, const int32_t* ids, const float* z_or_prob,
                              int32_t vocab_offset, bool z_is_prob, void* out_part_u4, int count, cudaStream_t stream) {
    if (count <= 0) return;
    const int threads = (count < 256) ? count : 256;
    const int blocks = (count + threads - 1) / threads;
    tp_pack_softmax_part_kernel<<<blocks, threads, 0, stream>>>(
        vals, ids, z_or_prob, vocab_offset, z_is_prob ? 1 : 0, static_cast<uint4*>(out_part_u4), count);
}

void launch_combine_softmax_parts(const void* all_parts_u4, int world_size,
                                  int32_t* out_ids, float* out_probs, int count, cudaStream_t stream) {
    if (count <= 0) return;
    const int threads = (count < 256) ? count : 256;
    const int blocks = (count + threads - 1) / threads;
    tp_combine_softmax_parts_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const uint4*>(all_parts_u4), world_size, out_ids, out_probs, count);
}

}  // namespace basalt::core::tp_detail
