// src/models/nemochonk/kernels/exl3_lmhead_screen.hpp - Lossless 2-stage 1-bit coarse -> exact EXL3 block-refine
// target LM head screening for 262,144-row EXL3 output.weight (sm_120a / sm_121a).
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::nemochonk {

/// Default number of 128-row EXL3 output blocks refined per token (48 blocks = 6,144 exact vocab rows/token).
inline constexpr int kExl3LmHeadScreenTopBlocks = 48;

/// Maximum tokens per 2-stage LM-head call (bounded by the 64-bit active-token bitmask per 128-row block).
inline constexpr int kExl3LmHeadScreenMaxTokens = 64;

/// Device buffer size for the 1-bit coarse shadow projection (1-bit weights + per-128-group FP16 scales).
/// For N=262144, K=3072: 108.0 MiB (96.0 MiB sign bits + 12.0 MiB FP16 scales).
size_t exl3_lmhead_screen_bytes(int N, int K) noexcept;

/// Workspace bytes required by launch_exl3_lmhead_screen_argmax for up to max_tokens, N rows, K cols.
size_t exl3_lmhead_screen_scratch_bytes(int max_tokens, int N, int K) noexcept;

/// One-shot load-time packer: builds the 1-bit coarse shadow from an EXL3 weight buffer (K2=8 repacked or K2=12)
/// using a small streaming dequantization chunk (<= 48 MiB temp buffer) inside `tmp_bf16` (must hold chunk_rows * K BF16).
void launch_exl3_lmhead_screen_pack_chunk(
    const __nv_bfloat16* w_bf16_chunk,
    void* screen_dev,
    int ob_offset,
    int n_ob_chunk,
    int N,
    int K,
    cudaStream_t stream);

/// Stage 1 only (for diagnostics/recall verification): compute coarse per-128-row-block max scores [T, N/128] FP32.
void launch_exl3_lmhead_coarse_block_max(
    const __nv_bfloat16* x_bf16,
    const void* screen_dev,
    float* blk_max_out,
    int T,
    int N,
    int K,
    void* screen_scratch,
    cudaStream_t stream);

/// Full 2-stage greedy target LM head:
/// 1) 1-bit coarse screen -> per-128-row-block max [T, N/128]
/// 2) Exact deterministic top-`top_blocks` selection per token + deduplicated active-block union
/// 3) Exact bit-identical EXL3 block refinement on active blocks + exact tie-broken argmax -> `out_picks[0..T-1]`.
/// CUDA-Graph safe, zero host syncs, strictly batch-width invariant.
void launch_exl3_lmhead_screen_argmax(
    const __nv_bfloat16* x_bf16,
    const void* w_exl3_dev,
    const void* screen_dev,
    int32_t* out_picks,
    int k2,
    int T,
    int N,
    int K,
    int top_blocks,
    void* exl3_act_scratch,
    void* screen_scratch,
    cudaStream_t stream);

}  // namespace basalt::models::nemochonk
