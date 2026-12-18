// include/basalt/models/qwen4exp/kernels/dfly2_qsa.hpp - CUDA kernels for Qwen4 DFly2-QSA drafting.
//
// Reads the target's resident QSA K/V pools (FP16 or INT8, paged via page_table) directly at the
// committed top-2048 cell indices with zero persistent drafter KV cache.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Repack plain Q8_0 blocks into a separate draft-only Q4_0 buffer.
void dfly2_qsa_pack_q4(const void* src, void* dst, int blocks, void* stream);

/// Direct read-only view of one target QSA layer's resident K/V cache (FP16 or INT8).
struct DflyQsaKvView {
    bool kv_int8 = false;
    const uint16_t* k_pool = nullptr;    ///< [page][kv_head][page_size][head_dim] fp16
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;         ///< [page][kv_head][page_size][head_dim] int8
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;   ///< [page][kv_head][page_size][head_dim / 64] fp16
    const uint16_t* v_scale = nullptr;
    const int32_t* page_table = nullptr; ///< logical page -> physical page
    int page_size = 4;
};

/// Slot-0 Anchor Fusion gated residual: out[i] = base[i] + valid_scale * gate[i] * fused[i].
void dfly2_qsa_gate_add(const float* base, const float* fused, const float* gate,
                        int cols, float valid_scale, float* out, void* stream);

/// Extracts query halves [rows, heads, hd] from interleaved [rows, heads, 2, hd] q_raw.
void dfly2_qsa_split_q(const float* q_raw, float* q_out, int rows, int heads, int hd, void* stream);

/// Three-way residual add: out[i] = a[i] + b[i] + c[i].
void dfly2_qsa_add3(const float* a, const float* b, const float* c, float* out, int n, void* stream);

/// Sparse GQA attention directly over target QSA KV (`kv` at `sel_ids[0..n_ctx-1]`) plus local
/// intra-block FP32 `k_loc/v_loc` (`0..s_loc-1`).
///   q       : [n_q, heads, hd] FP32
///   k_loc   : [s_loc_stride, kv_heads, hd] FP32 (only first `s_loc_active` rows attended)
///   v_loc   : [s_loc_stride, kv_heads, hd] FP32
///   out     : [n_q, heads, hd] FP32
///   scratch : split-K workspace when `n_q == 1` (`dfly2_qsa_attn_scratch_floats(heads, hd)` floats)
/// Supports both bidirectional trunk (`n_q == 8, s_loc_active == 8`) and causal attentive correction
/// (`n_q == 1, s_loc_active == j + 1`). Exact FP32 online softmax.
void dfly2_qsa_gqa_attn(const float* q, const DflyQsaKvView& kv, const int32_t* sel_ids, int n_ctx,
                        const float* k_loc, const float* v_loc, int s_loc_active,
                        int n_q, int heads, int kv_heads, int hd, float scale,
                        float* scratch, float* out, void* stream);

/// Floats required in `scratch` for split-K single-query attention (HC steps).
inline int64_t dfly2_qsa_attn_scratch_floats(int heads, int hd) {
    constexpr int kSplits = 8;
    return (int64_t) kSplits * heads * (hd + 2);
}

/// Split count, 16-byte-aligned per-split stride, and scratch floats for opt-in split-K KV-grouped
/// bidirectional trunk sparse attention.
/// Each split stores 256 acc floats + m + l + 2 pad floats = 260 floats (1,040 B = 65 * 16 B) so
/// every split slot stays 16-byte aligned for float4 stores.
/// At n_q=8, heads=16, hd=256: 7 * 8 * 16 * 260 = 232,960 floats (fits inside unused head_logits_[248320]).
inline constexpr int kDflyQsaTrunkOptSplits = 7;
// A single query has no query-row parallelism. Split the target over more CTAs,
// retaining a single ordered local prefix on the final split.
inline constexpr int kDflyQsaHeadOptSplits = 48;
inline constexpr int kDflyQsaTrunkOptHeadsPerCta = 4;
inline constexpr int kDflyQsaTrunkOptScratchAlignBytes = 16;
inline constexpr int kDflyQsaTrunkOptScratchStride = 260;
static_assert((kDflyQsaTrunkOptScratchStride * static_cast<int>(sizeof(float))) % kDflyQsaTrunkOptScratchAlignBytes == 0,
              "kDflyQsaTrunkOptScratchStride must be 16-byte aligned for float4 stores");

inline constexpr int dfly2_qsa_trunk_opt_scratch_stride(int hd) {
    return ((hd + 2) + 3) & ~3;
}
static_assert(dfly2_qsa_trunk_opt_scratch_stride(256) == kDflyQsaTrunkOptScratchStride,
              "hd=256 trunk opt scratch stride must be 260 floats (1,040 B)");

inline int64_t dfly2_qsa_trunk_opt_scratch_floats(int n_q, int heads, int hd, bool causal_head = false) {
    return (int64_t) (causal_head ? kDflyQsaHeadOptSplits : kDflyQsaTrunkOptSplits) * (int64_t) n_q * (int64_t) heads *
           (int64_t) dfly2_qsa_trunk_opt_scratch_stride(hd);
}

inline bool dfly2_qsa_ptr_aligned(const void* ptr, uintptr_t align_bytes) {
    return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) & (align_bytes - 1u)) == 0u;
}

/// Checks vector alignment of every pointer consumed by `gqa_trunk_opt_splitk_kernel` (16B for float4/uint4,
/// 8B for INT8 uint2 scales). Active KV pool/scale pointers are checked according to `kv.kv_int8`.
inline bool dfly2_qsa_trunk_opt_inputs_aligned(const float* q, const DflyQsaKvView& kv,
                                               const float* k_loc, const float* v_loc,
                                               const float* scratch) {
    if (!dfly2_qsa_ptr_aligned(q, 16u) || !dfly2_qsa_ptr_aligned(k_loc, 16u) ||
        !dfly2_qsa_ptr_aligned(v_loc, 16u) ||
        !dfly2_qsa_ptr_aligned(scratch, static_cast<uintptr_t>(kDflyQsaTrunkOptScratchAlignBytes))) {
        return false;
    }
    if (kv.kv_int8) {
        return dfly2_qsa_ptr_aligned(kv.k_q, 16u) && dfly2_qsa_ptr_aligned(kv.v_q, 16u) &&
               dfly2_qsa_ptr_aligned(kv.k_scale, 8u) && dfly2_qsa_ptr_aligned(kv.v_scale, 8u);
    }
    return dfly2_qsa_ptr_aligned(kv.k_pool, 16u) && dfly2_qsa_ptr_aligned(kv.v_pool, 16u);
}

/// Lightweight host-side dispatch outcome returned by DFly2-QSA trunk sparse attention (zero GPU overhead).
enum class DflyQsaTrunkDispatch : uint8_t {
    ControlBlock = 0,             ///< Default gqa_block_kernel control path requested and launched
    OptSplitK = 1,                ///< Opt-in gqa_trunk_opt_splitk_kernel + gqa_trunk_opt_merge_kernel launched
    FallbackNullScratch = 2,      ///< Opt requested, fell back to gqa_block_kernel: scratch == nullptr
    FallbackShortScratch = 3,     ///< Opt requested, fell back to gqa_block_kernel: scratch_floats < needed
    FallbackSmallNq = 4,          ///< Opt requested, fell back to gqa_block_kernel: n_q <= 1
    FallbackEmptyCtx = 5,         ///< Opt requested, fell back to gqa_block_kernel: n_ctx <= 0
    FallbackHeadGroup = 6,        ///< Opt requested, fell back to gqa_block_kernel: (heads / kv_heads) % 4 != 0
    FallbackUnalignedScratch = 7  ///< Opt requested, fell back to gqa_block_kernel: input/scratch vector misaligned
};

/// Pure host branch classifier used directly by `dfly2_qsa_gqa_attn_trunk_opt` (host-testable without GPU).
inline DflyQsaTrunkDispatch dfly2_qsa_classify_trunk_dispatch(
    bool opt_requested, int n_q, int n_ctx, int heads, int kv_heads, int hd,
    const void* scratch, int64_t scratch_floats, bool causal_head = false) {
    if (!opt_requested) return DflyQsaTrunkDispatch::ControlBlock;
    if (causal_head ? n_q != 1 : n_q <= 1) return DflyQsaTrunkDispatch::FallbackSmallNq;
    if (n_ctx <= 0) return DflyQsaTrunkDispatch::FallbackEmptyCtx;
    const int g = kv_heads > 0 ? (heads / kv_heads) : 0;
    if (kv_heads <= 0 || heads % kv_heads != 0 || g <= 0 || (g % kDflyQsaTrunkOptHeadsPerCta) != 0) return DflyQsaTrunkDispatch::FallbackHeadGroup;
    if (scratch == nullptr) return DflyQsaTrunkDispatch::FallbackNullScratch;
    if (!dfly2_qsa_ptr_aligned(scratch, static_cast<uintptr_t>(kDflyQsaTrunkOptScratchAlignBytes))) {
        return DflyQsaTrunkDispatch::FallbackUnalignedScratch;
    }
    if (scratch_floats < dfly2_qsa_trunk_opt_scratch_floats(n_q, heads, hd, causal_head))
        return DflyQsaTrunkDispatch::FallbackShortScratch;
    return DflyQsaTrunkDispatch::OptSplitK;
}

/// Opt-in split-K KV-grouped bidirectional trunk sparse GQA attention (`--exp dfly2_trunk_attn_opt=1`).
/// Preserves exact FP32 online-softmax semantics, FP16/INT8 scales, negative-cell/unmapped-page masking,
/// selection order [target 0..n_ctx-1, local 0..s_loc_active-1], CUDA graph safety, and zero persistent KV.
/// Returns the exact host-side launch outcome (`OptSplitK` or explicit `Fallback*` when falling back to
/// `gqa_block_kernel`) with zero extra GPU operations and zero hot-path logging.
DflyQsaTrunkDispatch dfly2_qsa_gqa_attn_trunk_opt(const float* q, const DflyQsaKvView& kv, const int32_t* sel_ids, int n_ctx,
                                                  const float* k_loc, const float* v_loc, int s_loc_active,
                                                  int n_q, int heads, int kv_heads, int hd, float scale,
                                                  float* scratch, int64_t scratch_floats, float* out, void* stream,
                                                  bool causal_head = false);

/// Confidence head: *out_prob = sigmoid(dot(x, w) + *b).
void dfly2_qsa_conf_sigmoid(const float* x, const float* w, const float* b, int cols, float* out_prob, void* stream);

/// Graph-capture-safe device-side prep: writes per-head Q positions [S, NH], per-head K positions [S, NKV]
/// from *base_pos_dev, and broadcasts mask_emb [E] into X[1..S-1, E].
void dfly2_qsa_prep_pos_mask(const int32_t* base_pos_dev, const float* mask_emb,
                             int32_t* pos_q_out, int32_t* pos_k_out, float* x_out,
                             int S, int NH, int NKV, int E, void* stream);

/// Fused RMSNorm(pe, embed_norm_w) + concat [h_norm_row, e_norm] -> cat [2*E].
void dfly2_qsa_hc_norm_concat(const float* h_norm_row, const float* pe, const float* embed_norm_w,
                              float* cat_out, int E, float eps, void* stream);

/// Fused RMSNorm(pe, embed_norm_w) + concat [h_norm_row, e_norm] -> BF16 act_out [2*E] directly (skips cat_ + wg::pack).
void dfly2_qsa_hc_norm_concat_pack(const float* h_norm_row, const float* pe, const float* embed_norm_w,
                                   void* act_bf16_out, int E, float eps, void* stream);

/// Calibrated correlated prefix survival lift for high-survival deep tail slots (step >= 3, S_{j-1} >= 0.55):
/// P(s_j | s_{j-1}) = p_j + alpha * (1 - p_j) * S_{j-1}, while keeping slots 0..2 and low-survival prefixes
/// exact so low-p_0 prose/conv/structured tails remain sharply pruned with zero wasted proposals.
inline constexpr float kDflyQsaCorrSurvAlpha = 0.45f;
inline constexpr float kDflyQsaCorrSurvGate = 0.55f;

#ifdef __CUDACC__
__host__ __device__
#endif
inline float dfly2_qsa_corr_surv_step(float prev_surv, float p_cur, int step_idx) {
    if (step_idx <= 0) return p_cur;
    if (step_idx < 3 || prev_surv < kDflyQsaCorrSurvGate) return prev_surv * p_cur;
    const float p_cond = p_cur + kDflyQsaCorrSurvAlpha * (1.0f - p_cur) * prev_surv;
    return prev_surv * p_cond;
}

/// Confidence head + CUDA Graph conditional update: writes prob to *out_prob, updates *made_dev,
/// and invokes cudaGraphSetConditional on lm_handle (and optionally next_step_handle when step_idx + 1 < *want_dev).
void dfly2_qsa_conf_cond(const float* x, const float* w, const float* b, int cols,
                         float* out_prob, int32_t* made_dev, float conf_clip, int step_idx,
                         const int32_t* want_dev, uint64_t lm_handle, uint64_t next_step_handle,
                         bool has_next, void* stream, float cum_clip = 0.0f);

/// Fused add3 (z + down + o -> h, optional BF16 pack -> act_bf16_out, optional Q8_1 quantize -> xq_q81_out) + confidence head + CUDA Graph conditional update.
void dfly2_qsa_add3_conf_cond_pack(const float* z_row, const float* hc_down, const float* hc_o,
                                   float* hc_h_out, void* act_bf16_out,
                                   const float* w, const float* b, int cols,
                                   float* out_prob, int32_t* made_dev, float conf_clip, int step_idx,
                                   const int32_t* want_dev, uint64_t lm_handle, uint64_t next_step_handle,
                                   bool has_next, void* stream, float cum_clip = 0.0f,
                                   const float* cum_clip_dev = nullptr, void* xq_q81_out = nullptr);

/// Single-launch capture of one committed verify row's hidden state [E] + 5 QSA selection rows [width].
void dfly2_qsa_capture_row(const float* src_hidden, float* dst_hidden, int E,
                           const int32_t* sel0, const int32_t* sel1, const int32_t* sel2,
                           const int32_t* sel3, const int32_t* sel4,
                           int32_t* dst_sel, int cap, int width, void* stream);

/// Parameters for single-launch batched capture of up to 32 committed verify rows.
struct DflyQsaCaptureBatchArgs {
    static constexpr int kMaxItems = 32;
    const float* src_hidden_base = nullptr;
    const int32_t* sel_base[5] = {};
    float* dst_hidden[kMaxItems] = {};
    int32_t* dst_sel[kMaxItems] = {};
    int32_t ver_row[kMaxItems] = {};
    int32_t width[kMaxItems] = {};
    int count = 0;
    int E = 0;
    int cap = 0;
};

/// Single-launch batched capture of `args.count` committed verify rows (hidden [E] + 5 QSA selection rows).
void dfly2_qsa_capture_rows_batch(const DflyQsaCaptureBatchArgs& args, void* stream);

/// Fused trunk Q split + Q RMSNorm + Q RoPE AND K RMSNorm + K RoPE in one launch (5 launches -> 1).
void dfly2_qsa_qk_norm_rope(const float* q_raw, float* q_out, const float* q_norm,
                            float* k_io, const float* k_norm,
                            int rows, int heads, int kv_heads, int hd, int n_rot,
                            float eps, const int32_t* pos_q, const int32_t* pos_k, void* stream);

/// Fused in-place RMSNorm + RoPE for Q or K rows (2 launches -> 1).
/// When `pos_div > 0`, row `r` reads `pos[r / pos_div] + pos_add`; otherwise reads `pos[r]`.
void dfly2_qsa_norm_rope_inplace(float* x_io, const float* norm_w, int rows, int hd, int n_rot,
                                 float eps, const int32_t* pos, void* stream,
                                 int pos_div = 0, int pos_add = 0);

/// Batched multi-stream prep: writes pos_q [B*S, NH], pos_k [B*S, NKV] from base_pos_dev[B] and
/// broadcasts mask_emb [E] into X[b*S + 1..S-1, E] for all B streams in one launch.
void dfly2_qsa_prep_pos_mask_batch(const int32_t* base_pos_dev, const float* mask_emb,
                                   int32_t* pos_q_out, int32_t* pos_k_out, float* x_out,
                                   int B, int S, int NH, int NKV, int E, void* stream);

/// Batched slot-0 anchor fusion: X[b*S, E] = emb0[b] + gate * fused[b] for b in [0..B-1].
void dfly2_qsa_gate_add_batch(const float* emb0, const float* fused, const float* gate,
                              int B, int S, int E, float* x_out, void* stream);

/// Batched slot-0 hidden gather: dst[b, E] = hidden_ptrs[b][0..E-1] for b in [0..B-1].
void dfly2_qsa_gather_ptrs_f32(const float* const* src_ptrs, float* dst, int B, int E, void* stream);

/// Batched multi-stream split-K KV-grouped sparse GQA across B streams in one launch (trunk or causal head).
void dfly2_qsa_gqa_attn_batch_dev(const float* q, const DflyQsaKvView* kv_views_dev,
                                  const int32_t* const* sel_ptrs_dev, const int32_t* n_ctx_dev,
                                  const float* k_loc, const float* v_loc, int loc_stride,
                                  int s_loc_active, int B, int n_q, int heads, int kv_heads, int hd,
                                  float scale, int n_splits, float* scratch, float* out, void* stream);

/// Batched HC norm+concat: cat[b] = [h_norm[b*S + slot_r], rms_norm(pe[b], embed_norm_w)] for b in [0..B-1].
void dfly2_qsa_hc_norm_concat_batch(const float* h_norm, const float* pe, const float* embed_norm_w,
                                    float* cat_out, int B, int S, int slot_r, int E, float eps, void* stream);

/// Batched HC norm+concat+BF16 pack directly into act_bf16_out [B, 2*E] (eliminates cat_out roundtrip + wg::pack launch).
void dfly2_qsa_hc_norm_concat_pack_batch(const float* h_norm, const float* pe, const float* embed_norm_w,
                                         void* act_bf16_out, int B, int S, int slot_r, int E, float eps, void* stream);

/// Batched HC 3-way residual add: out[b] = z[b*S + slot_r] + hc_down[b] + hc_o[b] for b in [0..B-1].
void dfly2_qsa_add3_batch(const float* z, const float* hc_down, const float* hc_o, float* out,
                          int B, int S, int slot_r, int E, void* stream);

/// Batched fused add3 + confidence sigmoid + optional Q8_1 quantization (3 launches -> 1).
void dfly2_qsa_add3_conf_q81_batch(const float* z, const float* hc_down, const float* hc_o, float* hc_h_out,
                                   void* xq_q81_out, const float* w, const float* b_bias,
                                   int B, int S, int slot_r, int E, float* out_prob, void* stream);

/// Batched confidence sigmoid: out_prob[b] = sigmoid(dot(x[b], w) + *b) for b in [0..B-1].
void dfly2_qsa_conf_batch(const float* x, const float* w, const float* b, int B, int E,
                          float* out_prob, void* stream);

/// Batched deterministic argmax over [B, n_vocab] FP32 logits -> out_ids[B].
void dfly2_qsa_argmax_f32_batch(const float* logits, int B, int n_vocab, int32_t* out_ids, void* stream);

/// Device-n_ctx split-K KV-grouped sparse GQA (reads *n_ctx_dev on device for position-invariant CUDA graphs).
inline constexpr int kDflyQsaTrunkFastSplits = 48;
void dfly2_qsa_gqa_attn_opt_dev(const float* q, const DflyQsaKvView& kv, const int32_t* sel_ids,
                                const int32_t* n_ctx_dev, const float* k_loc, const float* v_loc,
                                int s_loc_active, int n_q, int heads, int kv_heads, int hd, float scale,
                                int n_splits, float* scratch, float* out, void* stream);

/// Deterministic exact argmax over FP32 logits (lowest id wins ties).
void dfly2_qsa_argmax_f32(const float* logits, int n_vocab, int32_t* out_id, void* stream);

/// SM-aware split-K wave sizing for DFly2-QSA trunk and causal HC head sparse GQA, plus cached device SM count.
int dfly2_qsa_opt_trunk_splits(int batch_size, int max_splits);
int dfly2_qsa_opt_head_splits(int batch_size, int max_splits);
int dfly2_qsa_device_sm_count();

}  // namespace basalt::kernels
