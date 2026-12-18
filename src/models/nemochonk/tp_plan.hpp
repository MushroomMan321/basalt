// src/models/nemochonk/tp_plan.hpp - Pure geometry sharder for NemoChonk-Nano-95B Tensor Parallelism (TP=1 / TP=2).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::models::nemochonk {

enum class ShardKind {
    Replicated,  ///< Full tensor loaded identically on every rank
    RowSlice,    ///< 2D GGUF [K, N]: slice output rows N along shape[1] (contiguous in file!)
    ColSlice,    ///< 2D GGUF [K, N]: slice input cols K along shape[0] (strided per row)
    Vec1DSlice,  ///< 1D vector [L]: slice [offset, offset + count)
};

struct TensorShardSpec {
    ShardKind kind = ShardKind::Replicated;
    uint64_t offset = 0;  ///< element offset along the sliced dimension
    uint64_t count = 0;   ///< element count along the sliced dimension
};

struct ExpertShardSpec {
    int n_ff_local = 0;          ///< local expert hidden dim (4096 for TP=1, 2048 for TP=2)
    uint64_t w1_src_off = 0;     ///< byte offset inside full blob for local W1 rows
    uint64_t w1_bytes = 0;       ///< bytes of local W1 [n_ff_local, n_latent]
    uint64_t w2_src_base = 0;    ///< byte offset inside full blob where full W2 starts
    uint64_t w2_full_row = 0;    ///< full W2 row stride in bytes
    uint64_t w2_row_off = 0;     ///< byte offset inside each W2 row for this rank
    uint64_t w2_row_bytes = 0;   ///< bytes kept per W2 row for this rank
    uint64_t w2_bytes = 0;       ///< total bytes of local W2 [n_latent, n_ff_local]
    uint64_t blob_bytes = 0;     ///< total local blob bytes (w1_bytes + w2_bytes)
};

namespace detail {

inline bool ends_with(std::string_view s, std::string_view suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

}  // namespace detail

/// Classify a NemoChonk GGUF tensor name and shape (`shape[0]=K`, `shape[1]=N` for 2D; `shape[0]=L` for 1D)
/// for tensor-parallel rank `rank` of `world_size` (`1` or `2`).
inline TensorShardSpec plan_tensor_shard(std::string_view name, const std::vector<uint64_t>& shape,
                                         int rank, int world_size) {
    TensorShardSpec sp;
    if (world_size <= 1 || shape.empty()) return sp;

    const auto slice_dim = [&](uint64_t dim) -> std::pair<uint64_t, uint64_t> {
        const uint64_t per = dim / static_cast<uint64_t>(world_size);
        return {static_cast<uint64_t>(rank) * per, per};
    };

    // 1. Output-row split (column-parallel in PyTorch [N, K], contiguous row slice in GGUF [K, N]):
    //    - GDP inputs & conv1d weights (24 -> 12 heads/rank)
    //    - DSA Q projection (16 -> 8 Q heads/rank, trunk + MTP)
    //    - Dense FFN W1 (12288 -> 6144/rank)
    //    - Shared Expert W1 (4096 -> 2048/rank, trunk + MTP)
    //    - LM Head output.weight (262144 -> 131072/rank)
    if (shape.size() >= 2 &&
        (detail::ends_with(name, ".gdp_q.weight") ||
         detail::ends_with(name, ".gdp_k.weight") ||
         detail::ends_with(name, ".gdp_v.weight") ||
         detail::ends_with(name, ".gdp_gate.weight") ||
         detail::ends_with(name, ".gdp_decay.weight") ||
         detail::ends_with(name, ".gdp_beta.weight") ||
         detail::ends_with(name, ".gdp_q_conv1d.weight") ||
         detail::ends_with(name, ".gdp_k_conv1d.weight") ||
         detail::ends_with(name, ".gdp_v_conv1d.weight") ||
         detail::ends_with(name, ".attn_q.weight") ||
         detail::ends_with(name, ".ffn_w1.weight") ||
         detail::ends_with(name, ".ffn_w1_shexp.weight") ||
         name == "output.weight")) {
        const auto [off, cnt] = slice_dim(shape[1]);
        sp.kind = ShardKind::RowSlice;
        sp.offset = off;
        sp.count = cnt;
        return sp;
    }

    // 2. 1D per-head GDP parameters (`gdp_a_log [24]`, `gdp_dt_bias [24]`, `gdp_o_norm.weight [1536]`):
    if (shape.size() == 1 &&
        (detail::ends_with(name, ".gdp_a_log") ||
         detail::ends_with(name, ".gdp_dt_bias") ||
         detail::ends_with(name, ".gdp_o_norm.weight"))) {
        const auto [off, cnt] = slice_dim(shape[0]);
        sp.kind = ShardKind::Vec1DSlice;
        sp.offset = off;
        sp.count = cnt;
        return sp;
    }

    // 3. Input-col split (row-parallel in PyTorch [N, K], strided K slice in GGUF [K, N]):
    //    - GDP output projection (K=1536 -> 768/rank) -> AllReduce(u_mixer)
    //    - DSA output projection (K=4096 -> 2048/rank, trunk + MTP) -> AllReduce(u_mixer)
    //    - Dense FFN W2 (K=12288 -> 6144/rank) -> AllReduce(u_routed)
    //    - Shared Expert W2 (K=4096 -> 2048/rank, trunk + MTP) -> AllReduce(u_shared)
    if (shape.size() >= 2 &&
        (detail::ends_with(name, ".gdp_o.weight") ||
         detail::ends_with(name, ".attn_output.weight") ||
         detail::ends_with(name, ".ffn_w2.weight") ||
         detail::ends_with(name, ".ffn_w2_shexp.weight"))) {
        const auto [off, cnt] = slice_dim(shape[0]);
        sp.kind = ShardKind::ColSlice;
        sp.offset = off;
        sp.count = cnt;
        return sp;
    }

    // 4. Everything else is replicated (`token_embd`, `wr_*`, `*_norm`, `attn_k/v`, `idx_*`,
    //    `ffn_gate_inp`, `exp_probs_b`, `ffn_routed_down`, `ffn_routed_up`, `ffn_latent_norm`, `mtp.linear`).
    return sp;
}

/// Compute exact intra-expert MXFP4 (17 B / 32 elems) non-gated `[W1 | W2]` blob shard geometry.
inline ExpertShardSpec plan_expert_shard(int n_latent, int n_ff_exp, int rank, int world_size) {
    ExpertShardSpec e;
    const int ws = (world_size > 1) ? world_size : 1;
    const int r = (ws > 1) ? rank : 0;
    e.n_ff_local = n_ff_exp / ws;

    const uint64_t w1_row_bytes = static_cast<uint64_t>(n_latent / 32) * 17ull;
    const uint64_t w1_full_bytes = static_cast<uint64_t>(n_ff_exp) * w1_row_bytes;
    e.w1_src_off = static_cast<uint64_t>(r) * static_cast<uint64_t>(e.n_ff_local) * w1_row_bytes;
    e.w1_bytes = static_cast<uint64_t>(e.n_ff_local) * w1_row_bytes;

    e.w2_src_base = w1_full_bytes;
    e.w2_full_row = static_cast<uint64_t>(n_ff_exp / 32) * 17ull;
    e.w2_row_bytes = static_cast<uint64_t>(e.n_ff_local / 32) * 17ull;
    e.w2_row_off = static_cast<uint64_t>(r) * e.w2_row_bytes;
    e.w2_bytes = static_cast<uint64_t>(n_latent) * e.w2_row_bytes;
    e.blob_bytes = e.w1_bytes + e.w2_bytes;
    return e;
}

/// Element / block byte helper for GGUF dtypes used in NemoChonk non-routed tensors.
inline bool tensor_row_layout(int ggml_type, uint64_t k_elems, uint64_t& row_bytes_out,
                              uint64_t& block_elems_out, uint64_t& block_bytes_out) {
    switch (ggml_type) {
        case 0:   // F32
            block_elems_out = 1; block_bytes_out = 4; break;
        case 1:   // F16
        case 30:  // BF16
            block_elems_out = 1; block_bytes_out = 2; break;
        case 46:  // block_mxfp8 (128 elems -> 132 B)
            block_elems_out = 128; block_bytes_out = 132; break;
        case 47:  // block_mxfp4 (32 elems -> 17 B)
            block_elems_out = 32; block_bytes_out = 17; break;
        default:
            return false;
    }
    if ((k_elems % block_elems_out) != 0) return false;
    row_bytes_out = (k_elems / block_elems_out) * block_bytes_out;
    return true;
}

}  // namespace basalt::models::nemochonk
