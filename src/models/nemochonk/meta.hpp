// src/models/nemochonk/meta.hpp - NemoChonk-Nano-95B metadata, 72-slot -> 40-block parser, and GGUF validation.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>
#include <vector>

namespace basalt::models::nemochonk {

inline constexpr const char* kArch = "nemochonk";
inline constexpr int kDefaultBlocks = 40;
inline constexpr int kDefaultEmbd = 3072;
inline constexpr int kDefaultVocab = 262144;
inline constexpr int kDefaultStreams = 3;
inline constexpr int kDefaultExperts = 512;
inline constexpr int kDefaultExpertsUsed = 10;
inline constexpr int kDefaultExpertLatent = 768;
inline constexpr int kDefaultExpertFF = 4096;
inline constexpr float kDefaultClampedRelu2 = 16.0f;
inline constexpr float kDefaultRoutedScale = 3.16f;
inline constexpr int kDefaultMtpDepth = 3;

enum class MixerKind { Gdp, Dsa };
enum class FfnKind { None, Dense, Moe };

struct BlockSpec {
    int block_idx = 0;
    MixerKind mixer = MixerKind::Gdp;
    FfnKind ffn = FfnKind::None;
    int mixer_slot = 0;
    int dense_ffn_slot = -1;
};

/// Parse Mistral hybrid_layer_pattern (length 72 -> 40 logical blocks, 44 safetensors slot IDs).
inline bool parse_hybrid_pattern(const std::string& pattern, std::vector<BlockSpec>& out, std::string& err) {
    out.clear();
    if (pattern.empty()) {
        err = "hybrid_layer_pattern is empty";
        return false;
    }
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char ch = pattern[i];
        if (ch == 'M' || ch == '*') {
            BlockSpec b;
            b.block_idx = static_cast<int>(out.size());
            b.mixer = (ch == 'M') ? MixerKind::Gdp : MixerKind::Dsa;
            b.ffn = FfnKind::None;
            b.mixer_slot = static_cast<int>(i);
            out.push_back(b);
        } else if (ch == '-' || ch == 'E') {
            if (out.empty() || out.back().ffn != FfnKind::None) {
                err = "unexpected FFN symbol '" + std::string(1, ch) + "' at pattern index " + std::to_string(i);
                return false;
            }
            out.back().ffn = (ch == '-') ? FfnKind::Dense : FfnKind::Moe;
            if (ch == '-') out.back().dense_ffn_slot = static_cast<int>(i);
        } else {
            err = "unknown hybrid_layer_pattern symbol '" + std::string(1, ch) + "' at index " + std::to_string(i);
            return false;
        }
    }
    return true;
}

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string key_s(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kArch) + "." + suffix);
    return v ? v->s : std::string();
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', expected '" + std::string(kArch) + "'";
    for (const char* k : {"block_count", "embedding_length", "vocab_size", "expert_count", "expert_used_count",
                          "expert_feed_forward_length", "expert_latent_length"}) {
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kArch + "." + k;
    }
    const std::string pat = key_s(g, "hybrid_layer_pattern");
    std::vector<BlockSpec> blocks;
    std::string perr;
    if (!parse_hybrid_pattern(pat, blocks, perr)) return perr;
    if (blocks.size() != key_u(g, "block_count")) {
        return "hybrid_layer_pattern yields " + std::to_string(blocks.size()) + " blocks, block_count is " +
               std::to_string(key_u(g, "block_count"));
    }
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = static_cast<int64_t>(key_u(g, "block_count"));
    d.n_embd = static_cast<int64_t>(key_u(g, "embedding_length"));
    d.n_vocab = static_cast<int64_t>(key_u(g, "vocab_size"));
    d.n_expert = static_cast<int64_t>(key_u(g, "expert_count"));
    d.n_expert_used = static_cast<int64_t>(key_u(g, "expert_used_count"));
    d.n_ff_exp = static_cast<int64_t>(key_u(g, "expert_feed_forward_length"));
    d.n_expert_shared = static_cast<int64_t>(key_u(g, "expert_shared_count"));
    d.context_length = static_cast<int64_t>(key_u(g, "context_length"));
    return d;
}

/// Adaptive offloaded MTP depth gate: ensures speculative decoding is NEVER slower than plain decode
/// when VRAM expert cache hit rate is low on 16-32 GB cards.
inline int adaptive_mtp_depth(int requested_depth, double vram_hit_rate, bool adaptive_enabled) {
    if (requested_depth <= 0) return 0;
    if (!adaptive_enabled) return requested_depth;
    if (vram_hit_rate >= 0.85) return requested_depth;
    if (vram_hit_rate >= 0.62) return requested_depth < 3 ? requested_depth : 3;
    if (vram_hit_rate >= 0.48) return requested_depth < 2 ? requested_depth : 2;
    if (vram_hit_rate >= 0.38) return 1;
    return 0;  // Below break-even hit rate: disable speculative width so decode never slows down
}

}  // namespace basalt::models::nemochonk
