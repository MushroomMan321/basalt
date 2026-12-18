// src/models/nemochonk/pack.hpp - NemoChonk `.basalt` pack geometry, tensor table, v8 non-gated expert layout, vision index.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/nemochonk/meta.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

struct Geometry {
    int n_blocks = kDefaultBlocks;
    int n_embd = kDefaultEmbd;
    int n_vocab = kDefaultVocab;
    int64_t context_length = 1048576;
    int n_ff_dense = 12288;
    int n_heads = 16;
    int n_kv_heads = 1;
    int head_dim = 256;
    float norm_eps = 1e-5f;
    int wide_streams = kDefaultStreams;
    float max_forget = 0.1f;

    // GDP
    int gdp_heads = 24;
    int gdp_k_dim = 128;
    int gdp_v_dim = 64;
    int gdp_conv_k = 4;
    int gdp_householder = 3;

    // DSA
    int dsa_topk = 2048;
    int dsa_heads = 4;
    int dsa_dim = 128;
    float dsa_norm_eps = 1e-6f;
    bool dsa_fp8_indexer = true;
    bool dsa_fp8_kv_cache = true;

    // Latent Shortcut MoE
    int n_expert = kDefaultExperts;
    int n_expert_used = kDefaultExpertsUsed;
    int n_ff_exp = kDefaultExpertFF;
    int n_latent = kDefaultExpertLatent;
    int n_shared = 1;
    float routed_scale = kDefaultRoutedScale;
    float clamped_relu2_limit = kDefaultClampedRelu2;
    bool non_gated = true;
    bool shortcut_moe_pos1 = true;

    // MTP
    int mtp_depth = kDefaultMtpDepth;
    bool has_mtp = false;
    bool has_vision = false;

    std::string hybrid_pattern;
    std::vector<BlockSpec> blocks;
};

struct ExpertLayerInfo {
    int gu_type = 0;
    int d_type = 0;
    uint64_t offset = 0;
    uint64_t blob_bytes = 0;
    bool non_gated = true;
};

struct VisionTensorRef {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;  ///< absolute file offset
    uint64_t bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;  ///< all non-routed trunk + MTP tensors from `gguf`
    std::vector<ExpertLayerInfo> experts;      ///< indexed by logical block [0..n_blocks-1]
    core::FileRange experts_range;
    ExpertLayerInfo mtp_experts;
    core::FileRange mtp_experts_range;
    core::FileRange vision_range;
    std::vector<VisionTensorRef> vision_tensors;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int block, const char* suffix) const {
        return find("blk." + std::to_string(block) + "." + suffix);
    }
    bool has_experts(int block) const {
        return block >= 0 && block < static_cast<int>(experts.size()) && experts[static_cast<size_t>(block)].blob_bytes > 0;
    }
};

/// Open a NemoChonk `.basalt` pack file and parse its geometry, expert layout, and optional vision index.
bool open_pack(const std::string& path, Pack& p, std::string& err);

/// Parse a v8 non-gated `experts.layout` text into per-block ExpertLayerInfo entries.
bool parse_expert_layout_text(const std::string& text, int n_blocks, std::vector<ExpertLayerInfo>& out, std::string& err);

}  // namespace basalt::models::nemochonk
