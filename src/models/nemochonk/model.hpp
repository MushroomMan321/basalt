// src/models/nemochonk/model.hpp - Loaded NemoChonk model: GPU weights, 4-tier ExpertTier (trunk + MTP),
// draft-only Q8_0 screen lm_head, and separable Pixtral vision placement.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/nemochonk/options.hpp"
#include "models/nemochonk/pack.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
struct ExpertTierSpec;
}  // namespace basalt::core

namespace basalt::models::nemochonk {

inline constexpr int kMaxWindowTokens = 16;

struct DevTensor {
    std::string name;
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

class NemoChonkModel final : public model::LoadedModel {
public:
    explicit NemoChonkModel(NemoChonkOptions cfg = {});
    ~NemoChonkModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return max_context_; }
    model::PeerHooks* peer() const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const NemoChonkOptions& config() const { return cfg_; }
    int device() const { return device_; }

    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int block, const char* suffix) const {
        return tensor("blk." + std::to_string(block) + "." + suffix);
    }

    core::ExpertTier* tier() const { return tier_.get(); }
    core::ExpertTier* draft_tier() const { return draft_tier_.get(); }
    int moe_tier_index(int block) const;

    float* host_rows() const { return h_rows_; }
    float* host_rows_dev() const { return h_rows_dev_; }
    float* host_act() const { return h_act_; }

    /// Draft-only Q8_0 screening lm_head buffers (null when --draft-lm-head bf16 or no MTP).
    const void* draft_head_q80() const { return draft_head_q80_; }
    const void* draft_head_screen() const { return draft_head_screen_; }
    const void* vision_dev() const { return vision_dev_; }

private:
    bool open_tiers(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err);
    bool build_draft_q80_screen(std::string& err);
    bool fuse_gdp_inputs(std::string& err);
    bool repack_mxfp8_planar(std::string& err);

    NemoChonkOptions cfg_;
    Pack pack_;
    model::ModelDesc desc_;
    int64_t max_context_ = 0;
    int device_ = 0;
    int read_fd_ = -1;

    std::map<std::string, DevTensor> dev_;
    std::vector<int> block_to_moe_idx_;  ///< logical block [0..39] -> dense MoE tier index [0..27] or -1

    std::unique_ptr<core::ExpertTier> tier_;
    std::unique_ptr<core::ExpertTier> draft_tier_;

    float* h_rows_ = nullptr;      ///< mapped pinned CPU expert output rows [kMaxWindowTokens * top_k * n_latent]
    float* h_rows_dev_ = nullptr;  ///< device-mapped alias of h_rows_
    float* h_act_ = nullptr;       ///< pinned host activation staging [kMaxWindowTokens * n_latent]

    void* draft_head_q80_ = nullptr;
    void* draft_head_screen_ = nullptr;
    void* vision_dev_ = nullptr;   ///< non-null only when --vision resident
};

}  // namespace basalt::models::nemochonk
