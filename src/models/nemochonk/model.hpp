// src/models/nemochonk/model.hpp - Loaded NemoChonk model container (trunk, MTP, expert tier, separable vision).
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/nemochonk/options.hpp"
#include "models/nemochonk/pack.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::nemochonk {

class NemoChonkModel final : public model::LoadedModel {
public:
    explicit NemoChonkModel(NemoChonkOptions cfg = {}) : cfg_(std::move(cfg)) {}
    ~NemoChonkModel() override = default;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return max_context_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const NemoChonkOptions& config() const { return cfg_; }

private:
    NemoChonkOptions cfg_;
    Pack pack_;
    model::ModelDesc desc_;
    int64_t max_context_ = 0;
};

}  // namespace basalt::models::nemochonk
