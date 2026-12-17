// src/models/nemochonk/model.cpp - NemoChonk model plan/attach orchestration.
#include "models/nemochonk/model.hpp"

#include "basalt/log.hpp"
#include "models/nemochonk/session.hpp"

namespace basalt::models::nemochonk {

model::Result NemoChonkModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                   std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) reads;
    (void) sessions;
    if (req.paths.empty()) {
        return {model::Status::Error, "nemochonk: no model pack path provided"};
    }
    std::string err;
    if (!open_pack(req.paths[0], pack_, err)) {
        return {model::Status::Error, "nemochonk: " + err};
    }

    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_blocks;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_expert_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    max_context_ = req.max_context > 0 ? req.max_context : g.context_length;

    const char* vis_label = cfg_.vision_mode == VisionMode::Resident ? "resident"
                          : cfg_.vision_mode == VisionMode::CpuStage ? "cpu-stage"
                                                                     : "off";
    const char* head_label = cfg_.draft_lm_head == DraftLmHeadMode::Q80Screen ? "q80-screen" : "bf16";
    basalt::log::info("nemochonk",
                      "planned %d blocks (32 GDP / 8 DSA, %d experts top-%d, mtp_depth=%d adaptive=%d draft_head=%s "
                      "shortcut_overlap=%d vision=%s prefix_cache=%d)",
                      g.n_blocks, g.n_expert, g.n_expert_used, cfg_.mtp_depth, cfg_.mtp_adaptive ? 1 : 0, head_label,
                      cfg_.shortcut_moe_overlap ? 1 : 0, vis_label, cfg_.prefix_cache ? 1 : 0);
    return {};
}

model::Result NemoChonkModel::attach(const model::LoadRequest& req,
                                     std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int n_sess = req.sessions > 0 ? req.sessions : 1;
    sessions.clear();
    sessions.reserve(static_cast<size_t>(n_sess));
    for (int i = 0; i < n_sess; ++i) {
        sessions.push_back(std::make_unique<NemoChonkSession>(*this));
    }
    return {};
}

}  // namespace basalt::models::nemochonk
