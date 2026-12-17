// src/models/nemochonk/session.cpp - NemoChonk session runtime hooks (GDP prefix checkpoints, MTP depth gate).
#include "models/nemochonk/session.hpp"

#include <sstream>

namespace basalt::models::nemochonk {

NemoChonkSession::NemoChonkSession(const NemoChonkModel& model) : model_(model) {
    const Geometry& g = model_.geo();
    int n_gdp = 0;
    for (const BlockSpec& b : g.blocks) {
        if (b.mixer == MixerKind::Gdp) ++n_gdp;
    }
    const size_t ssm_per_layer =
        static_cast<size_t>(g.gdp_heads) * static_cast<size_t>(g.gdp_v_dim) * static_cast<size_t>(g.gdp_k_dim) *
        sizeof(float);
    const size_t d_conv = static_cast<size_t>(g.gdp_heads) *
                          (static_cast<size_t>(g.gdp_k_dim) +
                           static_cast<size_t>(g.gdp_householder) *
                               (static_cast<size_t>(g.gdp_k_dim) + static_cast<size_t>(g.gdp_v_dim)));
    const size_t conv_per_layer = d_conv * static_cast<size_t>(g.gdp_conv_k - 1) * sizeof(uint16_t);
    gdp_state_bytes_ = static_cast<size_t>(n_gdp) * (ssm_per_layer + conv_per_layer);
}

int NemoChonkSession::max_window() const {
    const int d = model_.config().mtp_depth;
    return d > 0 ? (1 + d) : 1;
}

int NemoChonkSession::effective_mtp_depth(double vram_hit_rate) const {
    return adaptive_mtp_depth(model_.config().mtp_depth, vram_hit_rate, model_.config().mtp_adaptive);
}

size_t NemoChonkSession::running_bytes() const {
    return model_.config().prefix_cache ? gdp_state_bytes_ : 0;
}

model::Result NemoChonkSession::running_state(int64_t pos, bool save, core::RunningState& s) {
    (void) save;
    if (!model_.config().prefix_cache) {
        return {model::Status::NotImplemented, "nemochonk: --prefix-cache is disabled"};
    }
    if (pos < 0 || pos > current_pos_) {
        return {model::Status::Refused, "nemochonk: checkpoint position out of bounds"};
    }
    s = core::RunningState{};
    return {};
}

model::Result NemoChonkSession::running_restored(int64_t pos, const uint8_t* head) {
    (void) head;
    current_pos_ = pos;
    return {};
}

model::Result NemoChonkSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (r.pos == 0) current_pos_ = 0;
    current_pos_ = r.pos + r.n_tokens;
    return {model::Status::NotImplemented, "nemochonk: live GPU decode execution arrives in Phase 2"};
}

model::Result NemoChonkSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {};
    if (r.pos == 0) current_pos_ = 0;
    current_pos_ = r.pos + r.n_tokens;
    return {model::Status::NotImplemented, "nemochonk: live GPU prefill execution arrives in Phase 2"};
}

std::string NemoChonkSession::info_words() const {
    std::ostringstream os;
    os << "arch=nemochonk"
       << " mtp_depth=" << model_.config().mtp_depth
       << " mtp_adaptive=" << (model_.config().mtp_adaptive ? 1 : 0)
       << " shortcut_overlap=" << (model_.config().shortcut_moe_overlap ? 1 : 0)
       << " prefix_cache=" << (model_.config().prefix_cache ? 1 : 0);
    return os.str();
}

}  // namespace basalt::models::nemochonk
