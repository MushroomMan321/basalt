// src/models/nemochonk/session.hpp - Per-conversation NemoChonk session (GDP checkpoints, 4-slot MTP rollback, adaptive gate).
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/nemochonk/model.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::nemochonk {

class NemoChonkSession final : public model::ModelSession {
public:
    explicit NemoChonkSession(const NemoChonkModel& model);
    ~NemoChonkSession() override = default;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;

    int max_window() const override;
    bool copy_drafts() const override { return true; }

    /// Prefix-cache checkpoint support (GDP recurrent SSM + conv1d states across 32 M layers).
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;

    /// Live adaptive MTP depth given current VRAM expert cache hit rate.
    int effective_mtp_depth(double vram_hit_rate) const;

    std::string info_words() const override;

private:
    const NemoChonkModel& model_;
    int64_t current_pos_ = 0;
    size_t gdp_state_bytes_ = 0;
};

}  // namespace basalt::models::nemochonk
