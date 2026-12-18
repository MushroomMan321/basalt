// src/models/qwen4exp/cli/drafter_default.hpp - the drafter a start runs when --drafter names none (host only)
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::cli {

// What a start knows when it picks its drafter.
struct DrafterDefaultInputs {
    bool drafter_given = false;      // --drafter on the command line
    bool dflash2_dir_given = false;  // --dflash2 <dir> on the command line
    bool dfly2_qsa_given = false;    // --dfly2-qsa <path> on the command line
    bool pack_has_dflash2 = false;   // the pack carries a dflash2 section
    bool one_card = false;           // --gpu-mode one (no peer tier, no layer split)
    bool serve = false;              // basalt serve (the NVFP4 engine runs only there)
    bool spec_given = false;         // --spec on the command line
    int spec = 0;                    // its value
    int64_t n_embd = 0;              // the target's width
    int64_t df2_width = 0;           // the only width the NVFP4 DFlash 2 engine serves (kQ4Df2Width)
};

// True when the pack's dflash2 section runs on the graphed NVFP4 engine by default (as --drafter dflash2-nvfp4):
// a server on one card whose pack bundles a DFlash 2 drafter for a target of the engine's width, unless the command
// line chose a drafter (--drafter, --dflash2 <dir>, --dfly2-qsa <path>) or no speculation (--spec 0 or 1).
inline bool nvfp4_drafter_by_default(const DrafterDefaultInputs& in) {
    if (in.drafter_given || in.dflash2_dir_given || in.dfly2_qsa_given || !in.pack_has_dflash2) return false;
    if (!in.serve || !in.one_card) return false;
    if (in.spec_given && in.spec < 2) return false;
    return in.n_embd == in.df2_width;
}

}  // namespace basalt::models::qwen4exp::cli
