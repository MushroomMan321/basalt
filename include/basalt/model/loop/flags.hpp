// include/basalt/model/loop/flags.hpp - the looped adapter's flags, the same on every model that takes them:
//
//   --loop-adapter PATH   (config key loop-adapter) the adapter's checkpoint (basalt/model/loop/checkpoint.hpp); unset,
//                         the base model, with nothing allocated and nothing run
//   --loop-passes N       (config key loop-passes) core passes per token; default the checkpoint's num_passes.  1 is the
//                         base path, bit for bit; above the checkpoint's max_trained_passes is refused
//   --loop-cd-omega F     (config key loop-cd-omega) LoopCD-Hidden extrapolation weight (0: off; default: 0.0)
//   --loop-cd-ref NAME    (config key loop-cd-ref) reference state for LoopCD-Hidden: prev or first (default: checkpoint's)
//
// A model takes them in its own parse_flag; a model without loop hooks leaves them unknown.
#pragma once

#include <string>

namespace basalt::model {

class FlagArgs;

namespace loop {

struct LoopFlags {
    std::string adapter;          ///< --loop-adapter (empty: none)
    int passes = 0;               ///< --loop-passes (0: the checkpoint's num_passes)
    float cd_omega = 0.0f;        ///< --loop-cd-omega (used when cd_omega_given is true)
    bool cd_omega_given = false;  ///< --loop-cd-omega explicitly passed on CLI/config
    std::string cd_ref;           ///< --loop-cd-ref ("", "prev", or "first")
    bool given() const { return !adapter.empty(); }
};

/// Takes --loop-adapter, --loop-passes, --loop-cd-omega or --loop-cd-ref with its value; false for any other flag.
/// A bad value is an error line and `code` 2.
bool parse_loop_flag(const std::string& a, FlagArgs& args, LoopFlags& f, int& code);
/// --loop-passes, --loop-cd-omega or --loop-cd-ref without --loop-adapter: false with `err`.
bool check_loop_flags(const LoopFlags& f, std::string& err);

}  // namespace loop
}  // namespace basalt::model
