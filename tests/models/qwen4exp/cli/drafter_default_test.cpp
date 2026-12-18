// tests/models/qwen4exp/cli/drafter_default_test.cpp - a pack's bundled DFlash 2 section runs on the NVFP4 engine by
// default, and every explicit choice on the command line still wins (host only)
#include "models/qwen4exp/cli/drafter_default.hpp"

#include <cstdio>
#include <initializer_list>

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    using basalt::models::qwen4exp::cli::DrafterDefaultInputs;
    using basalt::models::qwen4exp::cli::nvfp4_drafter_by_default;
    DrafterDefaultInputs base;
    base.pack_has_dflash2 = true;
    base.one_card = true;
    base.serve = true;
    base.n_embd = 2048;
    base.df2_width = 2048;
    check(nvfp4_drafter_by_default(base), "a one-card server on a pack with a dflash2 section picks dflash2-nvfp4");

    DrafterDefaultInputs in = base;
    in.drafter_given = true;
    check(!nvfp4_drafter_by_default(in), "an explicit --drafter wins");
    in = base;
    in.dflash2_dir_given = true;
    check(!nvfp4_drafter_by_default(in), "an explicit --dflash2 <dir> wins");
    in = base;
    in.dfly2_qsa_given = true;
    check(!nvfp4_drafter_by_default(in), "an explicit --dfly2-qsa <path> wins");
    for (const int s : {0, 1}) {
        in = base;
        in.spec_given = true;
        in.spec = s;
        check(!nvfp4_drafter_by_default(in), "an explicit --spec 0 or 1 runs without a drafter");
    }
    in = base;
    in.spec_given = true;
    in.spec = 6;
    check(nvfp4_drafter_by_default(in), "an explicit --spec 6 keeps the default drafter");
    in = base;
    in.pack_has_dflash2 = false;
    check(!nvfp4_drafter_by_default(in), "a pack without a dflash2 section keeps its MTP or no drafter");
    in = base;
    in.one_card = false;
    check(!nvfp4_drafter_by_default(in), "several cards keep the old default");
    in = base;
    in.serve = false;
    check(!nvfp4_drafter_by_default(in), "basalt generate keeps the old default (the engine runs with serve only)");
    in = base;
    in.n_embd = 4096;
    check(!nvfp4_drafter_by_default(in), "a target of another width keeps the BF16 block drafter");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
