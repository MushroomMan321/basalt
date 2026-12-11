// src/model/loop/flags.cpp - --loop-adapter, --loop-passes, --loop-cd-omega, --loop-cd-ref.  See include/basalt/model/loop/flags.hpp.
#include "basalt/model/loop/flags.hpp"

#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"

#include <cmath>
#include <cstdlib>

namespace basalt::model::loop {

bool parse_loop_flag(const std::string& a, FlagArgs& args, LoopFlags& f, int& code) {
    if (a == "--loop-adapter") {
        f.adapter = args.next("--loop-adapter");
        return true;
    }
    if (a == "--loop-passes") {
        const char* v = args.next("--loop-passes");
        char* e = nullptr;
        const long n = std::strtol(v, &e, 10);
        if (e == v || *e != '\0' || n < 1 || n > 64) {
            basalt::log::error("basalt", "--loop-passes: expected a pass count of 1 or more, got '%s'", v);
            code = 2;
            return true;
        }
        f.passes = (int) n;
        return true;
    }
    if (a == "--loop-cd-omega") {
        const char* v = args.next("--loop-cd-omega");
        char* e = nullptr;
        const float w = std::strtof(v, &e);
        if (e == v || *e != '\0' || !std::isfinite(w)) {
            basalt::log::error("basalt", "--loop-cd-omega: expected a finite number, got '%s'", v);
            code = 2;
            return true;
        }
        f.cd_omega = w;
        f.cd_omega_given = true;
        return true;
    }
    if (a == "--loop-cd-ref") {
        const std::string v = args.next("--loop-cd-ref");
        if (v != "prev" && v != "first") {
            basalt::log::error("basalt", "--loop-cd-ref: expected 'prev' or 'first', got '%s'", v.c_str());
            code = 2;
            return true;
        }
        f.cd_ref = v;
        return true;
    }
    return false;
}

bool check_loop_flags(const LoopFlags& f, std::string& err) {
    if (f.adapter.empty()) {
        if (f.passes > 0) {
            err = "--loop-passes needs --loop-adapter";
            return false;
        }
        if (f.cd_omega_given) {
            err = "--loop-cd-omega needs --loop-adapter";
            return false;
        }
        if (!f.cd_ref.empty()) {
            err = "--loop-cd-ref needs --loop-adapter";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::model::loop
