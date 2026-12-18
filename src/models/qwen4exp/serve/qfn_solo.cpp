// src/models/qwen4exp/serve/qfn_solo.cpp - a start without slots (a KV format whose attention cannot run batch windows): the
// one conversation's windows run on the verifier's solo path, its kept rows commit at once, and the draft layer drafts from
// the window's rows, all behind the same session hooks as a slot.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

bool QfnEngine::solo_enter(int b, int64_t pos) {
    (void) pos;
    if (solo_off_ || bslot_ss.empty() || !stages.empty() || ((slots_running_ > 1 || read_others_) && !turns)) return false;
    std::string e;
    if (solo_bound_ != nullptr && solo_b_ == b) return true;
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    // the slot's own state under the solo windows: a view carrying it, slot 0's too (bound to the solo session itself, a slot-0
    // window differs from the same window in a batch); the slots share one set of solo graphs, captured once and pointed at
    // the slot that runs alone now
    if (solo_bound_ != nullptr) solo_leave(e);
    make_view(rviews[(size_t) b], b);
    basalt::core::SessionState* view = &rviews[(size_t) b];
    if (solo_set_b_ < 0) {
        // the session's solo graphs take device memory: with the elastic KV they come out of the expert cache, as a batch window's do
        constexpr uint64_t kSoloGraphBytes = 48ull << 20;
        size_t fb = 0, tb = 0;
        basalt::core::gpu_mem_info(&fb, &tb);
        const bool room = kv_floor > 0 || (int64_t) fb >= ((int64_t) o.vram_reserve_mib << 20) + (int64_t) kSoloGraphBytes + (208ll << 20);
        if (!room || !graph_room(kSoloGraphBytes, e) || !ver.warm_session(view, e)) {
            if (!e.empty()) basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
        solo_set_b_ = b;
    } else if (solo_set_b_ != b) {
        if (!ver.warm_session(view, e)) {
            basalt::log::warn("basalt serve", "slot %d's solo windows: %s", b, e.c_str());
            return false;
        }
        solo_set_b_ = b;
    }
    if (!ver.bind_session(view, e) || (mtp_on && batch_spec && !mtp.use_store(b, e))) return false;
    if (mtp_on) mtp.set_ple_session(view);
    solo_bound_ = view;
    solo_b_ = b;
    return true;
}

// the batch windows run again: the verifier on the stage's own session, the PLE window the solo commits advanced back in the slot
bool QfnEngine::df2_commit_flush(std::string& e) {
    if (!df2_defer_pending_) return true;
    df2_defer_pending_ = false;
    if (!df2_on) return true;
    if (!df2_hooks[(size_t) df2_defer_b_].commit_seq(ver.dflash_tap(), ver.dflash_tap_rows(), df2_defer_pos_,
                                                     df2_defer_keep_, df2_stream_, e))
        return false;
    if (cudaEventRecord(df2_tap_done_, df2_stream_) != cudaSuccess) {
        e = std::string("dflash2 tap event: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    df2_tap_armed_ = true;
    df2_tap_unsynced_ = false;
    return true;
}

bool QfnEngine::dfly_wait_done(std::string& e) {
    if (!dfly_qsa_on) return true;
    if (dfly_qsa_runner.has_pending_graph()) {
        int ignored_n = 0;
        if (!dfly_qsa_runner.draft_end(solo_draft_, solo_conf_, S - 1, ignored_n, dfly_stream_, e)) return false;
        dfly_done_armed_ = false;
        return true;
    }
    if (!dfly_done_armed_) return true;
    if (cudaStreamWaitEvent(ver.stream(), dfly_done_ev_, 0) != cudaSuccess) {
        e = std::string("dfly2-qsa done wait: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    dfly_done_armed_ = false;
    return true;
}

bool QfnEngine::dfly_capture_row(int b, int ver_row, int64_t committed_pos, std::string& e) {
    if (!dfly_qsa_on || (size_t) b >= dfly_qsa_slots.size()) return true;
    const float* hm = ver.head_mixed();
    if (hm == nullptr) {
        e = "qwen4exp dfly2-qsa: verifier head_mixed is null";
        return false;
    }
    const int64_t cap = ver.dfly_qsa_sel_cap();
    const int32_t* sel_rows[kDflyQsaLayers] = {};
    for (int i = 0; i < kDflyQsaLayers; ++i) {
        const int32_t* base = ver.dfly_qsa_sel_tap(i);
        if (base == nullptr) {
            e = "qwen4exp dfly2-qsa: verifier sel tap missing";
            return false;
        }
        sel_rows[i] = base + (size_t) ver_row * (size_t) cap;
    }
    return dfly_qsa_slots[(size_t) b].capture_verify_row(hm + (size_t) ver_row * (size_t) g.n_embd,
                                                         sel_rows, committed_pos, ver.stream(), e);
}

bool QfnEngine::dfly_capture_rows_batch(const int* bs, const int* ver_rows, const int64_t* committed_pos, int count,
                                        std::string& e) {
    if (!dfly_qsa_on || count <= 0) return true;
    if (count == 1) return dfly_capture_row(bs[0], ver_rows[0], committed_pos[0], e);
    const float* hm = ver.head_mixed();
    if (hm == nullptr) {
        e = "qwen4exp dfly2-qsa: verifier head_mixed is null";
        return false;
    }
    const int64_t cap = ver.dfly_qsa_sel_cap();
    const int32_t* sel_base[kDflyQsaLayers] = {};
    for (int i = 0; i < kDflyQsaLayers; ++i) {
        sel_base[i] = ver.dfly_qsa_sel_tap(i);
        if (sel_base[i] == nullptr) {
            e = "qwen4exp dfly2-qsa: verifier sel tap missing";
            return false;
        }
    }
    const basalt::core::OnDevice on(0);
    basalt::kernels::DflyQsaCaptureBatchArgs args{};
    args.src_hidden_base = hm;
    for (int i = 0; i < kDflyQsaLayers; ++i) args.sel_base[i] = sel_base[i];
    args.E = (int) g.n_embd;
    args.cap = (int) cap;
    for (int i = 0; i < count; ++i) {
        const int b = bs[i];
        if ((size_t) b >= dfly_qsa_slots.size()) continue;
        float* dst_h = nullptr;
        int32_t* dst_s = nullptr;
        int width = 0;
        if (!dfly_qsa_slots[(size_t) b].prepare_batch_capture(committed_pos[i], dst_h, dst_s, width)) continue;
        const int slot = args.count++;
        args.dst_hidden[slot] = dst_h;
        args.dst_sel[slot] = dst_s;
        args.ver_row[slot] = ver_rows[i];
        args.width[slot] = width;
        if (args.count == basalt::kernels::DflyQsaCaptureBatchArgs::kMaxItems) {
            try {
                basalt::kernels::dfly2_qsa_capture_rows_batch(args, ver.stream());
            } catch (const std::exception& ex) {
                e = ex.what();
                return false;
            }
            args.count = 0;
        }
    }
    if (args.count > 0) {
        try {
            basalt::kernels::dfly2_qsa_capture_rows_batch(args, ver.stream());
        } catch (const std::exception& ex) {
            e = ex.what();
            return false;
        }
    }
    return true;
}

void QfnEngine::dfly_invalidate_slot(int b) {
    if (!dfly_qsa_on) return;
    if (dfly_stream_ != nullptr) {
        const basalt::core::OnDevice on0(0);
        (void) cudaStreamSynchronize(dfly_stream_);
    }
    dfly_qsa_runner.clear_pending_graph();
    dfly_done_armed_ = false;
    if (b >= 0 && (size_t) b < dfly_qsa_slots.size()) dfly_qsa_slots[(size_t) b].invalidate();
}

void QfnEngine::dfly_timing_on_prompt_end() {
    if (!dfly_timing_.enabled()) return;
    if (dfly_timing_.recorded_windows() > 0 || dfly_timing_.overflow_windows() > 0) {
        dfly_timing_on_turn_end(0, "prompt_boundary");
    }
}

void QfnEngine::dfly_timing_on_turn_end(uint64_t req_id, const char* trigger) {
    // Emit host-only DFly2 trunk dispatch proof outside timed work (after DONE/BDONE and at clean shutdown),
    // identically whether decode timers are enabled or disabled. Zero extra GPU ops.
    if (dfly_qsa_on && dfly_qsa_runner.on()) {
        const bool is_exit = (trigger != nullptr && std::strcmp(trigger, "exit") == 0);
        const DflyQsaTrunkStats turn_st = dfly_qsa_runner.take_turn_trunk_stats();
        const DflyQsaLinearStats turn_lin = dfly_qsa_runner.take_turn_linear_stats();
        const bool emit_trunk = turn_st.total_calls() > 0 || turn_st.draft_windows > 0;
        const bool emit_lin = dfly_qsa_w.nvfp4_cfg().any() && (turn_lin.total_matrices() > 0 || turn_lin.draft_windows > 0);
        if (emit_trunk || emit_lin) {
            const char* scope = is_exit ? "exit_turn" : (trigger != nullptr ? trigger : "turn_done");
            const uint64_t rid = req_id > 0 ? req_id : (dfly_timing_.enabled() ? (dfly_req_seq_ > 0 ? dfly_req_seq_ : 1) : ++dfly_req_seq_);
            if (emit_trunk) {
                const std::string line = dfly2_qsa_format_trunk_dispatch_line(
                    scope, rid, dfly_qsa_runner.trunk_attn_opt(), turn_st);
                basalt::log::info("basalt dfly2-trunk", "%s", line.c_str());
            }
            if (emit_lin) {
                const std::string lline = dfly2_qsa_format_linear_dispatch_line(
                    scope, rid, dfly_qsa_w.nvfp4_pack_stats(), turn_lin);
                basalt::log::info("basalt dfly2-nvfp4", "%s", lline.c_str());
            }
        }
        if (is_exit) {
            const auto& hs = dfly_qsa_runner.head_stats();
            basalt::log::info("basalt dfly2-head",
                              "DFLY2_HEAD_DISPATCH attention=%lld grouped=%lld clipped=%lld projected=%lld screened=%lld",
                              (long long) hs.attention, (long long) hs.grouped, (long long) hs.clipped,
                              (long long) hs.projected, (long long) hs.screened);
            if (hs.q4_lm)
                basalt::log::info("basalt dfly2-head", "DFLY2_Q4_LM_HEAD projected=%lld", (long long) hs.q4_lm);
            if (hs.nvfp4_lm)
                basalt::log::info("basalt dfly2-head", "DFLY2_NVFP4_LM_HEAD projected=%lld", (long long) hs.nvfp4_lm);
            const std::string cum_line = dfly2_qsa_format_trunk_dispatch_line(
                "shutdown", 0, dfly_qsa_runner.trunk_attn_opt(), dfly_qsa_runner.trunk_stats());
            basalt::log::info("basalt dfly2-trunk", "%s", cum_line.c_str());
            if (dfly_qsa_w.nvfp4_cfg().any()) {
                const std::string cum_lin = dfly2_qsa_format_linear_dispatch_line(
                    "shutdown", 0, dfly_qsa_w.nvfp4_pack_stats(), dfly_qsa_runner.linear_stats());
                basalt::log::info("basalt dfly2-nvfp4", "%s", cum_lin.c_str());
            }
        }
    }
    if (!dfly_timing_.enabled()) return;
    if (dfly_timing_.recorded_windows() == 0 && dfly_timing_.overflow_windows() == 0) {
        if (req_id > 0) {
            dfly_req_seq_ = req_id + 1;
            dfly_timing_.begin_request(dfly_req_seq_);
        }
        return;
    }
    std::vector<void*> streams;
    if (ver.stream() != nullptr) streams.push_back(static_cast<void*>(ver.stream()));
    if (ver.commit_stream() != nullptr) streams.push_back(static_cast<void*>(ver.commit_stream()));
    if (dfly_stream_ != nullptr) streams.push_back(static_cast<void*>(dfly_stream_));
    (void) dfly_timing_.flush(trigger, streams);
    dfly_req_seq_ = req_id > 0 ? (req_id + 1) : (dfly_req_seq_ + 1);
    dfly_timing_.begin_request(dfly_req_seq_);
}

bool QfnEngine::parity_logits_write(int slot, int64_t pos, int32_t in_tok, int32_t out_tok, int ver_row, std::string& e) {
    if (parity_logits_f_ == nullptr) return true;
    if (parity_logits_buf_.size() != (size_t) n_vocab) parity_logits_buf_.resize((size_t) n_vocab);
    if (!ver.copy_logits(ver_row, parity_logits_buf_.data())) {
        e = "parity-logits: exact head logits read failed";
        return false;
    }
    struct Header {
        uint32_t magic;
        uint32_t version;
        int32_t slot;
        int32_t input_token;
        int32_t token_id;
        int32_t vocab_size;
        int64_t position;
    };
    static_assert(sizeof(Header) == 32, "BPLT header must be 32 bytes");
    const Header hdr{0x544C5042u, 1u, slot, in_tok, out_tok, (int32_t) n_vocab, pos};
    if (std::fwrite(&hdr, sizeof hdr, 1, parity_logits_f_) != 1 ||
        std::fwrite(parity_logits_buf_.data(), sizeof(float), (size_t) n_vocab, parity_logits_f_) != (size_t) n_vocab ||
        std::fflush(parity_logits_f_) != 0) {
        e = "parity-logits: write failed";
        return false;
    }
    return true;
}

void QfnEngine::solo_leave(std::string& e) {
    (void) df2_commit_flush(e);
    if (solo_bound_ == nullptr) return;
    (void) ver.wait_commit(e);
    if (solo_bound_ != &ss) {
        basalt::core::SessionState& t = slot_state(solo_b_);
        t.ple_prev[0] = solo_bound_->ple_prev[0];
        t.ple_prev[1] = solo_bound_->ple_prev[1];
        t.ple_token = solo_bound_->ple_token;
    }
    (void) ver.bind_session(&ss, e);
    if (mtp_on) mtp.set_ple_session(&ss);
    solo_bound_ = nullptr;
    solo_b_ = -1;
}

Result QfnEngine::solo_window(int b, const basalt::model::DecodeRequest& r) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;
    std::string e;
    if (r.n_tokens < 1 || r.n_tokens > MR) return {Status::Error, "a window of " + std::to_string(r.n_tokens) + " rows"};
    const bool dtiming = dfly_qsa_on && dfly_timing_.enabled() && !in_read_windows_;
    if (dtiming) dfly_timing_.begin_window(false, b, 1, r.pos, r.n_tokens, dfly_qsa_w.dims().conf_clip);
    if (r.pos == 0 && !zero_slot(b, e)) return {Status::Error, e};
    if (bslot_ss.empty()) {   // a start without slots has no round to run these
        if (mtp_on && !mtp.use_main(e)) return {Status::Error, e};
        if (!round_begin(1, e)) return {Status::Error, e};
    } else if (solo_bound_ != &ss && solo_bound_ != &rviews[(size_t) b]) {
        return {Status::Error, "qwen4exp: a solo window of a slot that is not bound"};
    }
    basalt::kernels::SamplerParams sp;
    sp.greedy = true;
    if (r.sampling != nullptr) sp = *r.sampling;
    ver.set_sampling(sp);
    // a list longer than the top_k kernels keep is sampled through sorted rows: their buffers before the window
    if (!sp.greedy && basalt::kernels::sampler_list_len(sp.top_k, (int) n_vocab) > basalt::kernels::kSamplerNarrowMax &&
        (!ver.reserve_wide_sampler(e) || (pipe_on && !ver_b.reserve_wide_sampler(e))))
        return {Status::Error, e};
    // the penalty histories: one row of hist_n per window row, -1 in front
    const int hn = r.history != nullptr ? r.history_len : 0;
    if (hn > 0) {
        const int rows = r.n_tokens;
        for (int j = 0; j < rows; ++j) {
            int32_t* row = hist_stage.data() + (size_t) j * (size_t) hn;
            std::copy(r.history + (size_t) j * hn, r.history + (size_t) (j + 1) * hn, row);
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) rows * (size_t) hn * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
            return {Status::Error, "the penalty histories could not be staged"};
    }
    ver.set_history(hn > 0 ? d_hist : nullptr, hn);
    if (turns && bias_any_ && bias_bound_ != b) {   // the slots share the verifier: its bias is the window's slot's
        static const std::vector<float> none;
        const std::vector<float>& v = (size_t) b < slot_bias_.size() ? slot_bias_[(size_t) b] : none;
        if (!ver.set_logit_bias(v, e)) return {Status::Error, e};
        bias_bound_ = b;
    }
    if (df2_on) {
        if (!df2_commit_flush(e)) return {Status::Error, e};
        if (df2_tap_unsynced_) {
            if (cudaEventRecord(df2_tap_done_, df2_stream_) != cudaSuccess)
                return {Status::Error, std::string("dflash2 tap event: ") + cudaGetErrorString(cudaGetLastError())};
            df2_tap_armed_ = true;
            df2_tap_unsynced_ = false;
        }
        if (df2_tap_armed_) {
            if (cudaStreamWaitEvent(ver.stream(), df2_tap_done_, 0) != cudaSuccess)
                return {Status::Error, std::string("dflash2 tap wait: ") + cudaGetErrorString(cudaGetLastError())};
            df2_tap_armed_ = false;
        }
    }
    if (dfly_qsa_on && !dfly_wait_done(e)) return {Status::Error, e};
    {   // the slot's rows of the image position table, as its batch windows read them; a solo request drafts on the
        // main sequence, which takes the same rows
        const int32_t ro = vis_rope_offset(b);
        ver.set_solo_rope_offset(ro);
        if (pipe_on) ver_b.set_solo_rope_offset(ro);
        if (mtp_on) mtp.set_rope_offset(mtp.main_store(), ro);
    }
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    if (!ver.run(r.n_tokens, r.tokens, r.pos, win_pool_fn, win_pool_user, solo_out, e) || drive.d.failed) {
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        if (dtiming) dfly_timing_.finish_window();
        return {Status::Error, e};
    }
    if (dtiming) dfly_timing_.end_verify(ver.last_exec_info());
    solo_T_ = r.n_tokens;
    solo_pos_ = r.pos;
    solo_own_ = r.drawn_drafts;
    std::copy(r.tokens, r.tokens + r.n_tokens, solo_tok_);
    if (r.row_tokens != nullptr) std::copy(solo_out, solo_out + r.n_tokens, r.row_tokens);
    if (r.next_token != nullptr) *r.next_token = solo_out[r.n_tokens - 1];
    if (r.logits != nullptr && !ver.copy_logits(r.n_tokens - 1, r.logits)) return {Status::Error, "qwen4exp: the logits read failed"};
    return {};
}

// the rows the request keeps: the draft length rule learns from them, then they commit: the commit graph goes out once the
// drafts' kernels are launched (solo_draft), or before whatever needs it first, so the draft runs ahead of it
Result QfnEngine::solo_kept(int keep) {
    std::string e;
    const bool dtiming = dfly_qsa_on && dfly_timing_.enabled() && !in_read_windows_;
    if (dtiming) dfly_timing_.begin_kept(keep);
    solo_kept_ = keep;
    if (solo_T_ > 1 && solo_own_) solo_cum_.observe(solo_conf_, solo_T_ - 1, keep - 1);
    const int b = std::max(0, solo_b_);
    if (parity_logits_f_ != nullptr && !in_read_windows_) {
        for (int i = 0; i < keep; ++i) {
            if (!parity_logits_write(b, solo_pos_ + i, solo_tok_[i], solo_out[i], i, e))
                return {Status::Error, e};
        }
    }
    if (dfly_qsa_on) {
        if (solo_T_ > 1 && solo_own_ && (size_t) b < dfly_qsa_slots.size()) {
            dfly_qsa_slots[(size_t) b].observe_kept(keep, solo_T_ - 1);
        }
        if (keep > 0) {
            const int64_t t_tap0 = dtiming ? dfly_timing_.now_ns() : 0;
            if (dtiming) dfly_timing_.record_event(DflyEventSlot::kTapCopyStart, ver.stream());
            if (!dfly_capture_row(b, keep - 1, solo_pos_ + keep - 1, e)) return {Status::Error, e};
            if (dtiming) {
                dfly_timing_.record_event(DflyEventSlot::kTapCopyEnd, ver.stream());
                if (auto* w = dfly_timing_.current())
                    w->host_tap_copy_launch_ms += static_cast<double>(dfly_timing_.now_ns() - t_tap0) * 1e-6;
            }
        } else {
            dfly_invalidate_slot(b);
        }
        if (cudaEventRecord(dfly_verify_ev_, ver.stream()) != cudaSuccess) {
            return {Status::Error, std::string("dfly2-qsa verify event: ") + cudaGetErrorString(cudaGetLastError())};
        }
    }
    // the block drafter's context takes every window's kept rows, drafted after or not
    if (df_on && !dflash2.commit(0, solo_b_ >= 0 ? solo_b_ : 0, 0, keep, solo_pos_, ver.stream(), e)) return {Status::Error, e};
    const int64_t t_cm0 = dtiming ? dfly_timing_.now_ns() : 0;
    if (!ver.commit_defer(keep, e)) return {Status::Error, e};
    if (dtiming) {
        if (auto* w = dfly_timing_.current())
            w->host_commit_launch_ms += static_cast<double>(dfly_timing_.now_ns() - t_cm0) * 1e-6;
        dfly_timing_.end_kept(true, ver.commit_async_mode());
    }
    if (df2_on) {
        if (!df2_commit_flush(e)) return {Status::Error, e};
        df2_defer_b_ = std::max(0, solo_b_);
        df2_defer_pos_ = solo_pos_;
        df2_defer_keep_ = keep;
        df2_defer_pending_ = true;
    }
    return {};
}

// the draft layer takes the window's rows and drafts on from the last row kept
Result QfnEngine::solo_draft(int32_t anchor, int64_t pos, int n) {
    std::string e;
    solo_n_ = 0;
    if (df_on) return solo_draft_block(anchor, pos);
    if (dfly_qsa_on) {
        if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
        const int b = std::max(0, solo_b_);
        const int want = (df2_solo_drafts_ > 0 && ver.all_resident()) ? (S - 1) : (n > 0 ? std::min(n, S - 1) : (S - 1));
        const bool dtiming = dfly_timing_.enabled() && !in_read_windows_;
        if (dtiming) dfly_timing_.begin_draft(want, 1);
        if (cudaStreamWaitEvent(dfly_stream_, dfly_verify_ev_, 0) != cudaSuccess) {
            std::string ce;
            (void) ver.commit_flush(ce);
            if (dtiming) dfly_timing_.finish_window();
            return {Status::Error, std::string("dfly2-qsa wait verify: ") + cudaGetErrorString(cudaGetLastError())};
        }
        const bool tap_ok = dfly_qsa_slots[(size_t) b].valid_for(pos);
        if (!tap_ok) {
            ++dfly_tap_misses_;
            basalt::log::warn("basalt serve", "dfly2-qsa: slot %d missing committed tap for pos %lld (miss #%lld)",
                              b, (long long) pos, (long long) dfly_tap_misses_);
        }
        const bool will_run_draft = tap_ok && want > 0 && pos > 0;
        if (dtiming && will_run_draft) dfly_timing_.record_event(DflyEventSlot::kDraftStart, dfly_stream_);
        // Launch DFly2 draft graph BEFORE ver.commit_flush so gdn_commit overlaps concurrently on commit_stream
        // (matching DFlash2's commit/draft overlap; QSA KV pools are read-only and disjoint from commit_layers).
        if (!dfly_qsa_runner.draft_begin(dfly_qsa_slots[(size_t) b], anchor, pos, want, slot_state(b),
                                         vis_rope_offset(b), dfly_stream_, solo_draft_, solo_conf_, solo_n_, e)) {
            std::string ce;
            (void) ver.commit_flush(ce);
            if (dtiming) dfly_timing_.finish_window();
            return {Status::Error, e};
        }
        const int64_t t_cf0 = dtiming ? dfly_timing_.now_ns() : 0;
        std::string ce;
        if (!ver.commit_flush(ce)) {
            if (dtiming) dfly_timing_.finish_window();
            return {Status::Error, ce};
        }
        if (solo_hook_ != nullptr) (*solo_hook_)();
        if (dtiming) {
            if (auto* w = dfly_timing_.current())
                w->host_draft_commit_flush_ms += static_cast<double>(dfly_timing_.now_ns() - t_cf0) * 1e-6;
        }
        if (!dfly_qsa_runner.has_pending_graph()) {
            if (dtiming && will_run_draft) dfly_timing_.record_event(DflyEventSlot::kDraftEnd, dfly_stream_);
            if (cudaEventRecord(dfly_done_ev_, dfly_stream_) != cudaSuccess) {
                if (dtiming) dfly_timing_.finish_window();
                return {Status::Error, std::string("dfly2-qsa done event: ") + cudaGetErrorString(cudaGetLastError())};
            }
            dfly_done_armed_ = true;
            if (dtiming) {
                dfly_timing_.end_draft(solo_n_, tap_ok, will_run_draft,
                                       will_run_draft ? "eager_ungraphed" : "skipped",
                                       will_run_draft ? "dfly2_qsa_runner_eager_serial_head_sync" : "tap_invalid_or_pos0");
                dfly_timing_.finish_window();
            }
        }
        return {};
    }
    if (df2_on) {
        if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
        const int b = std::max(0, solo_b_);
        const int want = (df2_solo_drafts_ > 0 && ver.all_resident()) ? (S - 1) : (n > 0 ? std::min(n, S - 1) : (S - 1));
        Result dr;
        if (df2_defer_pending_ && df2_defer_b_ == b) {
            df2_defer_pending_ = false;
            dr = df2_hooks[(size_t) b].commit_and_draft_begin(ver.dflash_tap(), ver.dflash_tap_rows(), df2_defer_pos_,
                                                              df2_defer_keep_, anchor, pos, want, df2_stream_);
            if (dr.ok()) {
                df2_tap_unsynced_ = true;
                df2_tap_armed_ = false;
            }
        } else {
            if (!df2_commit_flush(e)) return {Status::Error, e};
            dr = df2_hooks[(size_t) b].draft_begin(anchor, pos, want, df2_stream_);
        }
        std::string ce;
        if (!dr.ok()) {
            (void) ver.commit_flush(ce);
            return dr;
        }
        if (!ver.commit_flush(ce)) return {Status::Error, ce};
        if (solo_hook_ != nullptr) (*solo_hook_)();
        return {};
    }
    if (!mtp_on) return {Status::NotImplemented, "this model has no drafter"};
    const int a = solo_kept_ - 1;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    solo_out[a] = anchor;
    const float cutoff = o.deterministic_parity ? 0.0f : solo_cum_.th();
    mtp.set_cum_th(cutoff);
    mtp.set_host_th(cutoff);
    if (const int32_t* top = ver.top_ids()) mtp.note_candidates(top, (a + 1) * basalt::core::Verifier::kTopIds);
    std::string ce;
    bool flushed = true;
    mtp.set_launch_hook([this, &ce, &flushed, hook = solo_hook_] {
        flushed = ver.commit_flush(ce);
        if (hook != nullptr) (*hook)();
    });
    const bool drafted = mtp.draft_from(ver.final_R_all(), solo_T_, solo_out, solo_pos_, a, solo_draft_, e, solo_conf_, &solo_chain_);
    mtp.set_launch_hook(nullptr);
    if (!drafted) return {Status::Error, e};
    if (!flushed || !ver.commit_flush(ce)) return {Status::Error, ce};
    solo_n_ = solo_chain_;
    return {};
}

// the block drafter: the window's kept rows join its context, then one block from the anchor
Result QfnEngine::solo_draft_block(int32_t anchor, int64_t pos) {
    std::string e, ce;
    if (pos != solo_pos_ + solo_kept_) return {Status::Error, "qwen4exp: drafts after a window the session did not keep"};
    const int sess = solo_b_ >= 0 ? solo_b_ : 0;
    const cudaStream_t s = ver.stream();
    if (!dflash2.draft(sess, anchor, pos, s, e))
        return {Status::Error, e};
    const bool flushed = ver.commit_flush(ce);
    if (solo_hook_ != nullptr) (*solo_hook_)();
    if (!flushed) return {Status::Error, ce};
    solo_n_ = dflash2.take(s, solo_draft_, solo_conf_, basalt::core::kMtpChainMax);
    return {};
}

Result QfnEngine::solo_draft_end(int32_t* ids, float* conf, int max_n, int& n) {
    if (dfly_qsa_on && dfly_qsa_runner.has_pending_graph()) {
        std::string e;
        if (!dfly_qsa_runner.draft_end(ids, conf, max_n, n, dfly_stream_, e))
            return {Status::Error, e};
        if (conf != nullptr && n > 0) std::copy(conf, conf + std::min(n, basalt::core::kMtpChainMax), solo_conf_);
        // draft_end synchronized dfly_stream_: all DFly2 reads are complete.
        dfly_done_armed_ = false;
        return {};
    }
    if (df2_on) {
        const int b = std::max(0, solo_b_);
        const bool will_sync = df2_hooks[(size_t) b].has_pending();
        const Result dr = df2_hooks[(size_t) b].draft_end(ids, conf, max_n, n, df2_stream_);
        if (dr.ok() && will_sync) {
            // draft_end synchronized df2_stream_: the tap read in commit_and_draft_begin is already complete.
            df2_tap_unsynced_ = false;
            df2_tap_armed_ = false;
        }
        return dr;
    }
    n = std::min(solo_n_, max_n);
    std::copy(solo_draft_, solo_draft_ + n, ids);
    std::copy(solo_conf_, solo_conf_ + n, conf);
    return {};
}

Result QfnEngine::slot_bias(int b, const float* bias) {
    if ((size_t) b >= slot_bias_.size()) slot_bias_.resize((size_t) b + 1);
    std::vector<float>& v = slot_bias_[(size_t) b];
    v.clear();
    if (bias != nullptr) {
        v.resize((size_t) n_vocab);
        if (cudaMemcpy(v.data(), bias, v.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            v.clear();
            return {Status::Error, "the logit bias could not be read"};
        }
        bias_any_ = true;
    }
    bias_bound_ = -2;   // the next window sets its slot's
    return {};
}

Result QfnEngine::solo_bias(const float* bias) {
    std::string e;
    std::vector<float> b;
    if (bias != nullptr) {
        b.resize((size_t) n_vocab);
        if (cudaMemcpy(b.data(), bias, b.size() * sizeof(float), cudaMemcpyDefault) != cudaSuccess)
            return {Status::Error, "the logit bias could not be read"};
    }
    if (!ver.set_logit_bias(b, e)) return {Status::Error, e};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
