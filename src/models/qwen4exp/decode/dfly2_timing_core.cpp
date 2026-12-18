// src/models/qwen4exp/decode/dfly2_timing_core.cpp - Pure host state machine, deferred event resolver,
// and JSONL/summary formatter for default-off DFly2-QSA per-window decode timing (no CUDA dependency).
#include "basalt/models/qwen4exp/decode/dfly2_timing.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <utility>

namespace basalt::models::qwen4exp {

namespace {

inline double ns_to_ms(int64_t delta_ns) {
    return static_cast<double>(delta_ns) * 1e-6;
}

std::string json_escape(const char* s) {
    if (s == nullptr) return "";
    std::string out;
    for (const char* p = s; *p != '\0'; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string fmt_num(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.4f", v);
    return buf;
}

void append_span_json(std::string& out, const char* key, const DflyTimedSpan& sp, bool comma) {
    if (comma) out += ',';
    out += '\"';
    out += key;
    out += "\":{\"status\":\"";
    out += dfly_span_status_name(sp.status);
    out += "\",\"ms\":";
    if (sp.status == DflySpanStatus::Ok) out += fmt_num(sp.ms);
    else out += "null";
    if (sp.nested) {
        out += ",\"nested\":true,\"parent\":\"";
        out += json_escape(sp.parent);
        out += '\"';
    }
    if (sp.overlap) out += ",\"overlap\":true";
    if (sp.reason != nullptr && sp.reason[0] != '\0') {
        out += ",\"reason\":\"";
        out += json_escape(sp.reason);
        out += '\"';
    }
    if (sp.cuda_err != 0) {
        out += ",\"cuda_err\":";
        out += std::to_string(sp.cuda_err);
    }
    out += '}';
}

struct StatRow {
    double mean = 0.0;
    double median = 0.0;
    double p90 = 0.0;
    double max = 0.0;
    size_t n = 0;
};

StatRow summarize_vec(std::vector<double> v) {
    StatRow r;
    if (v.empty()) return r;
    std::sort(v.begin(), v.end());
    double sum = 0.0;
    for (double x : v) sum += x;
    r.n = v.size();
    r.mean = sum / static_cast<double>(v.size());
    r.median = v[v.size() / 2];
    r.p90 = v[(v.size() * 9) / 10];
    r.max = v.back();
    return r;
}

void append_stat_json(std::string& out, const char* key, const std::vector<double>& v, bool comma) {
    if (comma) out += ',';
    out += '\"';
    out += key;
    out += "\":";
    const StatRow r = summarize_vec(v);
    if (r.n == 0) {
        out += "{\"n\":0,\"mean\":null,\"median\":null,\"p90\":null,\"max\":null}";
        return;
    }
    out += "{\"n\":";
    out += std::to_string(r.n);
    out += ",\"mean\":";
    out += fmt_num(r.mean);
    out += ",\"median\":";
    out += fmt_num(r.median);
    out += ",\"p90\":";
    out += fmt_num(r.p90);
    out += ",\"max\":";
    out += fmt_num(r.max);
    out += '}';
}

bool is_steady_window(const DflyWindowRecord& r) {
    if (r.first_window_of_req || r.pool_overflow) return false;
    if (r.verify_exec.mode == VerifyExecInfo::Mode::SoloGraphCaptureThenReplay ||
        r.verify_exec.mode == VerifyExecInfo::Mode::BatchGraphCaptureThenReplay)
        return false;
    return true;
}

}  // namespace

const char* verify_exec_mode_name(VerifyExecInfo::Mode m) {
    switch (m) {
        case VerifyExecInfo::Mode::SoloGraphReplay: return "solo_graph_replay";
        case VerifyExecInfo::Mode::SoloGraphCaptureThenReplay: return "solo_graph_capture_then_replay";
        case VerifyExecInfo::Mode::SoloGraphUpdateThenReplay: return "solo_graph_update_then_replay";
        case VerifyExecInfo::Mode::BatchGraphReplay: return "batch_graph_replay";
        case VerifyExecInfo::Mode::BatchGraphCaptureThenReplay: return "batch_graph_capture_then_replay";
        case VerifyExecInfo::Mode::EagerFallback: return "eager_fallback";
        case VerifyExecInfo::Mode::Unknown:
        default: return "unknown";
    }
}

const char* dfly_span_status_name(DflySpanStatus s) {
    switch (s) {
        case DflySpanStatus::Ok: return "ok";
        case DflySpanStatus::Unavailable: return "unavailable";
        case DflySpanStatus::CaptureSkipped: return "capture_skipped";
        case DflySpanStatus::EventRecordError: return "event_record_error";
        case DflySpanStatus::EventElapsedError: return "event_elapsed_error";
        case DflySpanStatus::PoolExhausted: return "pool_exhausted";
    }
    return "unavailable";
}

int64_t dfly_monotonic_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

DflyDecodeTiming::~DflyDecodeTiming() {
    release();
}

bool DflyDecodeTiming::init(size_t max_windows, bool emit_per_window_jsonl, DflyTimingOps ops) {
    release();
    if (max_windows == 0 || max_windows > static_cast<size_t>(kDflyTimingMaxCap)) return false;
    if (!ops.create_event || !ops.destroy_event || !ops.record_event || !ops.elapsed_ms) return false;

    ops_ = std::move(ops);
    if (!ops_.mono_ns) ops_.mono_ns = &dfly_monotonic_ns;
    cap_ = max_windows;
    emit_per_window_ = emit_per_window_jsonl;
    events_.assign(cap_ * static_cast<size_t>(kDflyEventsPerWindow), nullptr);
    records_.assign(cap_, DflyWindowRecord{});
    count_ = 0;
    overflow_count_ = 0;
    init_event_errors_ = 0;
    window_open_ = false;
    current_overflow_ = false;
    has_prev_in_req_ = false;

    for (void*& ev : events_) {
        void* h = nullptr;
        const int rc = ops_.create_event(&h);
        if (rc == 0 && h != nullptr) {
            ev = h;
        } else {
            ev = nullptr;
            ++init_event_errors_;
        }
    }
    enabled_ = true;
    return true;
}

void DflyDecodeTiming::release() {
    if (!events_.empty() && ops_.destroy_event) {
        for (void*& ev : events_) {
            if (ev != nullptr) {
                ops_.destroy_event(ev);
                ev = nullptr;
            }
        }
    }
    events_.clear();
    records_.clear();
    enabled_ = false;
    cap_ = 0;
    count_ = 0;
    overflow_count_ = 0;
    window_open_ = false;
    current_overflow_ = false;
    has_prev_in_req_ = false;
}

void DflyDecodeTiming::begin_request(uint64_t req_id) {
    if (!enabled_) return;
    current_req_id_ = req_id;
    req_win_seq_ = 0;
    has_prev_in_req_ = false;
    prev_win_start_ns_ = 0;
    prev_win_end_ns_ = 0;
    window_open_ = false;
    current_overflow_ = false;
}

void DflyDecodeTiming::begin_window(bool is_batch, int slot, int n_segs, int64_t pos0, int rows, float conf_clip) {
    if (!enabled_) return;
    if (window_open_) finish_window();

    const int64_t t_now = now_ns();
    if (current_req_id_ == 0) current_req_id_ = 1;
    const uint64_t wid = req_win_seq_++;
    const uint64_t gwid = ++global_win_seq_;

    if (count_ >= cap_) {
        ++overflow_count_;
        window_open_ = true;
        current_overflow_ = true;
        prev_win_start_ns_ = t_now;
        has_prev_in_req_ = true;
        return;
    }

    DflyWindowRecord& rec = records_[count_];
    rec = DflyWindowRecord{};
    rec.req_id = current_req_id_;
    rec.win_id = wid;
    rec.global_win_id = gwid;
    rec.is_batch = is_batch;
    rec.first_window_of_req = (wid == 0);
    rec.pool_overflow = false;
    rec.slot = slot;
    rec.n_segs = n_segs;
    rec.pos0 = pos0;
    rec.rows = rows;
    rec.conf_clip = conf_clip;
    rec.t_win_start_ns = t_now;

    if (has_prev_in_req_) {
        if (prev_win_end_ns_ > 0 && t_now >= prev_win_end_ns_) {
            rec.has_loop_gap = true;
            rec.host_loop_gap_ms = ns_to_ms(t_now - prev_win_end_ns_);
        }
        if (prev_win_start_ns_ > 0 && t_now >= prev_win_start_ns_) {
            rec.has_win_to_win = true;
            rec.host_win_to_win_ms = ns_to_ms(t_now - prev_win_start_ns_);
        }
    }

    const size_t base = count_ * static_cast<size_t>(kDflyEventsPerWindow);
    for (int s = 0; s < kDflyEventsPerWindow; ++s) {
        rec.ev_state[static_cast<size_t>(s)] =
            (events_[base + static_cast<size_t>(s)] != nullptr) ? DflyEventState::NotRecorded : DflyEventState::AllocMissing;
        rec.ev_err[static_cast<size_t>(s)] = 0;
    }

    window_open_ = true;
    current_overflow_ = false;
    ++count_;
}

DflyWindowRecord* DflyDecodeTiming::current() {
    if (!enabled_ || !window_open_ || current_overflow_ || count_ == 0) return nullptr;
    return &records_[count_ - 1];
}

const DflyWindowRecord* DflyDecodeTiming::current() const {
    if (!enabled_ || !window_open_ || current_overflow_ || count_ == 0) return nullptr;
    return &records_[count_ - 1];
}

void DflyDecodeTiming::end_verify(const VerifyExecInfo& info) {
    DflyWindowRecord* w = current();
    if (w == nullptr) return;
    const int64_t t_now = now_ns();
    w->t_verify_end_ns = t_now;
    w->verify_exec = info;
    if (t_now >= w->t_win_start_ns) w->host_verify_total_ms = ns_to_ms(t_now - w->t_win_start_ns);
}

void DflyDecodeTiming::begin_kept(int kept) {
    DflyWindowRecord* w = current();
    if (w == nullptr) return;
    const int64_t t_now = now_ns();
    w->t_kept_start_ns = t_now;
    w->kept = kept;
    if (w->t_verify_end_ns > 0 && t_now >= w->t_verify_end_ns) {
        w->host_accept_gap_ms = ns_to_ms(t_now - w->t_verify_end_ns);
    }
}

void DflyDecodeTiming::end_kept(bool commit_ran, bool commit_async_overlaps_draft) {
    DflyWindowRecord* w = current();
    if (w == nullptr) return;
    const int64_t t_now = now_ns();
    w->t_kept_end_ns = t_now;
    w->commit_ran = commit_ran;
    w->commit_async_overlaps_draft = commit_async_overlaps_draft;
    if (w->t_kept_start_ns > 0 && t_now >= w->t_kept_start_ns) {
        w->host_kept_total_ms = ns_to_ms(t_now - w->t_kept_start_ns);
    }
    w->t_win_end_ns = t_now;
    if (t_now >= w->t_win_start_ns) w->host_window_wall_ms = ns_to_ms(t_now - w->t_win_start_ns);
}

void DflyDecodeTiming::begin_draft(int want, int draft_slots_run) {
    DflyWindowRecord* w = current();
    if (w == nullptr) return;
    const int64_t t_now = now_ns();
    w->t_draft_start_ns = t_now;
    w->draft_want = want;
    w->draft_slots_run = draft_slots_run;
    if (w->t_kept_end_ns > 0 && t_now >= w->t_kept_end_ns) {
        w->host_kept_to_draft_gap_ms = ns_to_ms(t_now - w->t_kept_end_ns);
    }
}

void DflyDecodeTiming::end_draft(int drafts_made, bool tap_valid, bool draft_ran,
                                 const char* exec_mode, const char* exec_reason) {
    DflyWindowRecord* w = current();
    if (w == nullptr) return;
    const int64_t t_now = now_ns();
    w->drafts_made = drafts_made;
    w->tap_valid = tap_valid;
    w->draft_ran = draft_ran;
    w->draft_exec_mode = exec_mode != nullptr ? exec_mode : "unknown";
    w->draft_exec_reason = exec_reason != nullptr ? exec_reason : "unknown";
    if (w->t_draft_start_ns > 0 && t_now >= w->t_draft_start_ns) {
        w->host_draft_total_ms = ns_to_ms(t_now - w->t_draft_start_ns);
    }
    w->t_win_end_ns = t_now;
    if (t_now >= w->t_win_start_ns) w->host_window_wall_ms = ns_to_ms(t_now - w->t_win_start_ns);
}

void DflyDecodeTiming::finish_window() {
    if (!enabled_ || !window_open_) return;
    const int64_t t_now = now_ns();
    if (!current_overflow_ && count_ > 0) {
        DflyWindowRecord& w = records_[count_ - 1];
        if (w.t_win_end_ns == 0) w.t_win_end_ns = t_now;
        if (w.t_win_end_ns >= w.t_win_start_ns) {
            w.host_window_wall_ms = ns_to_ms(w.t_win_end_ns - w.t_win_start_ns);
        }
        prev_win_start_ns_ = w.t_win_start_ns;
        prev_win_end_ns_ = w.t_win_end_ns;
        has_prev_in_req_ = true;
    } else {
        prev_win_end_ns_ = t_now;
        has_prev_in_req_ = true;
    }
    window_open_ = false;
    current_overflow_ = false;
}

void DflyDecodeTiming::record_event(DflyEventSlot slot, void* stream) {
    record_event_index(static_cast<int>(slot), stream);
}

void DflyDecodeTiming::record_event_index(int slot_idx, void* stream) {
    DflyWindowRecord* w = current();
    if (w == nullptr || slot_idx < 0 || slot_idx >= kDflyEventsPerWindow) return;
    const size_t idx = count_ - 1;
    const size_t flat = idx * static_cast<size_t>(kDflyEventsPerWindow) + static_cast<size_t>(slot_idx);
    void* ev = events_[flat];
    if (ev == nullptr) {
        w->ev_state[static_cast<size_t>(slot_idx)] = DflyEventState::AllocMissing;
        return;
    }
    if (ops_.is_capturing && ops_.is_capturing(stream)) {
        w->ev_state[static_cast<size_t>(slot_idx)] = DflyEventState::CaptureSkipped;
        return;
    }
    const int rc = ops_.record_event(ev, stream);
    if (rc == 0) {
        w->ev_state[static_cast<size_t>(slot_idx)] = DflyEventState::Recorded;
        w->ev_err[static_cast<size_t>(slot_idx)] = 0;
    } else {
        w->ev_state[static_cast<size_t>(slot_idx)] = DflyEventState::RecordError;
        w->ev_err[static_cast<size_t>(slot_idx)] = rc;
    }
}

DflyTimedSpan DflyDecodeTiming::resolve_pair(size_t idx_a, int slot_a, size_t idx_b, int slot_b,
                                             bool nested, bool force_overlap, const char* parent,
                                             const char* unavail_reason) const {
    DflyTimedSpan sp;
    sp.nested = nested;
    sp.overlap = force_overlap;
    sp.parent = parent != nullptr ? parent : "";

    if (idx_a >= count_ || idx_b >= count_ || slot_a < 0 || slot_a >= kDflyEventsPerWindow ||
        slot_b < 0 || slot_b >= kDflyEventsPerWindow) {
        sp.status = DflySpanStatus::Unavailable;
        sp.reason = unavail_reason != nullptr ? unavail_reason : "invalid_index";
        return sp;
    }

    const DflyEventState sa = records_[idx_a].ev_state[static_cast<size_t>(slot_a)];
    const DflyEventState sb = records_[idx_b].ev_state[static_cast<size_t>(slot_b)];

    if (sa == DflyEventState::CaptureSkipped || sb == DflyEventState::CaptureSkipped) {
        sp.status = DflySpanStatus::CaptureSkipped;
        sp.reason = "stream_capture_active";
        return sp;
    }
    if (sa == DflyEventState::RecordError || sb == DflyEventState::RecordError) {
        sp.status = DflySpanStatus::EventRecordError;
        sp.reason = "cudaEventRecord_failed";
        sp.cuda_err = (sa == DflyEventState::RecordError)
                          ? records_[idx_a].ev_err[static_cast<size_t>(slot_a)]
                          : records_[idx_b].ev_err[static_cast<size_t>(slot_b)];
        return sp;
    }
    if (sa == DflyEventState::AllocMissing || sb == DflyEventState::AllocMissing) {
        sp.status = DflySpanStatus::EventRecordError;
        sp.reason = "event_alloc_missing";
        return sp;
    }
    if (sa != DflyEventState::Recorded || sb != DflyEventState::Recorded) {
        sp.status = DflySpanStatus::Unavailable;
        sp.reason = unavail_reason != nullptr ? unavail_reason : "stage_not_run";
        return sp;
    }

    void* eva = events_[idx_a * static_cast<size_t>(kDflyEventsPerWindow) + static_cast<size_t>(slot_a)];
    void* evb = events_[idx_b * static_cast<size_t>(kDflyEventsPerWindow) + static_cast<size_t>(slot_b)];
    float ms = 0.0f;
    const int rc = ops_.elapsed_ms(&ms, eva, evb);
    if (rc != 0) {
        sp.status = DflySpanStatus::EventElapsedError;
        sp.reason = "cudaEventElapsedTime_failed";
        sp.cuda_err = rc;
        return sp;
    }
    sp.status = DflySpanStatus::Ok;
    sp.ms = static_cast<double>(ms);
    if (sp.ms < 0.0) {
        sp.overlap = true;
        sp.reason = "negative_cross_stream_overlap";
    } else if (force_overlap) {
        sp.reason = "async_stream_overlap";
    }
    return sp;
}

DflyResolvedWindow DflyDecodeTiming::resolve_window(size_t idx, bool has_prev) const {
    DflyResolvedWindow r{};
    if (idx >= count_) return r;
    const DflyWindowRecord& rec = records_[idx];

    auto account = [&](const DflyTimedSpan& sp) {
        if (sp.status == DflySpanStatus::EventRecordError || sp.status == DflySpanStatus::EventElapsedError) {
            ++r.event_errors;
        } else if (sp.status == DflySpanStatus::CaptureSkipped) {
            ++r.capture_skipped;
        }
    };

    r.verify_graph = resolve_pair(idx, static_cast<int>(DflyEventSlot::kVerifyGraphStart),
                                  idx, static_cast<int>(DflyEventSlot::kVerifyGraphEnd),
                                  false, false, "", "verify_not_recorded");
    account(r.verify_graph);

    r.verify_post_sample = resolve_pair(idx, static_cast<int>(DflyEventSlot::kVerifyGraphEnd),
                                        idx, static_cast<int>(DflyEventSlot::kVerifyPostSampleEnd),
                                        false, false, "",
                                        rec.verify_exec.post_sample_eager ? "post_sample_not_recorded" : "greedy_no_post_sample");
    account(r.verify_post_sample);

    r.tap_copy = resolve_pair(idx, static_cast<int>(DflyEventSlot::kTapCopyStart),
                              idx, static_cast<int>(DflyEventSlot::kTapCopyEnd),
                              false, false, "", rec.kept > 0 ? "tap_copy_not_recorded" : "kept_zero_invalidated");
    account(r.tap_copy);

    r.accept_commit = resolve_pair(idx, static_cast<int>(DflyEventSlot::kCommitStart),
                                   idx, static_cast<int>(DflyEventSlot::kCommitEnd),
                                   false, rec.commit_async_overlaps_draft && rec.draft_ran, "",
                                   rec.commit_ran ? "commit_not_recorded" : "commit_not_run");
    account(r.accept_commit);

    const char* no_draft_why = !rec.draft_ran
                                   ? (rec.tap_valid ? "window_did_not_draft" : "tap_invalid_or_pos0")
                                   : "draft_event_not_recorded";

    r.verify_to_draft_gap = resolve_pair(idx, static_cast<int>(DflyEventSlot::kTapCopyEnd),
                                         idx, static_cast<int>(DflyEventSlot::kDraftStart),
                                         false, false, "", no_draft_why);
    account(r.verify_to_draft_gap);

    r.draft_total = resolve_pair(idx, static_cast<int>(DflyEventSlot::kDraftStart),
                                 idx, static_cast<int>(DflyEventSlot::kDraftEnd),
                                 false, false, "", no_draft_why);
    account(r.draft_total);

    r.draft_prep = resolve_pair(idx, static_cast<int>(DflyEventSlot::kDraftStart),
                                idx, static_cast<int>(DflyEventSlot::kDraftPrepEnd),
                                true, false, "draft_total", no_draft_why);
    account(r.draft_prep);

    r.draft_copy_mask = resolve_pair(idx, static_cast<int>(DflyEventSlot::kDraftMaskCopyStart),
                                     idx, static_cast<int>(DflyEventSlot::kDraftMaskCopyEnd),
                                     true, false, "draft_prep", no_draft_why);
    account(r.draft_copy_mask);

    r.draft_copy_pos = resolve_pair(idx, static_cast<int>(DflyEventSlot::kDraftPosCopyStart),
                                    idx, static_cast<int>(DflyEventSlot::kDraftPosCopyEnd),
                                    true, false, "draft_prep", no_draft_why);
    account(r.draft_copy_pos);

    r.draft_trunk = resolve_pair(idx, static_cast<int>(DflyEventSlot::kDraftTrunkStart),
                                 idx, static_cast<int>(DflyEventSlot::kDraftTrunkEnd),
                                 true, false, "draft_total", no_draft_why);
    account(r.draft_trunk);

    double qsa_trunk_sum = 0.0;
    bool qsa_trunk_all_ok = true;
    DflySpanStatus qsa_trunk_err_status = DflySpanStatus::Unavailable;
    const char* qsa_trunk_err_reason = no_draft_why;
    int qsa_trunk_cuda_err = 0;
    for (int l = 0; l < kDflyTimingTrunkLayers; ++l) {
        DflyTimedSpan& ls = r.draft_trunk_qsa_layers[static_cast<size_t>(l)];
        ls = resolve_pair(idx, dfly_trunk_qsa_start_slot(l), idx, dfly_trunk_qsa_end_slot(l),
                          true, false, "draft_trunk", no_draft_why);
        account(ls);
        if (ls.status == DflySpanStatus::Ok) {
            qsa_trunk_sum += ls.ms;
        } else {
            qsa_trunk_all_ok = false;
            if (qsa_trunk_err_status == DflySpanStatus::Unavailable ||
                ls.status == DflySpanStatus::EventRecordError ||
                ls.status == DflySpanStatus::EventElapsedError) {
                qsa_trunk_err_status = ls.status;
                qsa_trunk_err_reason = ls.reason;
                qsa_trunk_cuda_err = ls.cuda_err;
            }
        }
    }
    r.draft_trunk_qsa_sum.nested = true;
    r.draft_trunk_qsa_sum.parent = "draft_trunk";
    if (qsa_trunk_all_ok) {
        r.draft_trunk_qsa_sum.status = DflySpanStatus::Ok;
        r.draft_trunk_qsa_sum.ms = qsa_trunk_sum;
    } else {
        r.draft_trunk_qsa_sum.status = qsa_trunk_err_status;
        r.draft_trunk_qsa_sum.reason = qsa_trunk_err_reason;
        r.draft_trunk_qsa_sum.cuda_err = qsa_trunk_cuda_err;
    }

    r.draft_trunk_non_qsa_derived.nested = true;
    r.draft_trunk_non_qsa_derived.parent = "draft_trunk";
    if (r.draft_trunk.status == DflySpanStatus::Ok && r.draft_trunk_qsa_sum.status == DflySpanStatus::Ok) {
        r.draft_trunk_non_qsa_derived.status = DflySpanStatus::Ok;
        r.draft_trunk_non_qsa_derived.ms = r.draft_trunk.ms - r.draft_trunk_qsa_sum.ms;
    } else {
        r.draft_trunk_non_qsa_derived.status = DflySpanStatus::Unavailable;
        r.draft_trunk_non_qsa_derived.reason = "requires_trunk_and_qsa_ok";
    }

    r.draft_hc_kv_prep = resolve_pair(idx, static_cast<int>(DflyEventSlot::kDraftHcKvPrepStart),
                                      idx, static_cast<int>(DflyEventSlot::kDraftHcKvPrepEnd),
                                      true, false, "draft_total", no_draft_why);
    account(r.draft_hc_kv_prep);

    r.draft_serial_heads = resolve_pair(idx, static_cast<int>(DflyEventSlot::kDraftHeadsStart),
                                        idx, static_cast<int>(DflyEventSlot::kDraftHeadsEnd),
                                        true, false, "draft_total", no_draft_why);
    account(r.draft_serial_heads);

    double step_sum = 0.0, copy_sum = 0.0, hqsa_sum = 0.0, lm_sum = 0.0;
    int steps_ok = 0, copy_ok = 0, hqsa_ok = 0, lm_ok = 0;
    const int steps_expected = std::clamp(rec.head_steps_run, 0, kDflyTimingMaxHeads);
    for (int j = 0; j < kDflyTimingMaxHeads; ++j) {
        const char* step_why = (j >= steps_expected) ? "step_not_executed" : no_draft_why;
        auto& hs = r.head_step[static_cast<size_t>(j)];
        auto& hc = r.head_copy[static_cast<size_t>(j)];
        auto& hq = r.head_qsa[static_cast<size_t>(j)];
        auto& hl = r.head_lm[static_cast<size_t>(j)];

        hs = resolve_pair(idx, dfly_head_step_start_slot(j), idx, dfly_head_step_end_slot(j),
                          true, false, "draft_serial_heads", step_why);
        hc = resolve_pair(idx, dfly_head_copy_start_slot(j), idx, dfly_head_copy_end_slot(j),
                          true, false, "head_step", step_why);
        hq = resolve_pair(idx, dfly_head_qsa_start_slot(j), idx, dfly_head_qsa_end_slot(j),
                          true, false, "head_step", step_why);
        hl = resolve_pair(idx, dfly_head_lm_start_slot(j), idx, dfly_head_step_end_slot(j),
                          true, false, "head_step",
                          (j < steps_expected && rec.conf_clip > 0.0f) ? "clipped_before_lm_head" : step_why);
        account(hs);
        account(hc);
        account(hq);
        account(hl);

        if (hs.status == DflySpanStatus::Ok) { step_sum += hs.ms; ++steps_ok; }
        if (hc.status == DflySpanStatus::Ok) { copy_sum += hc.ms; ++copy_ok; }
        if (hq.status == DflySpanStatus::Ok) { hqsa_sum += hq.ms; ++hqsa_ok; }
        if (hl.status == DflySpanStatus::Ok) { lm_sum += hl.ms; ++lm_ok; }
    }

    auto set_agg = [&](DflyTimedSpan& dst, const char* parent, int ok_n, double sum_v, const char* why) {
        dst.nested = true;
        dst.parent = parent;
        if (steps_expected > 0 && ok_n > 0) {
            dst.status = DflySpanStatus::Ok;
            dst.ms = sum_v;
            if (ok_n < steps_expected) dst.reason = "partial_steps_ok";
        } else {
            dst.status = DflySpanStatus::Unavailable;
            dst.reason = why;
        }
    };
    set_agg(r.head_step_sum, "draft_serial_heads", steps_ok, step_sum, no_draft_why);
    set_agg(r.head_copy_sum, "head_step_sum", copy_ok, copy_sum, no_draft_why);
    set_agg(r.head_qsa_sum, "head_step_sum", hqsa_ok, hqsa_sum, no_draft_why);
    set_agg(r.head_lm_sum, "head_step_sum", lm_ok, lm_sum, no_draft_why);

    r.head_inter_step_bubble_derived.nested = true;
    r.head_inter_step_bubble_derived.parent = "draft_serial_heads";
    if (r.draft_serial_heads.status == DflySpanStatus::Ok && r.head_step_sum.status == DflySpanStatus::Ok) {
        r.head_inter_step_bubble_derived.status = DflySpanStatus::Ok;
        r.head_inter_step_bubble_derived.ms = r.draft_serial_heads.ms - r.head_step_sum.ms;
    } else {
        r.head_inter_step_bubble_derived.status = DflySpanStatus::Unavailable;
        r.head_inter_step_bubble_derived.reason = "requires_heads_and_step_sum_ok";
    }

    r.head_other_derived.nested = true;
    r.head_other_derived.parent = "head_step_sum";
    if (r.head_step_sum.status == DflySpanStatus::Ok && r.head_copy_sum.status == DflySpanStatus::Ok &&
        r.head_qsa_sum.status == DflySpanStatus::Ok && r.head_lm_sum.status == DflySpanStatus::Ok) {
        r.head_other_derived.status = DflySpanStatus::Ok;
        r.head_other_derived.ms = r.head_step_sum.ms - r.head_copy_sum.ms - r.head_qsa_sum.ms - r.head_lm_sum.ms;
    } else {
        r.head_other_derived.status = DflySpanStatus::Unavailable;
        r.head_other_derived.reason = "requires_all_head_subspans_ok";
    }

    if (!has_prev || idx == 0 || records_[idx - 1].req_id != rec.req_id) {
        r.loop_gap.status = DflySpanStatus::Unavailable;
        r.loop_gap.reason = "first_window_of_request";
    } else {
        const size_t prev_idx = idx - 1;
        const DflyWindowRecord& prev = records_[prev_idx];
        int prev_end_slot = static_cast<int>(DflyEventSlot::kDraftEnd);
        if (prev.ev_state[static_cast<size_t>(DflyEventSlot::kDraftEnd)] != DflyEventState::Recorded) {
            if (prev.ev_state[static_cast<size_t>(DflyEventSlot::kCommitEnd)] == DflyEventState::Recorded) {
                prev_end_slot = static_cast<int>(DflyEventSlot::kCommitEnd);
            } else {
                prev_end_slot = static_cast<int>(DflyEventSlot::kTapCopyEnd);
            }
        }
        r.loop_gap = resolve_pair(prev_idx, prev_end_slot,
                                  idx, static_cast<int>(DflyEventSlot::kVerifyGraphStart),
                                  false, false, "", "prev_window_end_not_recorded");
        account(r.loop_gap);
    }

    return r;
}

std::string DflyDecodeTiming::format_window_json(const DflyWindowRecord& rec, const DflyResolvedWindow& res) {
    std::string out;
    out.reserve(2048);
    out += "DFLY2_TIMING_WIN {\"req_id\":";
    out += std::to_string(rec.req_id);
    out += ",\"win_id\":";
    out += std::to_string(rec.win_id);
    out += ",\"global_win_id\":";
    out += std::to_string(rec.global_win_id);
    out += ",\"mode\":\"";
    out += rec.is_batch ? "batch" : "solo";
    out += "\",\"first_window\":";
    out += rec.first_window_of_req ? "true" : "false";
    out += ",\"slot\":";
    out += std::to_string(rec.slot);
    out += ",\"n_segs\":";
    out += std::to_string(rec.n_segs);
    out += ",\"pos0\":";
    out += std::to_string(rec.pos0);
    out += ",\"rows\":";
    out += std::to_string(rec.rows);
    out += ",\"kept\":";
    out += std::to_string(rec.kept);
    out += ",\"draft_want\":";
    out += std::to_string(rec.draft_want);
    out += ",\"drafts_made\":";
    out += std::to_string(rec.drafts_made);
    out += ",\"draft_slots_run\":";
    out += std::to_string(rec.draft_slots_run);
    out += ",\"head_steps_run\":";
    out += std::to_string(rec.head_steps_run);
    out += ",\"tap_valid\":";
    out += rec.tap_valid ? "true" : "false";
    out += ",\"conf_clip\":";
    out += fmt_num(static_cast<double>(rec.conf_clip));
    if (rec.multi_slot_draft_substage_slot0_only) {
        out += ",\"multi_slot_draft_substage_slot0_only\":true";
    }

    out += ",\"verify_exec\":{\"mode\":\"";
    out += verify_exec_mode_name(rec.verify_exec.mode);
    out += "\",\"reason\":\"";
    out += json_escape(rec.verify_exec.reason);
    out += "\",\"ar_zero_doorbell\":";
    out += rec.verify_exec.ar_zero_doorbell ? "true" : "false";
    out += ",\"doorbell_fallback\":";
    out += rec.verify_exec.doorbell_fallback ? "true" : "false";
    out += ",\"pdl_used\":";
    out += rec.verify_exec.pdl_used ? "true" : "false";
    out += ",\"pdl_fallback\":";
    out += rec.verify_exec.pdl_fallback ? "true" : "false";
    out += ",\"post_sample_eager\":";
    out += rec.verify_exec.post_sample_eager ? "true" : "false";
    out += ",\"dm_on\":";
    out += rec.verify_exec.dm_on ? "true" : "false";
    out += ",\"commit_captured\":";
    out += rec.verify_exec.commit_captured ? "true" : "false";
    out += '}';

    out += ",\"draft_exec\":{\"mode\":\"";
    out += json_escape(rec.draft_exec_mode);
    out += "\",\"reason\":\"";
    out += json_escape(rec.draft_exec_reason);
    out += "\"}";

    out += ",\"host_ms\":{";
    out += "\"win_to_win\":";
    out += rec.has_win_to_win ? fmt_num(rec.host_win_to_win_ms) : "null";
    out += ",\"loop_gap\":";
    out += rec.has_loop_gap ? fmt_num(rec.host_loop_gap_ms) : "null";
    out += ",\"window_wall\":";
    out += fmt_num(rec.host_window_wall_ms);
    out += ",\"verify_total\":";
    out += fmt_num(rec.host_verify_total_ms);
    out += ",\"verify_capture\":";
    out += fmt_num(rec.verify_exec.capture_ms);
    out += ",\"verify_prep\":";
    out += fmt_num(rec.verify_exec.prep_ms);
    out += ",\"verify_launch\":";
    out += fmt_num(rec.verify_exec.launch_ms);
    out += ",\"verify_serve\":";
    out += fmt_num(rec.verify_exec.serve_ms);
    out += ",\"verify_sync\":";
    out += fmt_num(rec.verify_exec.sync_ms);
    out += ",\"verify_post_sample\":";
    out += fmt_num(rec.verify_exec.post_sample_ms);
    out += ",\"accept_gap\":";
    out += fmt_num(rec.host_accept_gap_ms);
    out += ",\"kept_total\":";
    out += fmt_num(rec.host_kept_total_ms);
    out += ",\"tap_copy_launch\":";
    out += fmt_num(rec.host_tap_copy_launch_ms);
    out += ",\"commit_launch\":";
    out += fmt_num(rec.host_commit_launch_ms);
    out += ",\"commit_sync\":";
    out += fmt_num(rec.host_commit_sync_ms);
    out += ",\"kept_to_draft_gap\":";
    out += fmt_num(rec.host_kept_to_draft_gap_ms);
    out += ",\"draft_total\":";
    out += fmt_num(rec.host_draft_total_ms);
    out += ",\"draft_commit_flush\":";
    out += fmt_num(rec.host_draft_commit_flush_ms);
    out += ",\"draft_kv_prep\":";
    out += fmt_num(rec.host_draft_kv_prep_ms);
    out += ",\"draft_trunk_launch\":";
    out += fmt_num(rec.host_draft_trunk_launch_ms);
    out += ",\"draft_heads_total\":";
    out += fmt_num(rec.host_draft_heads_total_ms);
    out += ",\"draft_heads_launch\":";
    out += fmt_num(rec.host_draft_heads_launch_ms);
    out += ",\"draft_heads_conf_sync\":";
    out += fmt_num(rec.host_draft_heads_conf_sync_ms);
    out += ",\"draft_heads_head_sync\":";
    out += fmt_num(rec.host_draft_heads_head_sync_ms);
    out += ",\"draft_commit_settle\":";
    out += fmt_num(rec.host_draft_commit_settle_ms);
    out += ",\"draft_head_sync_count\":";
    out += std::to_string(rec.host_draft_head_sync_count);
    out += ",\"draft_conf_sync_count\":";
    out += std::to_string(rec.host_draft_conf_sync_count);
    out += '}';

    out += ",\"gpu_ms\":{";
    append_span_json(out, "verify_graph", res.verify_graph, false);
    append_span_json(out, "verify_post_sample", res.verify_post_sample, true);
    append_span_json(out, "tap_copy", res.tap_copy, true);
    append_span_json(out, "accept_commit", res.accept_commit, true);
    append_span_json(out, "verify_to_draft_gap", res.verify_to_draft_gap, true);
    append_span_json(out, "draft_total", res.draft_total, true);
    append_span_json(out, "draft_prep", res.draft_prep, true);
    append_span_json(out, "draft_copy_mask", res.draft_copy_mask, true);
    append_span_json(out, "draft_copy_pos", res.draft_copy_pos, true);
    append_span_json(out, "draft_trunk", res.draft_trunk, true);
    append_span_json(out, "draft_trunk_qsa_sum", res.draft_trunk_qsa_sum, true);
    append_span_json(out, "draft_trunk_non_qsa_derived", res.draft_trunk_non_qsa_derived, true);
    append_span_json(out, "draft_hc_kv_prep", res.draft_hc_kv_prep, true);
    append_span_json(out, "draft_serial_heads", res.draft_serial_heads, true);
    append_span_json(out, "head_step_sum", res.head_step_sum, true);
    append_span_json(out, "head_inter_step_bubble_derived", res.head_inter_step_bubble_derived, true);
    append_span_json(out, "head_copy_sum", res.head_copy_sum, true);
    append_span_json(out, "head_qsa_sum", res.head_qsa_sum, true);
    append_span_json(out, "head_lm_sum", res.head_lm_sum, true);
    append_span_json(out, "head_other_derived", res.head_other_derived, true);
    append_span_json(out, "loop_gap", res.loop_gap, true);
    out += '}';

    out += ",\"event_errors\":";
    out += std::to_string(res.event_errors);
    out += ",\"capture_skipped\":";
    out += std::to_string(res.capture_skipped);
    out += '}';
    return out;
}

std::string DflyDecodeTiming::format_summary_json(uint64_t req_id, const char* trigger,
                                                  const std::vector<DflyWindowRecord>& recs,
                                                  const std::vector<DflyResolvedWindow>& resolved,
                                                  size_t count, size_t overflow, int sync_errors,
                                                  int init_event_errors) {
    size_t steady_n = 0;
    size_t graph_replay_n = 0;
    size_t graph_capture_n = 0;
    size_t graph_update_n = 0;
    size_t eager_fallback_n = 0;
    size_t doorbell_fallback_n = 0;
    size_t ar_zero_doorbell_n = 0;
    size_t post_sample_eager_n = 0;
    int64_t total_rows = 0, total_kept = 0, total_drafts = 0;
    int total_event_errors = 0, total_capture_skipped = 0;

    std::vector<double> h_w2w, h_wall, h_loop_gap, h_ver, h_ver_sync, h_ver_serve, h_acc_gap;
    std::vector<double> h_kept, h_commit_sync, h_draft, h_draft_kv, h_draft_trunk, h_draft_heads, h_head_sync;
    std::vector<double> g_ver, g_tap, g_commit, g_v2d, g_draft, g_prep, g_trunk, g_trunk_qsa;
    std::vector<double> g_hc_kv, g_heads, g_head_sum, g_head_bubble, g_head_qsa, g_head_lm, g_head_copy, g_loop_gap;

    for (size_t i = 0; i < count; ++i) {
        const DflyWindowRecord& rec = recs[i];
        const DflyResolvedWindow& res = resolved[i];
        total_rows += rec.rows;
        total_kept += rec.kept;
        total_drafts += rec.drafts_made;
        total_event_errors += res.event_errors;
        total_capture_skipped += res.capture_skipped;

        switch (rec.verify_exec.mode) {
            case VerifyExecInfo::Mode::SoloGraphReplay:
            case VerifyExecInfo::Mode::BatchGraphReplay: ++graph_replay_n; break;
            case VerifyExecInfo::Mode::SoloGraphCaptureThenReplay:
            case VerifyExecInfo::Mode::BatchGraphCaptureThenReplay: ++graph_capture_n; break;
            case VerifyExecInfo::Mode::SoloGraphUpdateThenReplay: ++graph_update_n; break;
            case VerifyExecInfo::Mode::EagerFallback: ++eager_fallback_n; break;
            default: break;
        }
        if (rec.verify_exec.doorbell_fallback) ++doorbell_fallback_n;
        if (rec.verify_exec.ar_zero_doorbell) ++ar_zero_doorbell_n;
        if (rec.verify_exec.post_sample_eager) ++post_sample_eager_n;

        if (!is_steady_window(rec)) continue;
        ++steady_n;
        if (rec.has_win_to_win) h_w2w.push_back(rec.host_win_to_win_ms);
        h_wall.push_back(rec.host_window_wall_ms);
        if (rec.has_loop_gap) h_loop_gap.push_back(rec.host_loop_gap_ms);
        h_ver.push_back(rec.host_verify_total_ms);
        h_ver_sync.push_back(rec.verify_exec.sync_ms);
        h_ver_serve.push_back(rec.verify_exec.serve_ms);
        h_acc_gap.push_back(rec.host_accept_gap_ms);
        h_kept.push_back(rec.host_kept_total_ms);
        h_commit_sync.push_back(rec.host_commit_sync_ms);
        h_draft.push_back(rec.host_draft_total_ms);
        h_draft_kv.push_back(rec.host_draft_kv_prep_ms);
        h_draft_trunk.push_back(rec.host_draft_trunk_launch_ms);
        h_draft_heads.push_back(rec.host_draft_heads_total_ms);
        h_head_sync.push_back(rec.host_draft_heads_head_sync_ms + rec.host_draft_heads_conf_sync_ms);

        if (res.verify_graph.status == DflySpanStatus::Ok) g_ver.push_back(res.verify_graph.ms);
        if (res.tap_copy.status == DflySpanStatus::Ok) g_tap.push_back(res.tap_copy.ms);
        if (res.accept_commit.status == DflySpanStatus::Ok) g_commit.push_back(res.accept_commit.ms);
        if (res.verify_to_draft_gap.status == DflySpanStatus::Ok) g_v2d.push_back(res.verify_to_draft_gap.ms);
        if (res.draft_total.status == DflySpanStatus::Ok) g_draft.push_back(res.draft_total.ms);
        if (res.draft_prep.status == DflySpanStatus::Ok) g_prep.push_back(res.draft_prep.ms);
        if (res.draft_trunk.status == DflySpanStatus::Ok) g_trunk.push_back(res.draft_trunk.ms);
        if (res.draft_trunk_qsa_sum.status == DflySpanStatus::Ok) g_trunk_qsa.push_back(res.draft_trunk_qsa_sum.ms);
        if (res.draft_hc_kv_prep.status == DflySpanStatus::Ok) g_hc_kv.push_back(res.draft_hc_kv_prep.ms);
        if (res.draft_serial_heads.status == DflySpanStatus::Ok) g_heads.push_back(res.draft_serial_heads.ms);
        if (res.head_step_sum.status == DflySpanStatus::Ok) g_head_sum.push_back(res.head_step_sum.ms);
        if (res.head_inter_step_bubble_derived.status == DflySpanStatus::Ok) g_head_bubble.push_back(res.head_inter_step_bubble_derived.ms);
        if (res.head_qsa_sum.status == DflySpanStatus::Ok) g_head_qsa.push_back(res.head_qsa_sum.ms);
        if (res.head_lm_sum.status == DflySpanStatus::Ok) g_head_lm.push_back(res.head_lm_sum.ms);
        if (res.head_copy_sum.status == DflySpanStatus::Ok) g_head_copy.push_back(res.head_copy_sum.ms);
        if (res.loop_gap.status == DflySpanStatus::Ok) g_loop_gap.push_back(res.loop_gap.ms);
    }

    std::string out;
    out.reserve(2048);
    out += "DFLY2_TIMING_SUMMARY {\"req_id\":";
    out += std::to_string(req_id);
    out += ",\"trigger\":\"";
    out += json_escape(trigger != nullptr ? trigger : "unknown");
    out += "\",\"windows_recorded\":";
    out += std::to_string(count);
    out += ",\"windows_steady\":";
    out += std::to_string(steady_n);
    out += ",\"windows_overflow\":";
    out += std::to_string(overflow);
    out += ",\"totals\":{\"rows\":";
    out += std::to_string(total_rows);
    out += ",\"kept\":";
    out += std::to_string(total_kept);
    out += ",\"drafts_made\":";
    out += std::to_string(total_drafts);
    out += "},\"verify_paths\":{\"graph_replay\":";
    out += std::to_string(graph_replay_n);
    out += ",\"graph_capture\":";
    out += std::to_string(graph_capture_n);
    out += ",\"graph_update\":";
    out += std::to_string(graph_update_n);
    out += ",\"eager_fallback\":";
    out += std::to_string(eager_fallback_n);
    out += ",\"ar_zero_doorbell\":";
    out += std::to_string(ar_zero_doorbell_n);
    out += ",\"doorbell_fallback\":";
    out += std::to_string(doorbell_fallback_n);
    out += ",\"post_sample_eager\":";
    out += std::to_string(post_sample_eager_n);
    out += "},\"errors\":{\"init_event_errors\":";
    out += std::to_string(init_event_errors);
    out += ",\"event_errors\":";
    out += std::to_string(total_event_errors);
    out += ",\"capture_skipped\":";
    out += std::to_string(total_capture_skipped);
    out += ",\"sync_errors\":";
    out += std::to_string(sync_errors);
    out += "},\"steady_host_ms\":{";
    append_stat_json(out, "win_to_win", h_w2w, false);
    append_stat_json(out, "window_wall", h_wall, true);
    append_stat_json(out, "loop_gap", h_loop_gap, true);
    append_stat_json(out, "verify_total", h_ver, true);
    append_stat_json(out, "verify_sync", h_ver_sync, true);
    append_stat_json(out, "verify_serve", h_ver_serve, true);
    append_stat_json(out, "accept_gap", h_acc_gap, true);
    append_stat_json(out, "kept_total", h_kept, true);
    append_stat_json(out, "commit_sync", h_commit_sync, true);
    append_stat_json(out, "draft_total", h_draft, true);
    append_stat_json(out, "draft_kv_prep", h_draft_kv, true);
    append_stat_json(out, "draft_trunk_launch", h_draft_trunk, true);
    append_stat_json(out, "draft_heads_total", h_draft_heads, true);
    append_stat_json(out, "draft_heads_sync", h_head_sync, true);
    out += "},\"steady_gpu_ms\":{";
    append_stat_json(out, "verify_graph", g_ver, false);
    append_stat_json(out, "tap_copy", g_tap, true);
    append_stat_json(out, "accept_commit", g_commit, true);
    append_stat_json(out, "verify_to_draft_gap", g_v2d, true);
    append_stat_json(out, "draft_total", g_draft, true);
    append_stat_json(out, "draft_prep", g_prep, true);
    append_stat_json(out, "draft_trunk", g_trunk, true);
    append_stat_json(out, "draft_trunk_qsa_sum", g_trunk_qsa, true);
    append_stat_json(out, "draft_hc_kv_prep", g_hc_kv, true);
    append_stat_json(out, "draft_serial_heads", g_heads, true);
    append_stat_json(out, "head_step_sum", g_head_sum, true);
    append_stat_json(out, "head_inter_step_bubble_derived", g_head_bubble, true);
    append_stat_json(out, "head_qsa_sum", g_head_qsa, true);
    append_stat_json(out, "head_lm_sum", g_head_lm, true);
    append_stat_json(out, "head_copy_sum", g_head_copy, true);
    append_stat_json(out, "loop_gap", g_loop_gap, true);
    out += "}}";
    return out;
}

DflyFlushStats DflyDecodeTiming::flush(const char* trigger, const std::vector<void*>& streams_to_sync) {
    DflyFlushStats stats{};
    if (!enabled_) return stats;
    if (window_open_) finish_window();
    if (count_ == 0 && overflow_count_ == 0) return stats;

    stats.req_id = current_req_id_;
    stats.windows_recorded = count_;
    stats.windows_overflow = overflow_count_;

    // Deferred synchronization ONLY here, after the measured turn has finished.
    if (ops_.sync_stream) {
        std::vector<void*> uniq;
        uniq.reserve(streams_to_sync.size());
        for (void* s : streams_to_sync) {
            if (s == nullptr) continue;
            if (std::find(uniq.begin(), uniq.end(), s) == uniq.end()) uniq.push_back(s);
        }
        for (void* s : uniq) {
            if (ops_.sync_stream(s) != 0) ++stats.sync_errors;
        }
    }

    std::vector<DflyResolvedWindow> resolved(count_);
    for (size_t i = 0; i < count_; ++i) {
        resolved[i] = resolve_window(i, i > 0);
        stats.event_errors += resolved[i].event_errors;
        stats.capture_skipped += resolved[i].capture_skipped;
        if (is_steady_window(records_[i])) ++stats.windows_steady;
        if (emit_per_window_) {
            std::string line = format_window_json(records_[i], resolved[i]);
            if (ops_.log_line) ops_.log_line(line);
            stats.emitted_lines.push_back(std::move(line));
        }
    }

    std::string summary = format_summary_json(current_req_id_, trigger, records_, resolved,
                                              count_, overflow_count_, stats.sync_errors, init_event_errors_);
    if (ops_.log_line) ops_.log_line(summary);
    stats.emitted_lines.push_back(std::move(summary));

    // Reuse preallocated event pool for next turn with zero reallocations.
    count_ = 0;
    overflow_count_ = 0;
    window_open_ = false;
    current_overflow_ = false;
    has_prev_in_req_ = false;
    prev_win_start_ns_ = 0;
    prev_win_end_ns_ = 0;
    return stats;
}

}  // namespace basalt::models::qwen4exp
