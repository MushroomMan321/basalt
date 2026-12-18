// tests/models/qwen4exp/dfly2_timing_test.cpp - Host-only unit tests for default-off DFly2-QSA decode timing.
#include "basalt/models/qwen4exp/decode/dfly2_timing.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace basalt::models::qwen4exp;

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_failures;
    }
}

bool near(double a, double b, double eps = 1e-3) {
    return std::fabs(a - b) <= eps;
}

struct MockCuda {
    int next_id = 1;
    int create_calls = 0;
    int destroy_calls = 0;
    int record_calls = 0;
    int sync_calls = 0;
    int elapsed_calls = 0;
    int64_t clock_ns = 1'000'000'000;
    bool capturing_stream = false;
    int fail_create_at = -1;
    int fail_record_at = -1;
    int fail_elapsed_at = -1;
    int fail_sync_rc = 0;
    std::map<void*, double> ev_time_ms;
    std::vector<std::string> logs;

    DflyTimingOps ops() {
        DflyTimingOps o{};
        o.create_event = [this](void** out) -> int {
            ++create_calls;
            if (fail_create_at == create_calls) {
                *out = nullptr;
                return 2;
            }
            *out = reinterpret_cast<void*>(static_cast<uintptr_t>(next_id++));
            return 0;
        };
        o.destroy_event = [this](void* ev) {
            if (ev != nullptr) ++destroy_calls;
        };
        o.is_capturing = [this](void*) -> bool {
            return capturing_stream;
        };
        o.record_event = [this](void* ev, void*) -> int {
            ++record_calls;
            if (fail_record_at == record_calls) return 700;
            ev_time_ms[ev] = static_cast<double>(clock_ns) * 1e-6;
            return 0;
        };
        o.sync_stream = [this](void*) -> int {
            ++sync_calls;
            return fail_sync_rc;
        };
        o.elapsed_ms = [this](float* ms_out, void* a, void* b) -> int {
            ++elapsed_calls;
            if (fail_elapsed_at == elapsed_calls) return 600;
            const auto ia = ev_time_ms.find(a);
            const auto ib = ev_time_ms.find(b);
            if (ia == ev_time_ms.end() || ib == ev_time_ms.end()) return 400;
            *ms_out = static_cast<float>(ib->second - ia->second);
            return 0;
        };
        o.mono_ns = [this]() -> int64_t {
            return clock_ns;
        };
        o.log_line = [this](const std::string& line) {
            logs.push_back(line);
        };
        return o;
    }

    void advance_ms(double ms) {
        clock_ns += static_cast<int64_t>(std::llround(ms * 1e6));
    }
};

void test_default_off() {
    DflyDecodeTiming t;
    expect(!t.enabled(), "default-off: disabled before init");
    expect(t.current() == nullptr, "default-off: current is null");
    t.begin_request(1);
    t.begin_window(false, 0, 1, 100, 8, 0.0f);
    t.record_event(DflyEventSlot::kVerifyGraphStart, reinterpret_cast<void*>(0x1));
    t.end_verify(VerifyExecInfo{});
    t.finish_window();
    const DflyFlushStats st = t.flush("turn_done", {reinterpret_cast<void*>(0x1)});
    expect(st.windows_recorded == 0 && st.emitted_lines.empty(), "default-off: flush emits nothing");
}

void test_full_window_and_deferred_readback() {
    MockCuda mc;
    DflyDecodeTiming t;
    expect(t.init(4, true, mc.ops()), "init succeeds");
    expect(mc.create_calls == 4 * kDflyEventsPerWindow, "preallocates exact cap * 79 events");
    expect(t.init_event_errors() == 0, "zero init event errors");

    void* s_ver = reinterpret_cast<void*>(0x10);
    void* s_com = reinterpret_cast<void*>(0x20);
    void* s_dft = reinterpret_cast<void*>(0x30);

    t.begin_request(7);
    for (int w = 0; w < 2; ++w) {
        if (w == 1) mc.advance_ms(0.5);   // loop gap = 0.5 ms
        t.begin_window(false, 0, 1, 8192 + w * 4, 8, 0.0f);

        t.record_event(DflyEventSlot::kVerifyGraphStart, s_ver);
        mc.advance_ms(6.0);
        t.record_event(DflyEventSlot::kVerifyGraphEnd, s_ver);

        VerifyExecInfo vi{};
        vi.mode = (w == 0) ? VerifyExecInfo::Mode::SoloGraphCaptureThenReplay
                           : VerifyExecInfo::Mode::SoloGraphReplay;
        vi.ar_zero_doorbell = true;
        vi.pdl_used = true;
        vi.rows = 8;
        vi.segs = 1;
        vi.sync_ms = 5.5;
        vi.reason = (w == 0) ? "solo_cold_capture_first_use" : "solo_graph_replay_zero_doorbell_ar";
        t.end_verify(vi);

        mc.advance_ms(0.2);   // accept gap
        t.begin_kept(4);
        t.record_event(DflyEventSlot::kTapCopyStart, s_ver);
        mc.advance_ms(0.1);
        t.record_event(DflyEventSlot::kTapCopyEnd, s_ver);
        t.end_kept(true, true);

        mc.advance_ms(0.1);   // kept-to-draft gap
        t.begin_draft(7, 1);
        // Async commit overlaps draft on s_com
        t.record_event(DflyEventSlot::kCommitStart, s_com);
        t.record_event(DflyEventSlot::kDraftStart, s_dft);
        t.record_event(DflyEventSlot::kDraftMaskCopyStart, s_dft);
        mc.advance_ms(0.1);
        t.record_event(DflyEventSlot::kDraftMaskCopyEnd, s_dft);
        t.record_event(DflyEventSlot::kDraftPosCopyStart, s_dft);
        mc.advance_ms(0.05);
        t.record_event(DflyEventSlot::kDraftPosCopyEnd, s_dft);
        t.record_event(DflyEventSlot::kDraftPrepEnd, s_dft);
        t.record_event(DflyEventSlot::kCommitEnd, s_com);

        t.record_event(DflyEventSlot::kDraftTrunkStart, s_dft);
        for (int l = 0; l < kDflyTimingTrunkLayers; ++l) {
            mc.advance_ms(0.2);
            t.record_event_index(dfly_trunk_qsa_start_slot(l), s_dft);
            mc.advance_ms(0.5);
            t.record_event_index(dfly_trunk_qsa_end_slot(l), s_dft);
        }
        mc.advance_ms(0.3);
        t.record_event(DflyEventSlot::kDraftTrunkEnd, s_dft);

        t.record_event(DflyEventSlot::kDraftHcKvPrepStart, s_dft);
        mc.advance_ms(0.4);
        t.record_event(DflyEventSlot::kDraftHcKvPrepEnd, s_dft);

        t.record_event(DflyEventSlot::kDraftHeadsStart, s_dft);
        if (auto* cur = t.current()) cur->head_steps_run = 7;
        for (int j = 0; j < 7; ++j) {
            t.record_event_index(dfly_head_step_start_slot(j), s_dft);
            t.record_event_index(dfly_head_copy_start_slot(j), s_dft);
            mc.advance_ms(0.05);
            t.record_event_index(dfly_head_copy_end_slot(j), s_dft);
            mc.advance_ms(0.15);
            t.record_event_index(dfly_head_qsa_start_slot(j), s_dft);
            mc.advance_ms(0.60);
            t.record_event_index(dfly_head_qsa_end_slot(j), s_dft);
            mc.advance_ms(0.10);
            t.record_event_index(dfly_head_lm_start_slot(j), s_dft);
            mc.advance_ms(0.80);
            t.record_event_index(dfly_head_step_end_slot(j), s_dft);
            if (j + 1 < 7) mc.advance_ms(0.30);   // simulated host sync bubble between serial steps
        }
        t.record_event(DflyEventSlot::kDraftHeadsEnd, s_dft);
        t.record_event(DflyEventSlot::kDraftEnd, s_dft);
        t.end_draft(7, true, true, "eager_ungraphed", "dfly2_qsa_runner_eager_serial_head_sync");
        t.finish_window();
    }

    // Zero syncs or elapsed queries during measured windows!
    expect(mc.sync_calls == 0, "deferred readback: zero stream syncs during windows");
    expect(mc.elapsed_calls == 0, "deferred readback: zero elapsed queries during windows");

    // Check resolved math before flush clears count
    const DflyResolvedWindow r1 = t.resolve_window(1, true);
    expect(r1.event_errors == 0 && r1.capture_skipped == 0, "window 1: zero errors");
    expect(near(r1.verify_graph.ms, 6.0), "verify_graph == 6.0 ms");
    expect(r1.verify_post_sample.status == DflySpanStatus::Unavailable, "greedy post_sample unavailable");
    expect(r1.accept_commit.overlap, "solo async commit tagged overlap=true");
    expect(near(r1.draft_trunk_qsa_sum.ms, 2.5), "5 trunk QSA layers sum == 2.5 ms");
    expect(near(r1.draft_trunk_non_qsa_derived.ms, 1.3), "trunk non-QSA derived == 1.3 ms");
    expect(near(r1.head_step_sum.ms, 7.0 * 1.70), "7 head steps sum == 11.9 ms");
    expect(near(r1.head_inter_step_bubble_derived.ms, 6.0 * 0.30), "inter-step bubble == 1.8 ms");
    expect(near(r1.head_qsa_sum.ms, 7.0 * 0.60), "head QSA sum == 4.2 ms");
    expect(near(r1.head_lm_sum.ms, 7.0 * 0.80), "head LM sum == 5.6 ms");
    expect(near(r1.loop_gap.ms, 0.5), "loop gap == 0.5 ms");

    const DflyFlushStats fs = t.flush("turn_done", {s_ver, s_com, s_dft, s_ver});
    expect(mc.sync_calls == 3, "flush deduplicates streams and syncs each once");
    expect(fs.windows_recorded == 2, "flush recorded 2 windows");
    expect(fs.windows_steady == 1, "flush excludes first/cold window from steady count");
    expect(fs.emitted_lines.size() == 3, "2 window lines + 1 summary line");
    expect(fs.emitted_lines[0].find("DFLY2_TIMING_WIN ") == 0, "window 0 JSONL prefix");
    expect(fs.emitted_lines[1].find("\"solo_graph_replay_zero_doorbell_ar\"") != std::string::npos,
           "verify replay reason present");
    expect(fs.emitted_lines[2].find("DFLY2_TIMING_SUMMARY ") == 0, "summary JSON prefix");
    expect(t.recorded_windows() == 0, "flush resets cursor for pool reuse");

    // Reuse pool for req_id=8 without allocating any new events
    const int creates_before = mc.create_calls;
    t.begin_request(8);
    t.begin_window(false, 0, 1, 0, 1, 0.0f);
    t.finish_window();
    expect(mc.create_calls == creates_before, "pool reuse allocates zero new events");
    t.release();
    expect(mc.destroy_calls == mc.create_calls, "release destroys every created event");
}

void test_capture_skip_errors_overlap_and_overflow() {
    MockCuda mc;
    mc.fail_create_at = 1;       // first event creation fails
    mc.fail_record_at = 2;       // second record call fails
    mc.fail_elapsed_at = 1;      // first elapsed call fails
    DflyDecodeTiming t;
    expect(t.init(2, true, mc.ops()), "init tolerates event creation error");
    expect(t.init_event_errors() == 1, "init_event_errors counted");

    void* s_ver = reinterpret_cast<void*>(0x10);
    void* s_dft = reinterpret_cast<void*>(0x30);

    t.begin_request(11);
    // Window 0: slot 0 missing alloc; capture active for tap copy; record error on verify end
    t.begin_window(false, 0, 1, 10, 8, 0.5f);
    t.record_event(DflyEventSlot::kVerifyGraphStart, s_ver);   // AllocMissing
    t.record_event(DflyEventSlot::kVerifyGraphEnd, s_ver);     // record call #1 ok
    t.record_event(DflyEventSlot::kCommitStart, s_ver);        // record call #2 FAILS (700)
    mc.capturing_stream = true;
    t.record_event(DflyEventSlot::kTapCopyStart, s_ver);       // CaptureSkipped (record_event NOT called)
    t.record_event(DflyEventSlot::kTapCopyEnd, s_ver);         // CaptureSkipped
    mc.capturing_stream = false;
    t.end_draft(0, false, false, "skipped", "tap_invalid_or_pos0");
    t.finish_window();

    // Window 1: valid events + negative cross-stream overlap
    t.begin_window(false, 0, 1, 18, 8, 0.5f);
    t.record_event(DflyEventSlot::kVerifyGraphStart, s_ver);
    mc.advance_ms(2.0);
    t.record_event(DflyEventSlot::kVerifyGraphEnd, s_ver);
    // Deliberately move clock backwards to test negative cross-stream overlap detection
    t.record_event(DflyEventSlot::kTapCopyStart, s_ver);
    mc.advance_ms(1.0);
    t.record_event(DflyEventSlot::kTapCopyEnd, s_ver);
    mc.advance_ms(-0.4);
    t.record_event(DflyEventSlot::kDraftStart, s_dft);
    mc.advance_ms(1.0);
    t.record_event(DflyEventSlot::kDraftEnd, s_dft);
    t.end_draft(2, true, true, "eager_ungraphed", "dfly2_qsa_runner_eager_serial_head_sync");
    t.finish_window();

    // Windows 2 & 3: overflow past cap=2 (must not crash or allocate)
    t.begin_window(false, 0, 1, 26, 8, 0.5f);
    t.finish_window();
    t.begin_window(false, 0, 1, 34, 8, 0.5f);
    t.finish_window();

    const DflyResolvedWindow r0 = t.resolve_window(0, false);
    expect(r0.verify_graph.status == DflySpanStatus::EventRecordError, "alloc missing -> EventRecordError");
    expect(r0.tap_copy.status == DflySpanStatus::CaptureSkipped, "capture active -> CaptureSkipped");
    expect(r0.accept_commit.status == DflySpanStatus::EventRecordError && r0.accept_commit.cuda_err == 700,
           "record failure -> EventRecordError with cuda_err=700");
    expect(r0.draft_total.status == DflySpanStatus::Unavailable, "skipped draft -> Unavailable");

    const DflyResolvedWindow r1 = t.resolve_window(1, true);
    expect(r1.verify_graph.status == DflySpanStatus::EventElapsedError && r1.verify_graph.cuda_err == 600,
           "elapsed failure -> EventElapsedError with cuda_err=600");
    expect(r1.verify_to_draft_gap.status == DflySpanStatus::Ok && r1.verify_to_draft_gap.overlap &&
               r1.verify_to_draft_gap.ms < 0.0,
           "negative cross-stream delta marked overlap=true");

    const DflyFlushStats fs = t.flush("exit", {s_ver, s_dft});
    expect(fs.windows_recorded == 2, "only cap=2 windows recorded");
    expect(fs.windows_overflow == 2, "2 overflow windows explicitly counted");
    expect(fs.event_errors > 0 && fs.capture_skipped > 0, "errors and capture_skipped aggregated");
    expect(fs.emitted_lines.back().find("\"windows_overflow\":2") != std::string::npos,
           "summary reports windows_overflow=2");
    t.release();
}

}  // namespace

int main() {
    test_default_off();
    test_full_window_and_deferred_readback();
    test_capture_skip_errors_overlap_and_overflow();
    if (g_failures != 0) {
        std::printf("dfly2_timing_test: %d failures\n", g_failures);
        return 1;
    }
    std::printf("dfly2_timing_test: PASS\n");
    return 0;
}
