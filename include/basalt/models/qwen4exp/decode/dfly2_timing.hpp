// include/basalt/models/qwen4exp/decode/dfly2_timing.hpp - Default-off per-window DFly2-QSA decode timing.
//
// Preallocates CUDA event pools on initialization only when --exp dfly2_decode_timing=1 is active.
// During measured decode turns: zero extra synchronization, zero heap allocation, capture-safe event recording
// on actual streams, and monotonic host timers. Deferred event readback runs after the measured turn completes.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

inline constexpr int kDflyTimingTrunkLayers = 5;
inline constexpr int kDflyTimingMaxHeads = 7;
inline constexpr int kDflyTimingDefaultCap = 256;
inline constexpr int kDflyTimingMaxCap = 4096;

/// Ground-truth verify execution path & fallback metadata recorded on every Verifier window.
struct VerifyExecInfo {
    enum class Mode : uint8_t {
        Unknown = 0,
        SoloGraphReplay,
        SoloGraphCaptureThenReplay,
        SoloGraphUpdateThenReplay,
        BatchGraphReplay,
        BatchGraphCaptureThenReplay,
        EagerFallback
    };

    Mode mode = Mode::Unknown;
    bool ar_zero_doorbell = false;
    bool doorbell_fallback = false;
    bool pdl_used = false;
    bool pdl_fallback = false;
    bool post_sample_eager = false;
    bool dm_on = false;
    bool commit_captured = false;
    int rows = 0;
    int segs = 1;
    double capture_ms = 0.0;
    double prep_ms = 0.0;
    double launch_ms = 0.0;
    double serve_ms = 0.0;
    double sync_ms = 0.0;
    double post_sample_ms = 0.0;
    const char* reason = "unknown";
};

const char* verify_exec_mode_name(VerifyExecInfo::Mode m);

/// Preallocated event indices within one measured window slot.
enum class DflyEventSlot : int {
    kVerifyGraphStart = 0,
    kVerifyGraphEnd = 1,
    kVerifyPostSampleEnd = 2,
    kTapCopyStart = 3,
    kTapCopyEnd = 4,
    kCommitStart = 5,
    kCommitEnd = 6,
    kDraftStart = 7,
    kDraftMaskCopyStart = 8,
    kDraftMaskCopyEnd = 9,
    kDraftPosCopyStart = 10,
    kDraftPosCopyEnd = 11,
    kDraftPrepEnd = 12,
    kDraftTrunkStart = 13,
    kDraftTrunkEnd = 14,
    kDraftHcKvPrepStart = 15,
    kDraftHcKvPrepEnd = 16,
    kDraftHeadsStart = 17,
    kDraftHeadsEnd = 18,
    kDraftEnd = 19,
    kTrunkQsaBase = 20,      // 5 layers * 2 (start, end) = [20..29]
    kHeadStepBase = 30,      // 7 steps * 7 events = [30..78]
    kSlotsPerWindow = 79
};

inline constexpr int kDflyEventsPerWindow = static_cast<int>(DflyEventSlot::kSlotsPerWindow);

inline constexpr int dfly_trunk_qsa_start_slot(int layer) {
    return static_cast<int>(DflyEventSlot::kTrunkQsaBase) + layer * 2;
}
inline constexpr int dfly_trunk_qsa_end_slot(int layer) {
    return static_cast<int>(DflyEventSlot::kTrunkQsaBase) + layer * 2 + 1;
}
inline constexpr int dfly_head_step_start_slot(int j) {
    return static_cast<int>(DflyEventSlot::kHeadStepBase) + j * 7 + 0;
}
inline constexpr int dfly_head_copy_start_slot(int j) {
    return static_cast<int>(DflyEventSlot::kHeadStepBase) + j * 7 + 1;
}
inline constexpr int dfly_head_copy_end_slot(int j) {
    return static_cast<int>(DflyEventSlot::kHeadStepBase) + j * 7 + 2;
}
inline constexpr int dfly_head_qsa_start_slot(int j) {
    return static_cast<int>(DflyEventSlot::kHeadStepBase) + j * 7 + 3;
}
inline constexpr int dfly_head_qsa_end_slot(int j) {
    return static_cast<int>(DflyEventSlot::kHeadStepBase) + j * 7 + 4;
}
inline constexpr int dfly_head_lm_start_slot(int j) {
    return static_cast<int>(DflyEventSlot::kHeadStepBase) + j * 7 + 5;
}
inline constexpr int dfly_head_step_end_slot(int j) {
    return static_cast<int>(DflyEventSlot::kHeadStepBase) + j * 7 + 6;
}

enum class DflyEventState : uint8_t {
    NotRecorded = 0,
    Recorded,
    RecordError,
    CaptureSkipped,
    AllocMissing
};

enum class DflySpanStatus : uint8_t {
    Ok = 0,
    Unavailable,
    CaptureSkipped,
    EventRecordError,
    EventElapsedError,
    PoolExhausted
};

const char* dfly_span_status_name(DflySpanStatus s);

struct DflyTimedSpan {
    DflySpanStatus status = DflySpanStatus::Unavailable;
    double ms = 0.0;
    bool nested = false;
    bool overlap = false;
    const char* parent = "";
    const char* reason = "";
    int cuda_err = 0;
};

/// Injectable ops table so the timing pool, capture-skip guard, error paths, overlap tagging,
/// and deferred JSON/summary formatter can be exhaustively host-tested without a GPU.
struct DflyTimingOps {
    std::function<int(void** ev_out)> create_event;
    std::function<void(void* ev)> destroy_event;
    std::function<bool(void* stream)> is_capturing;
    std::function<int(void* ev, void* stream)> record_event;
    std::function<int(void* stream)> sync_stream;
    std::function<int(float* ms_out, void* start_ev, void* end_ev)> elapsed_ms;
    std::function<int64_t()> mono_ns;
    std::function<void(const std::string& line)> log_line;
};

/// Production CUDA ops implementation (defined in dfly2_timing_cuda.cpp).
DflyTimingOps make_cuda_dfly_timing_ops(int device);

/// Default monotonic host clock (std::chrono::steady_clock, nanoseconds).
int64_t dfly_monotonic_ns();

/// Per-window captured host + metadata record (paired with one preallocated GPU event row).
struct DflyWindowRecord {
    uint64_t req_id = 0;
    uint64_t win_id = 0;
    uint64_t global_win_id = 0;
    bool is_batch = false;
    bool first_window_of_req = false;
    bool pool_overflow = false;
    int slot = -1;
    int n_segs = 1;
    int64_t pos0 = 0;
    int rows = 0;
    int kept = 0;
    int draft_want = 0;
    int drafts_made = 0;
    int draft_slots_run = 0;
    int head_steps_run = 0;
    bool tap_valid = false;
    bool draft_ran = false;
    bool commit_ran = false;
    bool commit_async_overlaps_draft = false;
    bool multi_slot_draft_substage_slot0_only = false;
    float conf_clip = 0.0f;

    VerifyExecInfo verify_exec{};
    const char* draft_exec_mode = "skipped";
    const char* draft_exec_reason = "window_did_not_draft";

    // Monotonic host timestamps (ns)
    int64_t t_win_start_ns = 0;
    int64_t t_verify_end_ns = 0;
    int64_t t_kept_start_ns = 0;
    int64_t t_kept_end_ns = 0;
    int64_t t_draft_start_ns = 0;
    int64_t t_win_end_ns = 0;

    // Monotonic host durations (ms)
    bool has_loop_gap = false;
    double host_loop_gap_ms = 0.0;
    bool has_win_to_win = false;
    double host_win_to_win_ms = 0.0;
    double host_window_wall_ms = 0.0;

    double host_verify_total_ms = 0.0;
    double host_accept_gap_ms = 0.0;
    double host_kept_total_ms = 0.0;
    double host_tap_copy_launch_ms = 0.0;
    double host_commit_launch_ms = 0.0;
    double host_commit_sync_ms = 0.0;
    double host_kept_to_draft_gap_ms = 0.0;
    double host_draft_total_ms = 0.0;
    double host_draft_commit_flush_ms = 0.0;
    double host_draft_kv_prep_ms = 0.0;
    double host_draft_trunk_launch_ms = 0.0;
    double host_draft_heads_total_ms = 0.0;
    double host_draft_heads_launch_ms = 0.0;
    double host_draft_heads_conf_sync_ms = 0.0;
    double host_draft_heads_head_sync_ms = 0.0;
    double host_draft_commit_settle_ms = 0.0;
    int host_draft_head_sync_count = 0;
    int host_draft_conf_sync_count = 0;

    // Event slot state for this window (valid when !pool_overflow)
    std::array<DflyEventState, kDflyEventsPerWindow> ev_state{};
    std::array<int, kDflyEventsPerWindow> ev_err{};
};

/// Resolved GPU spans for one window, computed during deferred readback.
struct DflyResolvedWindow {
    DflyTimedSpan verify_graph;
    DflyTimedSpan verify_post_sample;
    DflyTimedSpan tap_copy;
    DflyTimedSpan accept_commit;
    DflyTimedSpan verify_to_draft_gap;
    DflyTimedSpan draft_total;
    DflyTimedSpan draft_prep;
    DflyTimedSpan draft_copy_mask;
    DflyTimedSpan draft_copy_pos;
    DflyTimedSpan draft_trunk;
    DflyTimedSpan draft_trunk_qsa_sum;
    std::array<DflyTimedSpan, kDflyTimingTrunkLayers> draft_trunk_qsa_layers{};
    DflyTimedSpan draft_trunk_non_qsa_derived;
    DflyTimedSpan draft_hc_kv_prep;
    DflyTimedSpan draft_serial_heads;
    DflyTimedSpan head_step_sum;
    DflyTimedSpan head_inter_step_bubble_derived;
    DflyTimedSpan head_copy_sum;
    DflyTimedSpan head_qsa_sum;
    DflyTimedSpan head_lm_sum;
    DflyTimedSpan head_other_derived;
    std::array<DflyTimedSpan, kDflyTimingMaxHeads> head_step{};
    std::array<DflyTimedSpan, kDflyTimingMaxHeads> head_copy{};
    std::array<DflyTimedSpan, kDflyTimingMaxHeads> head_qsa{};
    std::array<DflyTimedSpan, kDflyTimingMaxHeads> head_lm{};
    DflyTimedSpan loop_gap;

    int event_errors = 0;
    int capture_skipped = 0;
};

struct DflyFlushStats {
    uint64_t req_id = 0;
    size_t windows_recorded = 0;
    size_t windows_steady = 0;
    size_t windows_overflow = 0;
    int event_errors = 0;
    int capture_skipped = 0;
    int sync_errors = 0;
    std::vector<std::string> emitted_lines;
};

/// Default-off per-window DFly2-QSA decode timing collector.
class DflyDecodeTiming {
public:
    DflyDecodeTiming() = default;
    ~DflyDecodeTiming();
    DflyDecodeTiming(const DflyDecodeTiming&) = delete;
    DflyDecodeTiming& operator=(const DflyDecodeTiming&) = delete;

    /// Initializes the preallocated event pool. Returns false only on invalid args; event creation
    /// failures are recorded explicitly in init_event_errors() rather than aborting inference.
    bool init(size_t max_windows, bool emit_per_window_jsonl, DflyTimingOps ops);
    void release();

    bool enabled() const { return enabled_; }
    size_t capacity() const { return cap_; }
    size_t recorded_windows() const { return count_; }
    size_t overflow_windows() const { return overflow_count_; }
    int init_event_errors() const { return init_event_errors_; }

    int64_t now_ns() const { return ops_.mono_ns ? ops_.mono_ns() : dfly_monotonic_ns(); }

    /// Starts a new request turn (if any prior turn has unflushed windows, does NOT sync mid-turn
    /// unless caller calls flush() first; resets per-request win_id and prev-window linkage).
    void begin_request(uint64_t req_id);

    /// Opens a new window slot at decode_window entry. Never allocates or synchronizes.
    void begin_window(bool is_batch, int slot, int n_segs, int64_t pos0, int rows, float conf_clip);

    /// Current active window record (nullptr if disabled, no active window, or pool overflowed).
    DflyWindowRecord* current();
    const DflyWindowRecord* current() const;

    /// Marks end of verify phase (records host_verify_total_ms and VerifyExecInfo).
    void end_verify(const VerifyExecInfo& info);

    /// Marks kept/accept phase boundaries.
    void begin_kept(int kept);
    void end_kept(bool commit_ran, bool commit_async_overlaps_draft);

    /// Marks draft phase boundaries.
    void begin_draft(int want, int draft_slots_run);
    void end_draft(int drafts_made, bool tap_valid, bool draft_ran, const char* exec_mode, const char* exec_reason);

    /// Marks end of window (for loop-gap computation to next window).
    void finish_window();

    /// Records a preallocated event on `stream` for the active window (capture-safe, never throws).
    void record_event(DflyEventSlot slot, void* stream);
    void record_event_index(int slot_idx, void* stream);

    /// Records whether sub-stage draft events should be recorded for this call index (0 only in multi-slot batch).
    bool record_draft_substages() const {
        const DflyWindowRecord* w = current();
        return w != nullptr && !w->pool_overflow && !w->multi_slot_draft_substage_slot0_only;
    }

    /// Deferred readback after a measured turn completes. Synchronizes ONLY the listed non-null streams,
    /// resolves all preallocated event pairs, emits per-window JSONL + turn summary via ops_.log_line,
    /// and resets the window cursor for reuse with zero reallocations.
    DflyFlushStats flush(const char* trigger, const std::vector<void*>& streams_to_sync);

    /// Pure helper exposed for tests: resolves one window pair against optional previous window.
    DflyResolvedWindow resolve_window(size_t idx, bool has_prev) const;

    /// Formats one window and one summary JSON line (for tests and flush).
    static std::string format_window_json(const DflyWindowRecord& rec, const DflyResolvedWindow& res);
    static std::string format_summary_json(uint64_t req_id, const char* trigger,
                                           const std::vector<DflyWindowRecord>& recs,
                                           const std::vector<DflyResolvedWindow>& resolved,
                                           size_t count, size_t overflow, int sync_errors,
                                           int init_event_errors);

private:
    DflyTimedSpan resolve_pair(size_t idx_a, int slot_a, size_t idx_b, int slot_b,
                               bool nested, bool force_overlap, const char* parent,
                               const char* unavail_reason) const;

    bool enabled_ = false;
    bool emit_per_window_ = true;
    size_t cap_ = 0;
    DflyTimingOps ops_{};

    std::vector<void*> events_;             // [cap_ * kDflyEventsPerWindow]
    std::vector<DflyWindowRecord> records_; // [cap_]
    size_t count_ = 0;
    size_t overflow_count_ = 0;
    int init_event_errors_ = 0;

    bool window_open_ = false;
    bool current_overflow_ = false;
    uint64_t current_req_id_ = 0;
    uint64_t req_win_seq_ = 0;
    uint64_t global_win_seq_ = 0;
    int64_t prev_win_start_ns_ = 0;
    int64_t prev_win_end_ns_ = 0;
    bool has_prev_in_req_ = false;
};

}  // namespace basalt::models::qwen4exp
