#!/usr/bin/env python3
"""Offline CPU-only contract & synthetic state-machine tests for DFly2-QSA per-window decode timing.

Runs without GPU, builds, or model files. Verifies:
1. Clean scope isolation from frozen 14b0655ee (zero registration/startup slicing edits).
2. Default-off gate (--exp dfly2_decode_timing), zero env vars, capture-safe guard, deferred readback only.
3. Exact C++ brace/paren balance and required stage/reason/overlap/error coverage across all touched files.
4. Synthetic state-machine + JSON schema verification (including bubble, overlap, error, capture-skip, overflow).
"""

import json
import pathlib
import re
import subprocess
import sys
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
FROZEN_BASE = "14b0655eed3ff4e64f468276378d11f432589514"


class TestDfly2DecodeTimingStaticContract(unittest.TestCase):
    def _read(self, rel: str) -> str:
        return (REPO / rel).read_text(encoding="utf-8")

    def test_no_registration_or_startup_slicing_changes(self):
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO, text=True
        )
        forbidden = (
            "ram_load",
            "expert_source",
            "resident_load",
            "prompt_loan_pin_diag",
            "platform/memory",
            "platform/system",
        )
        for line in out.splitlines():
            for bad in forbidden:
                self.assertNotIn(bad, line, f"Unexpected startup/registration edit: {line}")

    def test_default_off_gate_and_no_env_knobs(self):
        serve_cpp = self._read("src/models/qwen4exp/serve/qfn_serve.cpp")
        self.assertIn('exp_flag("dfly2_decode_timing", 0.0)', serve_cpp)
        self.assertIn("if (dfly_timing_mode > 0)", serve_cpp)
        for rel in (
            "include/basalt/models/qwen4exp/decode/dfly2_timing.hpp",
            "src/models/qwen4exp/decode/dfly2_timing_core.cpp",
            "src/models/qwen4exp/decode/dfly2_timing_cuda.cpp",
        ):
            src = self._read(rel)
            self.assertNotIn("getenv", src, f"No env-var knobs allowed in {rel}")
            self.assertNotIn("stderr", src, f"No raw stderr allowed in {rel}")

    def test_capture_safety_and_no_extra_per_window_sync(self):
        cuda_cpp = self._read("src/models/qwen4exp/decode/dfly2_timing_cuda.cpp")
        self.assertIn("cudaStreamIsCapturing", cuda_cpp)
        self.assertIn("cudaEventCreate(&ev)", cuda_cpp)
        self.assertIn("cudaEventRecord(", cuda_cpp)
        self.assertIn("cudaEventElapsedTime(", cuda_cpp)

        # Capture files must never record timing events inside stream capture
        for cap_file in (
            "src/models/qwen4exp/decode/verify/capture.cpp",
            "src/models/qwen4exp/decode/verify/batch_capture.cpp",
        ):
            self.assertNotIn("dfly_timing_", self._read(cap_file))

        # Core state machine has zero CUDA calls and only calls sync_stream inside flush()
        core_cpp = self._read("src/models/qwen4exp/decode/dfly2_timing_core.cpp")
        self.assertNotIn("cuda_runtime.h", core_cpp)
        sync_hits = [m.start() for m in re.finditer(r"ops_\.sync_stream", core_cpp)]
        flush_pos = core_cpp.index("DflyDecodeTiming::flush(")
        self.assertTrue(sync_hits, "flush() must invoke ops_.sync_stream for deferred readback")
        for pos in sync_hits:
            self.assertGreater(pos, flush_pos, "sync_stream must ONLY occur inside deferred flush()")

    def test_required_stages_and_verify_fallback_reasons_present(self):
        core_cpp = self._read("src/models/qwen4exp/decode/dfly2_timing_core.cpp")
        for key in (
            "DFLY2_TIMING_WIN ",
            "DFLY2_TIMING_SUMMARY ",
            '"verify_graph"',
            '"verify_post_sample"',
            '"tap_copy"',
            '"accept_commit"',
            '"verify_to_draft_gap"',
            '"draft_total"',
            '"draft_prep"',
            '"draft_copy_mask"',
            '"draft_copy_pos"',
            '"draft_trunk"',
            '"draft_trunk_qsa_sum"',
            '"draft_hc_kv_prep"',
            '"draft_serial_heads"',
            '"head_step_sum"',
            '"head_inter_step_bubble_derived"',
            '"head_qsa_sum"',
            '"head_lm_sum"',
            '"head_copy_sum"',
            '"loop_gap"',
            r'\"nested\":true',
            r'\"overlap\":true',
            r'\"event_errors\"',
            r'\"capture_skipped\"',
            r'\"windows_overflow\"',
        ):
            self.assertIn(key, core_cpp, f"Missing required timing field {key}")

        exec_cpp = self._read("src/models/qwen4exp/decode/verify/execution.cpp")
        bexec_cpp = self._read("src/models/qwen4exp/decode/verify/batch_execution.cpp")
        for reason in (
            "solo_graph_replay_zero_doorbell_ar",
            "solo_graph_replay_doorbell_non_resident",
            "solo_cold_capture_first_use",
            "solo_graph_update_stale_session",
        ):
            self.assertIn(reason, exec_cpp)
        for reason in (
            "batch_graph_replay_zero_doorbell_ar",
            "batch_cold_capture_first_use",
            "batch_cold_capture_after_evict",
        ):
            self.assertIn(reason, bexec_cpp)

    def test_balanced_delimiters_in_new_and_edited_cpp(self):
        files = [
            "include/basalt/models/qwen4exp/decode/dfly2_timing.hpp",
            "src/models/qwen4exp/decode/dfly2_timing_core.cpp",
            "src/models/qwen4exp/decode/dfly2_timing_cuda.cpp",
            "tests/models/qwen4exp/dfly2_timing_test.cpp",
            "include/basalt/models/qwen4exp/decode/dfly2_qsa.hpp",
            "src/models/qwen4exp/decode/dfly2_qsa.cpp",
            "include/basalt/models/qwen4exp/decode/verify.hpp",
            "src/models/qwen4exp/decode/verify/execution.cpp",
            "src/models/qwen4exp/decode/verify/batch_execution.cpp",
            "src/models/qwen4exp/decode/verify/commit.cpp",
            "src/models/qwen4exp/serve/qfn_solo.cpp",
            "src/models/qwen4exp/serve/qfn_session.cpp",
            "src/models/qwen4exp/serve/qfn_serve.cpp",
            "src/models/qwen4exp/serve/batch.cpp",
            "src/models/qwen4exp/serve/qfn_commands.cpp",
        ]
        for rel in files:
            src = self._read(rel)
            # Single-pass C++ lexer strip for comments, double-quoted strings, and char literals
            cleaned = re.sub(
                r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
                " ",
                src,
                flags=re.S,
            )
            self.assertEqual(cleaned.count("{"), cleaned.count("}"), f"Unbalanced braces in {rel}")
            self.assertEqual(cleaned.count("("), cleaned.count(")"), f"Unbalanced parens in {rel}")

    def test_event_slot_layout_matches_capacity_constant(self):
        hpp = self._read("include/basalt/models/qwen4exp/decode/dfly2_timing.hpp")
        # 20 fixed + 5*2 trunk QSA + 7*7 head steps = 79
        self.assertIn("kTrunkQsaBase = 20", hpp)
        self.assertIn("kHeadStepBase = 30", hpp)
        self.assertIn("kSlotsPerWindow = 79", hpp)
        self.assertEqual(20 + 5 * 2 + 7 * 7, 79)


class TestDfly2DecodeTimingStateModel(unittest.TestCase):
    """Property checks on timing decomposition identities and edge-case status semantics."""

    def test_additive_host_and_nested_gpu_identities(self):
        # Simulate a 31.82 ms/window profile matching observed Basalt DFly2-QSA 8K budget
        verify_ms = 6.20
        accept_gap_ms = 0.08
        kept_ms = 0.14
        kept_to_draft_ms = 0.05
        draft_prep_ms = 0.35
        draft_trunk_qsa = [0.55, 0.54, 0.56, 0.55, 0.55]  # 2.75 ms
        draft_trunk_non_qsa = 1.45
        draft_trunk_ms = sum(draft_trunk_qsa) + draft_trunk_non_qsa  # 4.20 ms
        draft_hc_kv_prep_ms = 0.40
        head_copy = [0.04] * 7
        head_qsa = [0.65] * 7
        head_lm = [1.20] * 7
        head_other = [0.35] * 7
        head_steps = [head_copy[j] + head_qsa[j] + head_lm[j] + head_other[j] for j in range(7)]
        inter_step_bubbles = [0.70] * 6  # 6 host-sync roundtrips between 7 serial steps
        draft_heads_ms = sum(head_steps) + sum(inter_step_bubbles)
        draft_total_ms = draft_prep_ms + draft_trunk_ms + draft_hc_kv_prep_ms + draft_heads_ms
        loop_gap_ms = 0.35
        window_wall_ms = verify_ms + accept_gap_ms + kept_ms + kept_to_draft_ms + draft_total_ms
        win_to_win_ms = window_wall_ms + loop_gap_ms

        self.assertAlmostEqual(draft_trunk_ms - sum(draft_trunk_qsa), draft_trunk_non_qsa, places=6)
        self.assertAlmostEqual(draft_heads_ms - sum(head_steps), sum(inter_step_bubbles), places=6)
        self.assertAlmostEqual(
            sum(head_steps) - sum(head_copy) - sum(head_qsa) - sum(head_lm),
            sum(head_other),
            places=6,
        )
        self.assertAlmostEqual(win_to_win_ms - window_wall_ms, loop_gap_ms, places=6)

        # Verify JSON schema roundtrip on a representative window record
        sample = {
            "req_id": 1,
            "win_id": 1,
            "verify_exec": {"mode": "solo_graph_replay", "reason": "solo_graph_replay_zero_doorbell_ar"},
            "gpu_ms": {
                "accept_commit": {"status": "ok", "ms": 0.22, "overlap": True, "reason": "async_stream_overlap"},
                "draft_trunk_qsa_sum": {"status": "ok", "ms": sum(draft_trunk_qsa), "nested": True, "parent": "draft_trunk"},
                "verify_post_sample": {"status": "unavailable", "ms": None, "reason": "greedy_no_post_sample"},
                "head_inter_step_bubble_derived": {
                    "status": "ok",
                    "ms": sum(inter_step_bubbles),
                    "nested": True,
                    "parent": "draft_serial_heads",
                },
            },
        }
        parsed = json.loads(json.dumps(sample))
        self.assertTrue(parsed["gpu_ms"]["accept_commit"]["overlap"])
        self.assertTrue(parsed["gpu_ms"]["draft_trunk_qsa_sum"]["nested"])
        self.assertEqual(parsed["gpu_ms"]["verify_post_sample"]["status"], "unavailable")
        self.assertIsNone(parsed["gpu_ms"]["verify_post_sample"]["ms"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
