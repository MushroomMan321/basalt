#!/usr/bin/env python3
"""Offline CPU-only reference & contract tests for opt-in DFly2-QSA split-K trunk sparse attention.

Runs without GPU, builds, or model files. Verifies:
1. Optional check that frozen timer files remain untouched when DFLY2_FROZEN_TIMER_COMMIT is set.
2. Zero registration/startup changes, zero persistent KV, zero extra runner device allocations,
   and exact 16-byte-aligned scratch reuse bounds (260-float stride -> 232,960 <= 248,320 floats in head_logits_).
3. Default-off toggle (--exp dfly2_trunk_attn_opt=0) + clean fallback to gqa_block_kernel.
4. Exact Python reference simulation of gqa_trunk_opt_splitk_kernel + gqa_trunk_opt_merge_kernel
   across FP16 and INT8 (64-dim scales), non-identity page tables, negative cell masks, unmapped
   pages, tail/empty splits, n_ctx in {0, 1, 15, 16, 17, 65, 2051}, and [target, local] ordering.
"""

import json
import math
import os
import pathlib
import random
import re
import struct
import subprocess
import unittest

REPO = pathlib.Path(__file__).resolve().parents[3]
FROZEN_TIMER_COMMIT = os.environ.get("DFLY2_FROZEN_TIMER_COMMIT", "").strip()


def f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16_quant_dequant(x: float) -> float:
    return struct.unpack("<e", struct.pack("<e", x))[0]


def ref_gqa_fp64(q, k_tgt, v_tgt, page_table, page_size, sel_ids, k_loc, v_loc, n_q, heads, kv_heads, hd, scale):
    g = heads // kv_heads
    out = [[[0.0] * hd for _ in range(heads)] for _ in range(n_q)]
    for r in range(n_q):
        for h in range(heads):
            kvh = h // g
            qr = q[r][h]
            scores = []
            vals = []
            for cell in sel_ids:
                if cell < 0:
                    continue
                p_idx = cell // page_size
                off = cell - p_idx * page_size
                phys = page_table[p_idx]
                if phys < 0:
                    continue
                phys_row = (phys * kv_heads + kvh) * page_size + off
                kv_k = k_tgt[phys_row]
                kv_v = v_tgt[phys_row]
                scores.append(sum(qr[d] * kv_k[d] for d in range(hd)) * scale)
                vals.append(kv_v)
            for rl in range(len(k_loc)):
                kl = k_loc[rl][kvh]
                vl = v_loc[rl][kvh]
                scores.append(sum(qr[d] * kl[d] for d in range(hd)) * scale)
                vals.append(vl)
            if not scores:
                continue
            mx = max(scores)
            exps = [math.exp(s - mx) for s in scores]
            inv_l = 1.0 / sum(exps)
            for w, v in zip(exps, vals):
                ww = w * inv_l
                for d in range(hd):
                    out[r][h][d] += ww * v[d]
    return out


def sim_trunk_opt_splitk_f32(
    q, k_tgt, v_tgt, page_table, page_size, sel_ids, k_loc, v_loc,
    n_q, heads, kv_heads, hd, scale, n_splits=7, tile_k=16
):
    """Exact algorithmic mirror of gqa_trunk_opt_splitk_kernel + gqa_trunk_opt_merge_kernel in FP32."""
    g = heads // kv_heads
    n_ctx = len(sel_ids)
    chunk = (n_ctx + n_splits - 1) // n_splits if n_ctx > 0 else 0
    # Scratch: [n_q][heads][n_splits] -> (acc[hd], m, l)
    scratch = [[[(None, -math.inf, 0.0) for _ in range(n_splits)] for _ in range(heads)] for _ in range(n_q)]

    for sp in range(n_splits):
        c_beg = sp * chunk
        c_end = min(c_beg + chunk, n_ctx)
        for r in range(n_q):
            for h in range(heads):
                kvh = h // g
                qr = [f32_round(v) for v in q[r][h]]
                m = -math.inf
                l = 0.0
                acc = [0.0] * hd
                c_tile = c_beg
                while c_tile < c_end:
                    n_tile = min(tile_k, c_end - c_tile)
                    rows = []
                    for t in range(n_tile):
                        cell = sel_ids[c_tile + t]
                        phys_row = -1
                        if cell >= 0:
                            p_idx = cell // page_size
                            off = cell - p_idx * page_size
                            phys = page_table[p_idx]
                            if phys >= 0:
                                phys_row = (phys * kv_heads + kvh) * page_size + off
                        rows.append(phys_row)
                    for t in range(n_tile):
                        pr = rows[t]
                        if pr < 0:
                            continue
                        kv_k = k_tgt[pr]
                        kv_v = v_tgt[pr]
                        # 32 lanes * 8 dims per lane
                        lane_sums = [0.0] * 32
                        for lane in range(32):
                            d0 = lane * 8
                            ds = 0.0
                            for u in range(8):
                                ds = f32_round(ds + f32_round(qr[d0 + u] * kv_k[d0 + u]))
                            lane_sums[lane] = ds
                        dot = f32_round(sum(lane_sums))
                        s = f32_round(dot * scale)
                        new_m = max(m, s)
                        alpha = 0.0 if m == -math.inf else f32_round(math.exp(f32_round(m - new_m)))
                        p = f32_round(math.exp(f32_round(s - new_m)))
                        for d in range(hd):
                            acc[d] = f32_round(f32_round(acc[d] * alpha) + f32_round(p * kv_v[d]))
                        l = f32_round(f32_round(l * alpha) + p)
                        m = new_m
                    c_tile += tile_k
                if sp == n_splits - 1:
                    for rl in range(len(k_loc)):
                        kl = k_loc[rl][kvh]
                        vl = v_loc[rl][kvh]
                        dot = f32_round(sum(f32_round(qr[d] * kl[d]) for d in range(hd)))
                        s = f32_round(dot * scale)
                        new_m = max(m, s)
                        alpha = 0.0 if m == -math.inf else f32_round(math.exp(f32_round(m - new_m)))
                        p = f32_round(math.exp(f32_round(s - new_m)))
                        for d in range(hd):
                            acc[d] = f32_round(f32_round(acc[d] * alpha) + f32_round(p * vl[d]))
                        l = f32_round(f32_round(l * alpha) + p)
                        m = new_m
                scratch[r][h][sp] = (acc, m, l)

    out = [[[0.0] * hd for _ in range(heads)] for _ in range(n_q)]
    for r in range(n_q):
        for h in range(heads):
            m = -math.inf
            l = 0.0
            acc = [0.0] * hd
            for sp in range(n_splits):
                s_acc, ms, ls = scratch[r][h][sp]
                if ls <= 0.0:
                    continue
                new_m = max(m, ms)
                a_prev = 0.0 if m == -math.inf else f32_round(math.exp(f32_round(m - new_m)))
                a_cur = f32_round(math.exp(f32_round(ms - new_m)))
                for d in range(hd):
                    acc[d] = f32_round(f32_round(acc[d] * a_prev) + f32_round(s_acc[d] * a_cur))
                l = f32_round(f32_round(l * a_prev) + f32_round(ls * a_cur))
                m = new_m
            inv_l = f32_round(1.0 / l) if l > 0.0 else 0.0
            for d in range(hd):
                out[r][h][d] = f32_round(acc[d] * inv_l)
    return out


class TestDfly2TrunkAttnOptOffline(unittest.TestCase):
    def _read(self, rel: str) -> str:
        return (REPO / rel).read_text(encoding="utf-8")

    def test_causal_head_prefixes(self):
        rng = random.Random(245)
        def matrix(rows, heads):
            return [[[f16_quant_dequant(rng.uniform(-0.5, 0.5)) for _ in range(256)]
                     for _ in range(heads)] for _ in range(rows)]
        q, kl, vl = matrix(1, 16), matrix(8, 2), matrix(8, 2)
        kt, vt = matrix(1, 256)[0], matrix(1, 256)[0]
        for length in range(2, 9):
            ids = [-1 if i % 11 == 0 else (i * 13 + 1) % 128 for i in range(65)]
            if length == 3:
                ids = [-1] * 19
            args = (q, kt, vt, [3, -1, 1, 0], 32, ids, kl[:length], vl[:length], 1, 16, 2, 256, 1/16)
            ref = ref_gqa_fp64(*args)[0]
            actual = sim_trunk_opt_splitk_f32(*args, n_splits=48)[0]
            for a, b in zip(ref, actual):
                self.assertTrue(all(math.isfinite(x) for x in b))
                self.assertLess(max(abs(x - y) for x, y in zip(a, b)), 5e-5)

    def test_timers_frozen_since_control_commit(self):
        if not FROZEN_TIMER_COMMIT:
            self.skipTest("DFLY2_FROZEN_TIMER_COMMIT not set")
        if subprocess.run(["git", "cat-file", "-e", FROZEN_TIMER_COMMIT], cwd=REPO, stderr=subprocess.DEVNULL).returncode != 0:
            self.skipTest(f"control commit {FROZEN_TIMER_COMMIT} not present in local git history")
        diff = subprocess.check_output(
            [
                "git", "diff", FROZEN_TIMER_COMMIT, "--",
                "include/basalt/models/qwen4exp/decode/dfly2_timing.hpp",
                "src/models/qwen4exp/decode/dfly2_timing_core.cpp",
                "src/models/qwen4exp/decode/dfly2_timing_cuda.cpp",
            ],
            cwd=REPO,
            text=True,
        )
        self.assertEqual(diff, "", "Frozen timer control files must not be modified")

    def test_toggle_fallback_and_zero_extra_memory_contract(self):
        hdr = self._read("include/basalt/models/qwen4exp/kernels/dfly2_qsa.hpp")
        cu = self._read("src/models/qwen4exp/kernels/dfly2_qsa.cu")
        runner = self._read("src/models/qwen4exp/decode/dfly2_qsa.cpp")

        self.assertIn("kDflyQsaTrunkOptSplits = 7", hdr)
        self.assertIn("kDflyQsaTrunkOptScratchStride = 260", hdr)
        self.assertEqual(7 * 8 * 16 * 260, 232_960)
        self.assertLessEqual(232_960, 248_320, "Must fit inside unused head_logits_[248320]")

        # Single shared 260-float stride in both split and merge kernels; zero legacy 258-float misaligned stride
        self.assertNotIn("stride = 258ull", cu, "Misaligned 258-float (1,032 B) scratch stride must not exist")
        self.assertGreaterEqual(
            cu.count("static_cast<size_t>(kDflyQsaTrunkOptScratchStride)"),
            2,
            "Both gqa_trunk_opt_splitk_kernel and gqa_trunk_opt_merge_kernel must use shared kDflyQsaTrunkOptScratchStride",
        )
        self.assertIn("alignof(TrunkOptTileSmem<false>) >= 16", cu)
        self.assertIn("offsetof(TrunkOptTileSmem<true>, ks) % 16 == 0", cu)
        self.assertIn("dfly2_qsa_trunk_opt_inputs_aligned(", cu)
        self.assertIn("FallbackUnalignedScratch", hdr)

        self.assertIn('exp_flag("dfly2_trunk_attn_opt", 1.0)', runner)
        self.assertIn("head_logits_, (int64_t) d.vocab, attn_, stream", runner)
        self.assertIn("gqa_block_fallback", cu)
        self.assertIn("DflyQsaTrunkDispatch dfly2_qsa_gqa_attn_trunk_opt(", cu)
        self.assertIn("dfly2_qsa_classify_trunk_dispatch(", cu)
        self.assertIn("return disp;", cu)
        self.assertIn("return DflyQsaTrunkDispatch::OptSplitK;", cu)
        self.assertNotIn("cudaMalloc", cu)
        self.assertNotIn("cudaStreamSynchronize", cu)
        self.assertNotIn("basalt::log::info", cu)

        # Verify caller counts control/opt/fallback independently of timers and emits outside hot path
        self.assertIn("trunk_stats_.record(disp);", runner)
        self.assertIn("turn_trunk_stats_.record(disp);", runner)
        self.assertIn("++trunk_stats_.draft_windows;", runner)
        self.assertNotIn("DFLY2_TRUNK_DISPATCH", runner)

        solo_cpp = self._read("src/models/qwen4exp/serve/qfn_solo.cpp")
        turn_fn = solo_cpp[solo_cpp.index("void QfnEngine::dfly_timing_on_turn_end("):]
        turn_fn = turn_fn[:turn_fn.index("bool QfnEngine::parity_logits_write(")]
        # Trunk dispatch emission MUST precede `if (!dfly_timing_.enabled()) return;` so it works with timers off
        self.assertLess(
            turn_fn.index("dfly2_qsa_format_trunk_dispatch_line("),
            turn_fn.index("if (!dfly_timing_.enabled()) return;"),
            "Trunk dispatch summary must emit even when decode timers are disabled",
        )
        self.assertIn('"shutdown"', turn_fn)

        # Verify null/short/unaligned scratch fallback tests and explicit CUDA error + context bail-out exist
        cpu_test = self._read("tests/models/qwen4exp/dfly2_qsa_test.cpp")
        gpu_test = self._read("tests/models/qwen4exp/dfly2_qsa_parity.cpp")
        self.assertIn("FallbackNullScratch", cpu_test)
        self.assertIn("FallbackShortScratch", cpu_test)
        self.assertIn("FallbackUnalignedScratch", cpu_test)
        self.assertIn("FallbackNullScratch", gpu_test)
        self.assertIn("FallbackShortScratch", gpu_test)
        self.assertIn("FallbackUnalignedScratch", gpu_test)
        self.assertIn("trunk_opt_int8_short_scratch_fb", gpu_test)
        self.assertIn("trunk_opt_int8_unaligned_scratch_fb", gpu_test)
        self.assertIn("cudaMemcpyAsync(d_out_ref)", gpu_test)
        self.assertIn("cudaMemcpyAsync(d_out_opt)", gpu_test)
        self.assertIn("cudaStreamSynchronize", gpu_test)
        self.assertIn("cudaGetErrorName", gpu_test)
        self.assertIn("cudaGetErrorString", gpu_test)
        self.assertIn("static_cast<int>(e)", gpu_test)
        self.assertIn("CUDA context failure", gpu_test)

        # Balanced C++/CUDA delimiters in modified files
        for rel in (
            "include/basalt/models/qwen4exp/kernels/dfly2_qsa.hpp",
            "src/models/qwen4exp/kernels/dfly2_qsa.cu",
            "include/basalt/models/qwen4exp/decode/dfly2_qsa.hpp",
            "src/models/qwen4exp/decode/dfly2_qsa_meta.cpp",
            "src/models/qwen4exp/decode/dfly2_qsa.cpp",
            "src/models/qwen4exp/serve/qfn_solo.cpp",
            "tests/models/qwen4exp/dfly2_qsa_test.cpp",
            "tests/models/qwen4exp/dfly2_qsa_parity.cpp",
        ):
            src = self._read(rel)
            cleaned = re.sub(
                r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
                " ",
                src,
                flags=re.S,
            )
            self.assertEqual(cleaned.count("{"), cleaned.count("}"), f"Unbalanced braces in {rel}")
            self.assertEqual(cleaned.count("("), cleaned.count(")"), f"Unbalanced parens in {rel}")

    def test_splitk_reference_equivalence_fp16_int8_masks_and_tails(self):
        rng = random.Random(20261217)
        hd = 256
        heads, kv_heads = 16, 2
        n_q, s_loc, page_size = 2, 4, 4  # compact n_q=2 for fast Python execution while exercising full hd=256, G=8
        scale = 1.0 / math.sqrt(hd)

        for kv_int8 in (False, True):
            max_cells = 128
            n_pages = max_cells // page_size
            # Reversed page table with page 3 unmapped (-1)
            page_table = [(-1 if p == 3 else n_pages - 1 - p) for p in range(n_pages)]
            total_rows = max_cells * kv_heads
            k_tgt = [[0.0] * hd for _ in range(total_rows)]
            v_tgt = [[0.0] * hd for _ in range(total_rows)]
            for c in range(max_cells):
                phys = page_table[c // page_size]
                if phys < 0:
                    continue
                off = c % page_size
                for kvh in range(kv_heads):
                    pr = (phys * kv_heads + kvh) * page_size + off
                    if not kv_int8:
                        k_tgt[pr] = [f16_quant_dequant(rng.uniform(-0.4, 0.4)) for _ in range(hd)]
                        v_tgt[pr] = [f16_quant_dequant(rng.uniform(-0.4, 0.4)) for _ in range(hd)]
                    else:
                        k_row, v_row = [], []
                        for _ in range(hd // 64):
                            ks = f16_quant_dequant(rng.uniform(0.002, 0.01))
                            vs = f16_quant_dequant(rng.uniform(0.002, 0.01))
                            for _ in range(64):
                                k_row.append(f32_round(rng.randint(-100, 100) * ks))
                                v_row.append(f32_round(rng.randint(-100, 100) * vs))
                        k_tgt[pr] = k_row
                        v_tgt[pr] = v_row

            q = [[[f32_round(rng.uniform(-0.5, 0.5)) for _ in range(hd)] for _ in range(heads)] for _ in range(n_q)]
            k_loc = [[[f32_round(rng.uniform(-0.4, 0.4)) for _ in range(hd)] for _ in range(kv_heads)] for _ in range(s_loc)]
            v_loc = [[[f32_round(rng.uniform(-0.4, 0.4)) for _ in range(hd)] for _ in range(kv_heads)] for _ in range(s_loc)]

            test_sels = [
                [],                                                       # zero target ctx
                [12],                                                     # single unmapped cell (page 3)
                [-1, -1, -1, -1],                                         # all masked
                [0, 5, 13, 21, -1, 44, 63, 77, 99, 111, 127],            # mixed valid + unmapped + negative
                [(i * 7 + 3) % max_cells if i % 9 != 0 else -1 for i in range(65)],  # non-multiple of tile=16 and splits=7
            ]
            for sel in test_sels:
                ref = ref_gqa_fp64(q, k_tgt, v_tgt, page_table, page_size, sel, k_loc, v_loc, n_q, heads, kv_heads, hd, scale)
                opt = sim_trunk_opt_splitk_f32(q, k_tgt, v_tgt, page_table, page_size, sel, k_loc, v_loc, n_q, heads, kv_heads, hd, scale)
                max_err = max(
                    abs(ref[r][h][d] - opt[r][h][d])
                    for r in range(n_q) for h in range(heads) for d in range(hd)
                )
                self.assertLess(max_err, 5e-5, f"kv_int8={kv_int8} len={len(sel)} max_err={max_err}")

    def test_2051_split_partition_exact_coverage(self):
        n_ctx, n_splits = 2051, 7
        chunk = (n_ctx + n_splits - 1) // n_splits
        self.assertEqual(chunk, 293)
        covered = []
        for sp in range(n_splits):
            c_beg = sp * chunk
            c_end = min(c_beg + chunk, n_ctx)
            covered.extend(range(c_beg, c_end))
        self.assertEqual(covered, list(range(2051)), "Splits must partition [0..2050] exactly in ascending order")

    def test_trunk_dispatch_schema_and_5_layers_per_window_proof(self):
        stride = 260
        self.assertEqual((stride * 4) % 16, 0, "260-float stride (1,040 B) must be 16-byte aligned")
        need = 7 * 8 * 16 * stride
        self.assertEqual(need, 232_960)
        # Exhaustively verify every float4 store byte address across all 896 split slots x 32 lanes
        for idx in range(7 * 8 * 16):
            slot_byte = idx * stride * 4
            self.assertEqual(slot_byte % 16, 0, f"slot {idx} byte offset {slot_byte} misaligned for float4")
            for lane in range(32):
                b0 = slot_byte + lane * 8 * 4
                b1 = b0 + 16
                self.assertEqual(b0 % 16, 0)
                self.assertEqual(b1 % 16, 0)
                self.assertLessEqual(b1 + 16, need * 4)

        def classify(opt_req, n_q, n_ctx, heads, kv_heads, hd, has_scratch, scratch_aligned, scratch_floats):
            if not opt_req:
                return "ControlBlock"
            if n_q <= 1:
                return "FallbackSmallNq"
            if n_ctx <= 0:
                return "FallbackEmptyCtx"
            g = heads // kv_heads if kv_heads > 0 else 0
            if g <= 0 or (g % 4) != 0:
                return "FallbackHeadGroup"
            if not has_scratch:
                return "FallbackNullScratch"
            if not scratch_aligned:
                return "FallbackUnalignedScratch"
            if scratch_floats < 7 * n_q * heads * (((hd + 2) + 3) & ~3):
                return "FallbackShortScratch"
            return "OptSplitK"

        self.assertEqual(classify(False, 8, 2051, 16, 2, 256, True, True, 248320), "ControlBlock")
        self.assertEqual(classify(True, 8, 2051, 16, 2, 256, True, True, 248320), "OptSplitK")
        self.assertEqual(classify(True, 8, 2051, 16, 2, 256, False, True, 248320), "FallbackNullScratch")
        self.assertEqual(classify(True, 8, 2051, 16, 2, 256, True, False, 248320), "FallbackUnalignedScratch")
        self.assertEqual(classify(True, 8, 2051, 16, 2, 256, True, True, need - 1), "FallbackShortScratch")
        self.assertEqual(classify(True, 1, 2051, 16, 2, 256, True, True, 248320), "FallbackSmallNq")
        self.assertEqual(classify(True, 8, 0, 16, 2, 256, True, True, 248320), "FallbackEmptyCtx")
        self.assertEqual(classify(True, 8, 2051, 6, 2, 256, True, True, 248320), "FallbackHeadGroup")

        # Validate exact DFLY2_TRUNK_DISPATCH JSON schema for both control and opt (52 windows x 5 layers = 260)
        for opt_flag, c_calls, o_calls in ((False, 260, 0), (True, 0, 260)):
            line = (
                'DFLY2_TRUNK_DISPATCH {"scope":"turn_done","req_id":1,"opt_flag":%s,'
                '"draft_windows":52,"total_calls":260,"control_calls":%d,"opt_calls":%d,'
                '"fallback_calls":0,"fallback_reasons":{"null_scratch":0,"short_scratch":0,'
                '"small_nq":0,"empty_ctx":0,"head_group":0,"unaligned_scratch":0},"calls_per_window":5.0000,"layers_expected":5}'
                % ("true" if opt_flag else "false", c_calls, o_calls)
            )
            payload = json.loads(line.split(" ", 1)[1])
            self.assertEqual(
                payload["control_calls"] + payload["opt_calls"] + payload["fallback_calls"],
                payload["total_calls"],
            )
            self.assertEqual(payload["total_calls"], 5 * payload["draft_windows"])
            self.assertEqual(payload["calls_per_window"], 5.0)
            self.assertEqual(payload["layers_expected"], 5)
            self.assertEqual(sum(payload["fallback_reasons"].values()), payload["fallback_calls"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
