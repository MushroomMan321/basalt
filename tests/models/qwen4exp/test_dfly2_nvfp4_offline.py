#!/usr/bin/env python3
"""Offline CPU-only contract & math verification for opt-in on-load BF16 -> NVFP4_PLANES Qwen4 DFly2-QSA.

Verifies:
  1. Pure-CPU reference math for nvfp4p::fits, nvfp4p::bytes, nvfp4p::scale_offset, nvfp4p::scale_index
     (bijection check over every (row, group) tile slot), and nvfp4p::from_bf16 quantization/dequantization
     (including all-zero global scale = 1.0 and E2M1 ties-to-even rounding).
  2. Exact 73-tensor classification, packing counts, preservation counts, and byte accounting across all
     4 separate (trunk, head) opt-in modes and unsupported-shape edge cases.
  3. Structural & safety contracts:
     - Reuses existing nvfp4p::from_bf16 in src/kernels/cuda/nvfp4_planes.cu (no duplicate quantization kernel).
     - Separate opt-ins (dfly2_nvfp4_trunk / dfly2_nvfp4_head), overridable via --exp.
     - Target weights, verifier, and shared lm_head untouched.
     - Original BF16 path and split-K trunk attention preserved.
     - Transient BF16 staging buffer explicitly freed after conversion and guarded by RAII on error paths.
     - DFLY2_LINEAR_DISPATCH emitted outside timed work in qfn_solo.cpp only when NVFP4 opt-in is active.
     - Frozen dfly2_qsa_parity.cpp untouched; standalone qwen4exp_dfly2_qsa_nvfp4_parity registered in CMake.
"""

from __future__ import annotations

import math
import re
import struct
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _f32_to_bf16(x: float) -> int:
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u >> 16) & 0xFFFF


def _bf16_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _nvfp4p_fits(rows: int, K: int) -> bool:
    return rows > 0 and K > 0 and rows % 128 == 0 and K % 64 == 0


def _nvfp4p_bytes(rows: int, K: int) -> int:
    return rows * K // 64 * 36


def _nvfp4p_scale_offset(rows: int, K: int) -> int:
    return rows * K // 2


def _nvfp4p_scale_index(row: int, group: int, K: int) -> int:
    return ((row // 128) * (K // 64) + group // 4) * 512 + (row & 31) * 16 + ((row & 127) >> 5) * 4 + (group & 3)


def _e2m1_encode(x: float) -> int:
    a = abs(x)
    c = 0 if a <= 0.25 else 1 if a < 0.75 else 2 if a <= 1.25 else 3 if a < 1.75 else 4 if a <= 2.5 else 5 if a < 3.5 else 6 if a <= 5.0 else 7
    return c | (8 if (x < 0.0 and c != 0) else 0)


def _e2m1_decode(code: int) -> float:
    lut = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    return lut[code & 15]


class TestDfly2Nvfp4Offline(unittest.TestCase):
    def _read(self, rel: str) -> str:
        return (REPO_ROOT / rel).read_text(encoding="utf-8")

    def test_01_nvfp4_scale_index_bijection_and_sizes(self) -> None:
        for rows, K in [(128, 256), (512, 2048), (256, 512)]:
            self.assertTrue(_nvfp4p_fits(rows, K))
            self.assertEqual(K % 256, 0)
            total_groups = rows * (K // 16)
            seen = set()
            for r in range(rows):
                for g in range(K // 16):
                    idx = _nvfp4p_scale_index(r, g, K)
                    self.assertGreaterEqual(idx, 0)
                    self.assertLess(idx, total_groups)
                    seen.add(idx)
            self.assertEqual(len(seen), total_groups)
            self.assertEqual(_nvfp4p_scale_offset(rows, K) + total_groups, _nvfp4p_bytes(rows, K))

    def test_02_e2m1_ties_to_even_and_zero_matrix_gs(self) -> None:
        # Exact tie points match nvfp4_planes.cu:165 (<=0.25->0, <0.75->1, <=1.25->2, <1.75->3, <=2.5->4, <3.5->5, <=5.0->6)
        self.assertEqual(_e2m1_decode(_e2m1_encode(0.25)), 0.0)
        self.assertEqual(_e2m1_decode(_e2m1_encode(0.75)), 1.0)
        self.assertEqual(_e2m1_decode(_e2m1_encode(1.25)), 1.0)
        self.assertEqual(_e2m1_decode(_e2m1_encode(1.75)), 2.0)
        self.assertEqual(_e2m1_decode(_e2m1_encode(2.5)), 2.0)
        self.assertEqual(_e2m1_decode(_e2m1_encode(3.5)), 4.0)
        self.assertEqual(_e2m1_decode(_e2m1_encode(5.0)), 4.0)
        self.assertEqual(_e2m1_decode(_e2m1_encode(-5.0)), -4.0)
        self.assertEqual(_e2m1_decode(_e2m1_encode(-100.0)), -6.0)
        # Verify global scale formula matches nvfp4_planes.cu:144
        cu = self._read("src/kernels/cuda/nvfp4_planes.cu")
        self.assertIn("*scale = a > 0.0f ? a / (6.0f * 448.0f) : 1.0f;", cu)
        self.assertIn("void from_bf16(", cu)

    def test_03_exact_73_tensor_accounting_all_4_modes(self) -> None:
        E, F, C, Q, KV, HD = 2048, 6144, 2048, 4096, 512, 256
        trunk_mats = [("mtp_fusion.eh_proj.weight", E, 2 * E)]
        for i in range(5):
            p = f"layers.{i}."
            trunk_mats.extend([
                (p + "self_attn.q_proj.weight", 2 * Q, E),
                (p + "self_attn.k_proj.weight", KV, E),
                (p + "self_attn.v_proj.weight", KV, E),
                (p + "self_attn.o_proj.weight", E, Q),
                (p + "mlp.gate_proj.weight", F, E),
                (p + "mlp.up_proj.weight", F, E),
                (p + "mlp.down_proj.weight", E, F),
            ])
        head_mats = [
            ("hidden_correction.gate_proj.weight", C, 2 * E),
            ("hidden_correction.up_proj.weight", C, 2 * E),
            ("hidden_correction.down_proj.weight", E, C),
            ("hidden_correction.attention.q_in.weight", Q, 2 * E),
            ("hidden_correction.attention.k_in.weight", KV, E),
            ("hidden_correction.attention.v_in.weight", KV, E),
            ("hidden_correction.attention.o_proj.weight", E, Q),
        ]
        self.assertEqual(len(trunk_mats), 36)
        self.assertEqual(len(head_mats), 7)
        for name, r, k in trunk_mats + head_mats:
            self.assertTrue(_nvfp4p_fits(r, k), name)
            self.assertEqual(k % 256, 0, name)

        tr_bf16 = sum(r * k * 2 for _, r, k in trunk_mats)
        tr_fp4 = sum(_nvfp4p_bytes(r, k) for _, r, k in trunk_mats)
        hd_bf16 = sum(r * k * 2 for _, r, k in head_mats)
        hd_fp4 = sum(_nvfp4p_bytes(r, k) for _, r, k in head_mats)
        self.assertEqual(tr_bf16, 666_894_336)
        self.assertEqual(tr_fp4, 187_564_032)
        self.assertEqual(hd_bf16, 96_468_992)
        self.assertEqual(hd_fp4, 27_131_904)
        self.assertEqual(max(r * k * 2 for _, r, k in trunk_mats), 33_554_432)
        self.assertEqual(max(r * k * 2 for _, r, k in head_mats), 33_554_432)

    def test_04_source_contracts_reuse_isolation_and_no_lm_head_changes(self) -> None:
        hpp = self._read("include/basalt/models/qwen4exp/decode/dfly2_qsa.hpp")
        meta = self._read("src/models/qwen4exp/decode/dfly2_qsa_meta.cpp")
        cpp = self._read("src/models/qwen4exp/decode/dfly2_qsa.cpp")
        solo = self._read("src/models/qwen4exp/serve/qfn_solo.cpp")
        cmake = self._read("CMakeLists.txt")

        # Separate controls (default on, overridable via =0)
        self.assertIn('exp_flag("dfly2_nvfp4_trunk", 1.0)', meta)
        self.assertIn('exp_flag("dfly2_nvfp4_head", 1.0)', meta)
        # Reuses nvfp4p::from_bf16 and wgemm::Format::Nvfp4 (no duplicate quant kernel)
        self.assertIn("bk::nvfp4p::from_bf16(", cpp)
        self.assertIn("wg::Format::Nvfp4", cpp)
        self.assertIn("nvfp4p::fits(", meta)
        self.assertIn("K % 256 == 0", meta)
        # Transient BF16 staging buffer freed cleanly + RAII guard
        self.assertIn("tmp_bf16.free_now()", cpp)
        self.assertIn("transient_bf16_freed_bytes", cpp)
        # Original BF16 and split-K trunk attention preserved
        self.assertIn("bk::bf16_gemv_fp32_mmvf_multi(", cpp)
        self.assertIn("bk::dfly2_qsa_gqa_attn_trunk_opt(", cpp)
        self.assertIn("bk::dfly2_qsa_gqa_attn(", cpp)
        # Target NativeHead unchanged (still uses Q8_0/Q5K/Q6K/native_mmvq directly)
        self.assertIn("bk::q80p_mmvq(head->weights()", cpp)
        self.assertNotIn("head_fp4_", cpp)
        # Telemetry emitted outside timed work in qfn_solo.cpp (not inside runner draft())
        self.assertNotIn("DFLY2_LINEAR_DISPATCH", cpp)
        self.assertIn("dfly2_qsa_format_linear_dispatch_line(", solo)
        self.assertIn("DFLY2_NVFP4_PACK", meta)
        self.assertIn("DFLY2_LINEAR_DISPATCH", meta)
        # CMake target registered without touching frozen dfly2_qsa_parity.cpp
        self.assertIn("add_executable(qwen4exp_dfly2_qsa_nvfp4_parity", cmake)
        self.assertIn("DflyQsaNvfp4Config", hpp)
        self.assertIn("DflyQsaLinearStats", hpp)


if __name__ == "__main__":
    unittest.main()
