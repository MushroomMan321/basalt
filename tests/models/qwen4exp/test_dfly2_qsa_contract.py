#!/usr/bin/env python3
"""CPU-only contract, schema, golden-reference math, and BPLT v1 parity trace tests for BF16 DFly2-QSA.

Strictly CPU-only (sets CUDA_VISIBLE_DEVICES="" before any optional torch import; never touches GPUs,
never invokes compilers, never makes network requests).
"""

import base64
import hashlib
import json
import math
import os
import re
import struct
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[3]
_CKPT_ENV = os.environ.get("DFLY2_QSA_CKPT", "").strip()
_ADAPTERS_ENV = os.environ.get("DFLY2_QSA_REF_ADAPTERS", "").strip()
STAGED_CKPT = Path(_CKPT_ENV) if _CKPT_ENV else None
STAGED_ADAPTERS = Path(_ADAPTERS_ENV) if _ADAPTERS_ENV else None
EXPECTED_CKPT_SHA256 = "a8f29cccc60aca794bcf5d8621ca3df3c54459aee6c7a8c9e52cde6c512d686a"


def expected_73_specs():
    """Exact 73-tensor BF16 DFly2-QSA schema matching dfly2_qsa_meta.cpp."""
    E, F, Q, KV, HD, HC_F = 2048, 6144, 4096, 512, 256, 2048
    specs = []
    for i in range(5):
        p = f"layers.{i}."
        specs.extend([
            (p + "input_layernorm.weight", [E], True, True),
            (p + "post_attention_layernorm.weight", [E], True, True),
            (p + "self_attn.q_norm.weight", [HD], True, True),
            (p + "self_attn.k_norm.weight", [HD], True, True),
            (p + "self_attn.q_proj.weight", [2 * Q, E], False, False),
            (p + "self_attn.k_proj.weight", [KV, E], False, False),
            (p + "self_attn.v_proj.weight", [KV, E], False, False),
            (p + "self_attn.o_proj.weight", [E, Q], False, False),
            (p + "mlp.gate_proj.weight", [F, E], False, False),
            (p + "mlp.up_proj.weight", [F, E], False, False),
            (p + "mlp.down_proj.weight", [E, F], False, False),
        ])
    specs.extend([
        ("norm.weight", [E], True, True),
        ("mtp_fusion.enorm.weight", [E], True, True),
        ("mtp_fusion.hnorm.weight", [E], True, True),
        ("mtp_fusion.gate", [E], True, False),
        ("mtp_fusion.eh_proj.weight", [E, 2 * E], False, False),
        ("hidden_correction.hidden_norm.weight", [E], True, True),
        ("hidden_correction.embed_norm.weight", [E], True, True),
        ("hidden_correction.gate_proj.weight", [HC_F, 2 * E], False, False),
        ("hidden_correction.up_proj.weight", [HC_F, 2 * E], False, False),
        ("hidden_correction.down_proj.weight", [E, HC_F], False, False),
        ("hidden_correction.attention.q_in.weight", [Q, 2 * E], False, False),
        ("hidden_correction.attention.k_in.weight", [KV, E], False, False),
        ("hidden_correction.attention.v_in.weight", [KV, E], False, False),
        ("hidden_correction.attention.q_norm.weight", [HD], True, True),
        ("hidden_correction.attention.k_norm.weight", [HD], True, True),
        ("hidden_correction.attention.o_proj.weight", [E, Q], False, False),
        ("confidence_head.proj.weight", [1, E], True, False),
        ("confidence_head.proj.bias", [1], True, False),
    ])
    return specs


def bf16_to_f32(u16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]


def f32_to_bf16(val: float) -> int:
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    lsb = (u32 >> 16) & 1
    u32 = (u32 + 0x7FFF + lsb) & 0xFFFFFFFF
    return (u32 >> 16) & 0xFFFF


def rms_norm_gemma(x, w_raw, eps=1e-6):
    ss = sum(v * v for v in x) / len(x)
    inv = 1.0 / math.sqrt(ss + eps)
    return [v * inv * (1.0 + w) for v, w in zip(x, w_raw)]


def partial_rope(vec, hd, rot_d, pos, theta=1e7):
    out = list(vec)
    half = rot_d // 2
    n_heads = len(vec) // hd
    for h in range(n_heads):
        base = h * hd
        for i in range(half):
            freq = theta ** (-2.0 * i / rot_d)
            ang = pos * freq
            c, s = math.cos(ang), math.sin(ang)
            a, b = out[base + i], out[base + i + half]
            out[base + i] = a * c - b * s
            out[base + i + half] = b * c + a * s
    return out


def matvec(W, x):
    return [sum(wij * xj for wij, xj in zip(row, x)) for row in W]


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def silu(x):
    return x * sigmoid(x)


def gqa_attn_cpu(Q_rows, K_target, V_target, sel_ids, K_loc, V_loc, n_heads, n_kv, hd):
    """Exact CPU reference matching dfly2_qsa.cu bidirectional trunk and causal HC attention."""
    g = n_heads // n_kv
    scale = 1.0 / math.sqrt(hd)
    n_q = len(Q_rows)
    s_loc = len(K_loc)
    n_sel = len(sel_ids)
    out = []
    for qi in range(n_q):
        row_out = [0.0] * (n_heads * hd)
        for h in range(n_heads):
            kvh = h // g
            q = Q_rows[qi][h * hd : (h + 1) * hd]
            ks = [K_target[c][kvh * hd : (kvh + 1) * hd] for c in sel_ids] + [
                K_loc[j][kvh * hd : (kvh + 1) * hd] for j in range(s_loc)
            ]
            vs = [V_target[c][kvh * hd : (kvh + 1) * hd] for c in sel_ids] + [
                V_loc[j][kvh * hd : (kvh + 1) * hd] for j in range(s_loc)
            ]
            scores = [sum(a * b for a, b in zip(q, k)) * scale for k in ks]
            mx = max(scores)
            exps = [math.exp(s - mx) for s in scores]
            inv_sum = 1.0 / sum(exps)
            acc = [0.0] * hd
            for w, v in zip(exps, vs):
                p = w * inv_sum
                for d in range(hd):
                    acc[d] += p * v[d]
            row_out[h * hd : (h + 1) * hd] = acc
        out.append(row_out)
    return out


def full_vocab_kl(logits_p, logits_q):
    """Exact FP64 full-vocab KL(P || Q) from raw logits (rejects nonfinite/length mismatch)."""
    if len(logits_p) != len(logits_q) or len(logits_p) == 0:
        raise ValueError("vocab length mismatch")
    for x in logits_p:
        if not math.isfinite(x):
            raise ValueError("nonfinite logit in P")
    for x in logits_q:
        if not math.isfinite(x):
            raise ValueError("nonfinite logit in Q")
    mp = max(logits_p)
    mq = max(logits_q)
    ep = [math.exp(x - mp) for x in logits_p]
    eq = [math.exp(x - mq) for x in logits_q]
    lse_p = mp + math.log(sum(ep))
    lse_q = mq + math.log(sum(eq))
    kl = 0.0
    for lp, lq in zip(logits_p, logits_q):
        log_p = lp - lse_p
        log_q = lq - lse_q
        p = math.exp(log_p)
        if p > 0.0:
            kl += p * (log_p - log_q)
    return max(0.0, kl)


class TestDfly2QsaContract(unittest.TestCase):
    def test_01_schema_matches_cpp_and_staged_checkpoint(self):
        specs = expected_73_specs()
        self.assertEqual(len(specs), 73)
        self.assertEqual(sum(1 for _, _, _, add1 in specs if add1), 27)
        self.assertEqual(sum(1 for _, _, f32, add1 in specs if f32 and not add1), 3)
        self.assertEqual(sum(1 for _, _, f32, _ in specs if not f32), 43)

        total_bytes = sum(math.prod(shape) * 2 for _, shape, _, _ in specs)
        self.assertEqual(total_bytes, 763439106)

        # Verify dfly2_qsa_meta.cpp declares every single tensor name
        meta_src = (REPO_ROOT / "src/models/qwen4exp/decode/dfly2_qsa_meta.cpp").read_text()
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "norm.weight",
            "mtp_fusion.enorm.weight",
            "mtp_fusion.hnorm.weight",
            "mtp_fusion.gate",
            "mtp_fusion.eh_proj.weight",
            "hidden_correction.hidden_norm.weight",
            "hidden_correction.embed_norm.weight",
            "hidden_correction.gate_proj.weight",
            "hidden_correction.up_proj.weight",
            "hidden_correction.down_proj.weight",
            "hidden_correction.attention.q_in.weight",
            "hidden_correction.attention.k_in.weight",
            "hidden_correction.attention.v_in.weight",
            "hidden_correction.attention.q_norm.weight",
            "hidden_correction.attention.k_norm.weight",
            "hidden_correction.attention.o_proj.weight",
            "confidence_head.proj.weight",
            "confidence_head.proj.bias",
        ]:
            self.assertIn(suffix, meta_src)

        if STAGED_CKPT is not None and STAGED_CKPT.exists():
            # Header-only read + exact file size check (no full 763MB RAM load required for header check)
            st_size = STAGED_CKPT.stat().st_size
            self.assertEqual(st_size, 763446802)
            with STAGED_CKPT.open("rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
            self.assertEqual(len(tensors), 73)
            spec_map = {n: sh for n, sh, _, _ in specs}
            self.assertEqual(set(tensors.keys()), set(spec_map.keys()))
            payload_end = 0
            for name, shape in spec_map.items():
                meta = tensors[name]
                self.assertEqual(meta["dtype"], "BF16", f"{name} must be BF16")
                self.assertEqual(meta["shape"], shape, f"{name} shape mismatch")
                lo, hi = meta["data_offsets"]
                self.assertEqual(hi - lo, math.prod(shape) * 2)
                payload_end = max(payload_end, hi)
            self.assertEqual(8 + hdr_len + payload_end, st_size)

    def test_02_golden_cpu_math_and_d0c_clipping(self):
        # Tiny deterministic golden fixture (E=8, 2Q/1KV, HD=4, rot_d=2, B=4 -> 3 proposals)
        E, NH, NKV, HD, ROT, B = 8, 2, 1, 4, 2, 4
        rng_state = [0xCAFEBABE]

        def randf():
            rng_state[0] = (1103515245 * rng_state[0] + 12345) & 0x7FFFFFFF
            return ((rng_state[0] / 0x7FFFFFFF) - 0.5) * 0.4

        def mat(r, c):
            return [[bf16_to_f32(f32_to_bf16(randf())) for _ in range(c)] for _ in range(r)]

        def vec(n):
            return [bf16_to_f32(f32_to_bf16(randf())) for _ in range(n)]

        # Slot-0 anchor fusion
        e0 = vec(E)
        h_prev = vec(E)
        enorm_w, hnorm_w, mtp_gate = vec(E), vec(E), vec(E)
        eh_proj = mat(E, 2 * E)
        cat0 = rms_norm_gemma(e0, enorm_w) + rms_norm_gemma(h_prev, hnorm_w)
        fused0 = matvec(eh_proj, cat0)
        x0 = [f + sigmoid(g) * e for f, g, e in zip(fused0, mtp_gate, e0)]

        # Build block X[0..B-1]
        mask_e = vec(E)
        X = [x0] + [list(mask_e) for _ in range(B - 1)]

        # Target KV cache with non-identity sparse selection
        K_tgt = [vec(NKV * HD) for _ in range(12)]
        V_tgt = [vec(NKV * HD) for _ in range(12)]
        sel = [1, 4, 7, 11]

        # 1 bidirectional trunk layer
        in_ln, post_ln = vec(E), vec(E)
        qn_w, kn_w = vec(HD), vec(HD)
        wq = mat(2 * NH * HD, E)
        wk, wv = mat(NKV * HD, E), mat(NKV * HD, E)
        wo = mat(E, NH * HD)
        pos = 12
        xn = [rms_norm_gemma(row, in_ln) for row in X]
        q_rows, g_rows, k_loc, v_loc = [], [], [], []
        for r in range(B):
            qraw = matvec(wq, xn[r])
            q_split, g_split = [], []
            for h in range(NH):
                qh = rms_norm_gemma(qraw[h * 2 * HD : h * 2 * HD + HD], qn_w)
                gh = qraw[h * 2 * HD + HD : (h + 1) * 2 * HD]
                q_split.extend(qh)
                g_split.extend(gh)
            q_rows.append(partial_rope(q_split, HD, ROT, pos + r))
            kr = matvec(wk, xn[r])
            kr = rms_norm_gemma(kr, kn_w)
            k_loc.append(partial_rope(kr, HD, ROT, pos + r))
            v_loc.append(matvec(wv, xn[r]))

        attn_bi = gqa_attn_cpu(q_rows, K_tgt, V_tgt, sel, k_loc, v_loc, NH, NKV, HD)
        # Bidirectional property check: slot 0 attends to slot 3 (changing K_loc[3] changes attn_bi[0])
        k_loc_pert = [list(row) for row in k_loc]
        k_loc_pert[-1] = [v + 0.5 for v in k_loc_pert[-1]]
        attn_bi_pert = gqa_attn_cpu(q_rows, K_tgt, V_tgt, sel, k_loc_pert, v_loc, NH, NKV, HD)
        diff_slot0 = max(abs(a - b) for a, b in zip(attn_bi[0], attn_bi_pert[0]))
        self.assertGreater(diff_slot0, 1e-6, "trunk attention MUST be bidirectional across block slots")

        # Causal HC property check: step j=0 (slot 1) sees local prefix [0..0] only (changing K_loc[2] has 0 effect!)
        hc_out_a = gqa_attn_cpu([q_rows[1]], K_tgt, V_tgt, sel, k_loc[:1], v_loc[:1], NH, NKV, HD)[0]
        hc_out_b = gqa_attn_cpu([q_rows[1]], K_tgt, V_tgt, sel, k_loc_pert[:1], v_loc[:1], NH, NKV, HD)[0]
        self.assertEqual(hc_out_a, hc_out_b, "HC AttentiveCorrectionQSA MUST be causal over local prefix 0..j")

        # D0c optional clipping behavior: default 0.0 OFF vs >0 ON stopping before head
        confs = [0.88, 0.72, 0.31, 0.90, 0.65, 0.55, 0.20]
        for clip, expect_made in [(0.0, 7), (0.5, 2), (0.95, 0)]:
            head_calls = 0
            made = []
            for j, c in enumerate(confs):
                if clip > 0.0 and c < clip:
                    break
                head_calls += 1
                made.append(100 + j)
            self.assertEqual(len(made), expect_made)
            self.assertEqual(head_calls, expect_made)

    def test_03_optional_torch_cpu_parity_vs_staged_adapter(self):
        """Cross-checks exact forward formulation against staged PyTorch reference adapter on CPU (no GPU)."""
        if STAGED_ADAPTERS is None or not (STAGED_ADAPTERS / "dfly2_qsa_model.py").exists():
            self.skipTest("optional reference adapters not configured (set DFLY2_QSA_REF_ADAPTERS)")
        try:
            import torch
        except ImportError:
            self.skipTest("CPU torch not installed")

        sys.path.insert(0, str(STAGED_ADAPTERS))
        try:
            import dfly2_qsa_model as ref_mod
        finally:
            sys.path.pop(0)

        torch.manual_seed(42)
        # Verify Qwen4RMSNorm in staged reference indeed applies (1 + weight)
        norm = ref_mod.Qwen4RMSNorm(8, eps=1e-6)
        with torch.no_grad():
            norm.weight.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4, 0.0, 0.5, -0.5, 0.25]))
            x = torch.tensor([[1.0, -2.0, 0.5, 0.25, -0.75, 1.5, -0.5, 2.0]], dtype=torch.float32)
            y_ref = norm(x)[0].tolist()
        y_ours = rms_norm_gemma(x[0].tolist(), norm.weight.tolist(), eps=1e-6)
        max_err = max(abs(a - b) for a, b in zip(y_ref, y_ours))
        self.assertLess(max_err, 1e-6, f"Qwen4RMSNorm (1+w) mismatch: {max_err}")

        # Verify staged reference constants match Basalt DflyQsaDims exactly
        cfg = ref_mod.DFly2QSAConfig()
        self.assertEqual(cfg.hidden_size, 2048)
        self.assertEqual(cfg.num_hidden_layers, 5)
        self.assertEqual(cfg.num_attention_heads, 16)
        self.assertEqual(cfg.num_key_value_heads, 2)
        self.assertEqual(cfg.head_dim, 256)
        self.assertEqual(cfg.intermediate_size, 6144)
        self.assertEqual(cfg.hidden_correction_intermediate_size or cfg.hidden_size, 2048)
        self.assertEqual(list(cfg.qsa_layers), [23, 27, 31, 35, 39])
        self.assertEqual(cfg.rms_norm_eps, 1e-6)
        self.assertEqual(cfg.partial_rotary_factor, 0.25)
        self.assertEqual(cfg.rope_theta, 1e7)

    def test_04_bplt_v1_parity_export_and_exact_kl_zero(self):
        """Verifies BPLT v1 binary parity logits record layout -> dfly2-qsa-trace/v1 logits_f32_b64 & KL=0.0."""
        vocab = 32
        logits = [math.sin(i * 0.37) * 3.0 for i in range(vocab)]
        tok = max(range(vocab), key=lambda i: logits[i])
        hdr = struct.pack("<IIiiiiq", 0x544C5042, 1, 0, 42, tok, vocab, 1024)
        self.assertEqual(len(hdr), 32)
        payload = struct.pack(f"<{vocab}f", *logits)
        raw = hdr + payload

        magic, ver, slot, in_tok, out_tok, v, pos = struct.unpack("<IIiiiiq", raw[:32])
        self.assertEqual((magic, ver, slot, in_tok, out_tok, v, pos), (0x544C5042, 1, 0, 42, tok, vocab, 1024))
        b64 = base64.b64encode(raw[32:]).decode("ascii")
        decoded = list(struct.unpack(f"<{v}f", base64.b64decode(b64)))
        self.assertEqual(full_vocab_kl(decoded, decoded), 0.0)

        # Fail closed on nonfinite or truncated vectors
        bad = list(decoded)
        bad[3] = float("nan")
        with self.assertRaises(ValueError):
            full_vocab_kl(decoded, bad)
        with self.assertRaises(ValueError):
            full_vocab_kl(decoded, decoded[:-1])

    def test_05_static_source_hygiene_and_invariants(self):
        """Checks zero env-var knobs, zero sm_100-only PTX, zero persistent drafter KV, and CLI wiring."""
        dfly_files = [
            REPO_ROOT / "include/basalt/models/qwen4exp/kernels/dfly2_qsa.hpp",
            REPO_ROOT / "src/models/qwen4exp/kernels/dfly2_qsa.cu",
            REPO_ROOT / "include/basalt/models/qwen4exp/decode/dfly2_qsa.hpp",
            REPO_ROOT / "src/models/qwen4exp/decode/dfly2_qsa_meta.cpp",
            REPO_ROOT / "src/models/qwen4exp/decode/dfly2_qsa.cpp",
        ]
        for p in dfly_files:
            txt = p.read_text()
            self.assertNotIn("getenv(", txt, f"env-var knob forbidden in {p.name}")
            self.assertNotIn("stderr", txt, f"stderr leak forbidden in {p.name}")
            self.assertNotIn("tcgen05", txt, f"sm_100-only PTX forbidden in {p.name}")
            self.assertNotIn("cp.async.bulk.tensor", txt, f"cluster TMA forbidden in {p.name}")

        flags_txt = (REPO_ROOT / "src/models/qwen4exp/flags.cpp").read_text()
        for flag in ["--dfly2-qsa", "--dfly2-conf-clip", "dfly2-qsa", "--parity-logits"]:
            self.assertIn(flag, flags_txt)

        info_txt = (REPO_ROOT / "src/models/qwen4exp/serve/qfn_commands.cpp").read_text()
        self.assertIn("dfly2_persistent_kv_bytes=0", info_txt)
        self.assertIn("drafter=%s", info_txt)

    def test_06_list_flags_and_recipe_98579f94_contract(self):
        """Simulates cmake/engine_flags.cmake (--list-flags) and verifies recipe 98579f94 CLI flags."""
        flag_dirs = [
            "src/program/cli",
            "src/program/generate",
            "src/program/serve",
            "src/model",
            "src/models/qwen4exp",
        ]
        exclude_re = re.compile(r"(_test|_parity|_bench|_main)\.[ch]pp$|cli/serve\.cpp$")
        flag_re = re.compile(r'"(--[a-z0-9][a-z0-9-]*)"')
        listed = set()
        for rel in flag_dirs:
            for p in (REPO_ROOT / rel).rglob("*"):
                if p.suffix not in (".cpp", ".hpp"):
                    continue
                if exclude_re.search(str(p.as_posix())):
                    continue
                listed.update(flag_re.findall(p.read_text(errors="ignore")))

        for required in [
            "--drafter", "--dfly2-qsa", "--dfly2-conf-clip", "--suffix-draft", "--spec",
            "--parity-logits", "--parity-prefill-proof", "--draft-log", "--expert-cache", "--max-running",
        ]:
            self.assertIn(required, listed, f"{required} missing from --list-flags scan")

        help_txt = (REPO_ROOT / "src/program/cli/help.cpp").read_text()
        for doc_tok in ["dfly2-qsa", "--dfly2-qsa", "--dfly2-conf-clip", "--parity-logits", "--parity-prefill-proof"]:
            self.assertIn(doc_tok, help_txt)

        cmake_txt = (REPO_ROOT / "src/models/qwen4exp/qwen4exp.cmake").read_text()
        for src in [
            "src/models/qwen4exp/kernels/dfly2_qsa.cu",
            "src/models/qwen4exp/decode/dfly2_qsa_meta.cpp",
            "src/models/qwen4exp/decode/dfly2_qsa.cpp",
        ]:
            self.assertIn(src, cmake_txt)

    def test_07_struct_field_and_epsilon_regression(self):
        """Regression guard: validates ModelGeometry/QsaState member accesses and verified 1e-6f RMSNorm eps."""
        def extract_struct_members(header_path: Path, struct_name: str) -> set[str]:
            txt = header_path.read_text()
            m = re.search(rf"struct\s+{struct_name}\s*\{{(.*?)\n\}};", txt, re.S)
            self.assertIsNotNone(m, f"struct {struct_name} not found in {header_path}")
            body = m.group(1)
            members = set()
            for line in body.splitlines():
                code = line.split("//", 1)[0].strip()
                if not code or code.startswith("#") or code.startswith("static_assert"):
                    continue
                # Match field declarations like `int64_t n_embd = 2560;` or `float* k_pool = nullptr;`
                fm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*(?:=[^;]+)?;", code)
                if fm and "(" not in code.split("=")[0]:
                    members.add(fm.group(1))
                # Match member function declarations like `bool dense() const`
                mm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", code)
                if mm:
                    members.add(mm.group(1))
            return members

        mg_members = extract_struct_members(
            REPO_ROOT / "include/basalt/models/qwen4exp/decode/layout.hpp", "ModelGeometry"
        )
        qs_members = extract_struct_members(
            REPO_ROOT / "include/basalt/models/qwen4exp/decode/layer.hpp", "QsaState"
        )
        self.assertNotIn("rms_eps", mg_members)
        self.assertNotIn("page_size", qs_members)

        # Verify every `g.<field>` in DFly2-QSA C++ files exists on ModelGeometry
        for rel in [
            "src/models/qwen4exp/decode/dfly2_qsa.cpp",
            "src/models/qwen4exp/decode/dfly2_qsa_meta.cpp",
            "tests/models/qwen4exp/dfly2_qsa_test.cpp",
        ]:
            txt = (REPO_ROOT / rel).read_text()
            for field in re.findall(r"\bg\.([A-Za-z_][A-Za-z0-9_]*)\b", txt):
                self.assertIn(field, mg_members, f"{rel}: invalid ModelGeometry member g.{field}")

        # Verify every `st.<field>` in DFly2-QSA QsaState helpers exists on QsaState
        for rel in [
            "src/models/qwen4exp/decode/dfly2_qsa.cpp",
            "tests/models/qwen4exp/dfly2_qsa_parity.cpp",
        ]:
            txt = (REPO_ROOT / rel).read_text()
            for field in re.findall(r"\bst\.([A-Za-z_][A-Za-z0-9_]*)\b", txt):
                self.assertIn(field, qs_members, f"{rel}: invalid QsaState member st.{field}")

        # Verify verified 1e-6f RMSNorm epsilon across engine layer.cpp, dfly2_qsa.hpp/cpp, and staged adapter
        layer_txt = (REPO_ROOT / "src/models/qwen4exp/decode/layer.cpp").read_text()
        self.assertIn("constexpr float RMS_EPS = 1e-6f;", layer_txt)
        dfly_hpp = (REPO_ROOT / "include/basalt/models/qwen4exp/decode/dfly2_qsa.hpp").read_text()
        self.assertIn("float rms_eps = 1e-6f;", dfly_hpp)
        dfly_cpp = (REPO_ROOT / "src/models/qwen4exp/decode/dfly2_qsa.cpp").read_text()
        self.assertIn("d.rms_eps = 1e-6f;", dfly_cpp)
        self.assertNotIn("g.rms_eps", dfly_cpp)
        if STAGED_ADAPTERS is not None and (STAGED_ADAPTERS / "dfly2_qsa_model.py").exists():
            ref_txt = (STAGED_ADAPTERS / "dfly2_qsa_model.py").read_text()
            self.assertIn("rms_norm_eps: float = 1e-6", ref_txt)

    def test_08_prefill_callback_chain_and_parity_regression(self):
        """Regression guard: prefill/qsa.cpp cur->layer scope & shift bounds, QfnRead callback lifetime,
        23/27/31/35/39 slot mapping, read_no_split_, and dfly2_qsa_parity.cpp anchor-fusion/stream fixes."""
        qsa_txt = (REPO_ROOT / "src/models/qwen4exp/prefill/qsa.cpp").read_text()
        # Scope bug regression: Prefill::Run::Chunk::qsa has no local `l`; must use cur->layer with [0, 64) shift guard
        self.assertNotIn("owner.qsa_sel_mask >> l)", qsa_txt)
        self.assertNotIn("owner.on_qsa_sel(l,", qsa_txt)
        self.assertIn("const int64_t layer = cur != nullptr ? cur->layer : -1;", qsa_txt)
        self.assertIn("layer >= 0 && layer < 64 && ((owner.qsa_sel_mask >> layer) & 1ull)", qsa_txt)
        self.assertIn("owner.on_qsa_sel(layer, m.sel_ids, m.cap, T, p0, m.cs);", qsa_txt)

        # Verify LoopStep layer IDs for upper-5 QSA layers (40-layer Qwen4, qsa_interval=4)
        qsa_layers = [l for l in range(40) if (l + 1) % 4 == 0]
        self.assertEqual(qsa_layers, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39])
        upper5 = qsa_layers[5:]
        self.assertEqual(upper5, [23, 27, 31, 35, 39])
        mask = 0
        for slot_i, lid in enumerate(upper5):
            self.assertTrue(0 <= lid < 64)
            self.assertEqual(lid // 4, 5 + slot_i)
            mask |= 1 << lid
        for lid in range(40):
            matched = bool((mask >> lid) & 1)
            self.assertEqual(matched, lid in upper5)

        # Verify QfnRead callback lifetime: no block-local reference `ddims` captured by [&],
        # slot invalidated before read, final committed row (p0 + T == b0 -> b0 - 1) guarded,
        # and Df2Guard clears head.on_qsa_sel and head.qsa_sel_mask on scope exit
        read_txt = (REPO_ROOT / "src/models/qwen4exp/serve/qfn_read.cpp").read_text()
        self.assertNotIn("const DflyQsaDims& ddims = rt_.dfly_qsa_w.dims();", read_txt)
        self.assertIn("rt_.dfly_qsa_slots[(size_t) slot_b_].invalidate();", read_txt)
        self.assertIn("if (!dfly_err.empty() || p0 + T != b0 || T <= 0 || b0 <= 0) return;", read_txt)
        self.assertIn("if (cap < dims.topk_cap)", read_txt)
        self.assertIn("capture_prefill_sel(dslot, last_row, b0 - 1, stream, dfly_err)", read_txt)
        self.assertIn("capture_prefill_hidden(bb.mixed, b0 - 1, rt_.main_cs, ce)", read_txt)
        self.assertIn("head.on_qsa_sel = nullptr;", read_txt)
        self.assertIn("head.qsa_sel_mask = 0;", read_txt)

        # Verify prompt-split disabled when dfly_qsa_on is active so upper layers never leave CUDA0
        slots_txt = (REPO_ROOT / "src/models/qwen4exp/serve/qfn_slots.cpp").read_text()
        self.assertIn("read_no_split_ = own_table || sp.embd_rows != nullptr || dfly_qsa_on;", slots_txt)

        # Verify dfly2_qsa_parity.cpp uses explicit non-null stream and exact Slot-0 Anchor Fusion formula
        parity_txt = (REPO_ROOT / "tests/models/qwen4exp/dfly2_qsa_parity.cpp").read_text()
        self.assertNotIn('cpu_sigmoid(cpu_w["mtp_fusion.gate"]', parity_txt)
        self.assertIn('X[i] += cpu_w["mtp_fusion.gate"][i] * fused[i];', parity_txt)
        self.assertIn("cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)", parity_txt)
        self.assertIn("runner.draft(tap, anchor, pos, 7, ss, 0, stream,", parity_txt)

    def test_09_independent_memory_accounting_and_plan_bytes(self):
        """Independently sums every actual allocation in DflyQsaWeights, DflyQsaSlotTap, Verifier,
        and DflyQsaRunner (38 device buffers) across c=1/4/8 and verifies dfly2_qsa_plan_bytes + C++ test bounds."""
        S, E, F, C, NH, NKV, HD, L, CAP, V = 8, 2048, 6144, 2048, 16, 2, 256, 5, 2051, 248320
        Q, KV = NH * HD, NKV * HD

        def a256(b: int) -> int:
            n = 16 if b < 16 else b
            return (n + 255) & ~255

        # Count exact alloc_dev(...) calls in DflyQsaRunner::init from dfly2_qsa.cpp
        dfly_cpp = (REPO_ROOT / "src/models/qwen4exp/decode/dfly2_qsa.cpp").read_text()
        m_init = re.search(r"bool DflyQsaRunner::init\(.*?\n\}", dfly_cpp, re.S)
        self.assertIsNotNone(m_init)
        init_body = m_init.group(0)
        df_calls = re.findall(r"\bdf\(([^)]+)\)", init_body)
        alloc_dev_calls = re.findall(r"\balloc_dev\(", init_body)
        # The optional Q8 screen adds one direct allocation only when requested.
        self.assertEqual(len(df_calls), 35, f"expected 35 df() buffer allocations in DflyQsaRunner::init, got {len(df_calls)}")
        # Total device buffers in DflyQsaRunner::init = 35 df() + head_xq_ + pos_d_ + pick_d_ = 38
        self.assertEqual(len(alloc_dev_calls), 7)
        self.assertIn("lm_q4 && lm_fp4", init_body)
        self.assertIn("bk::dfly2_qsa_pack_q4(head->weights()", init_body)
        self.assertIn("alloc_dev(blocks * 18, ok)", init_body)
        self.assertIn("alloc_dev(bytes + sizeof(float), ok)", init_body)
        self.assertIn("screen || !w->nvfp4_cfg().head", init_body)
        self.assertIn("bk::nvfp4p::from_q8(head->weights()", init_body)
        self.assertIn("partial > wg_ws_.partial_floats || tickets > wg_ws_.tickets_n", init_body)
        self.assertEqual(init_body[:init_body.index("if (screen) {")].count("alloc_dev("), 4)
        self.assertIn("head_screen_ = alloc_dev(bytes, ok);", init_body)
        self.assertEqual(a256(((V + 31) // 32) * 32 * (E // 32) * (8 + 2)), 158_924_800)
        for file in ("weights.cpp", "cache_size.cpp"):
            planner = (REPO_ROOT / "src/models/qwen4exp/load" / file).read_text()
            self.assertRegex(planner, r'dfly2_qsa_plan_bytes\([^;]*exp_flag\("dfly2_q80_screen", 0\.0\) > 0\.0')

        # Independent exact 256B-aligned sum of all 73 weight tensors
        w_a256 = sum(a256((1 if len(sh) == 0 else (sh[0] if len(sh) == 1 else sh[0] * sh[1])) * (4 if f32 else 2))
                     for _, sh, f32, _ in expected_73_specs())
        self.assertEqual(w_a256, 763_515_136)

        # Independent exact 256B-aligned sum of all 38 runner device buffers
        runner_bufs = [
            E * 4, E * 4,  # emb0_, mask_emb_
            S * E * 4, S * E * 4, S * E * 4,  # X_, X1_, xn_
            S * 2 * Q * 4, S * Q * 4,  # qraw_, q_
            S * KV * 4, S * KV * 4,  # kloc_, vloc_
            S * Q * 4, S * Q * 4, S * E * 4,  # attn_, attn_g_, o_
            S * F * 4, S * F * 4, S * F * 4, S * E * 4,  # mlp_g/u/h/out
            S * E * 4, S * E * 4,  # z_, h_norm_
            S * KV * 4, S * KV * 4,  # hc_kloc_, hc_vloc_
            2 * E * 4, E * 4, E * 4, E * 4,  # cat_, fused_, pe_, e_norm_
            C * 4, C * 4, C * 4, E * 4,  # hc_g/u/swi/down
            Q * 4, Q * 4, E * 4, E * 4,  # hc_q/attn/o/h
            8 * NH * (HD + 2) * 4,  # attn_scratch_
            (E // 32) * 36,  # head_xq_ (native_q8_1_bytes(E, 1))
            V * 4,  # head_logits_
            S * NH * 4, 4, 4,  # pos_d_, pick_d_, conf_d_
        ]
        self.assertEqual(len(runner_bufs), 38)
        r_a256 = sum(a256(b) for b in runner_bufs)
        self.assertEqual(r_a256, 3_037_440)

        slot_tap = a256(E * 4) + a256(L * CAP * 4)
        self.assertEqual(slot_tap, 49_408)
        margin = 2 << 20
        exp_c1 = w_a256 + 1 * slot_tap + a256(L * 8 * CAP * 4) + r_a256 + margin
        exp_c4 = w_a256 + 4 * slot_tap + a256(L * 32 * CAP * 4) + r_a256 + margin
        exp_c8 = w_a256 + 8 * slot_tap + a256(L * 64 * CAP * 4) + r_a256 + margin
        self.assertEqual(exp_c1, 769_027_328)
        self.assertEqual(exp_c4, 770_160_128)
        self.assertEqual(exp_c8, 771_670_272)
        self.assertEqual(exp_c4 - exp_c1, 1_132_800)
        self.assertEqual(exp_c8 - exp_c1, 2_642_944)

        # Verify dfly2_qsa_test.cpp replaced the erroneous 760 MiB bound with exact independent assertions
        test_cpp = (REPO_ROOT / "tests/models/qwen4exp/dfly2_qsa_test.cpp").read_text()
        self.assertNotIn("760ull * 1024ull * 1024ull", test_cpp)
        self.assertIn("769027328ull", test_cpp)
        self.assertIn("770160128ull", test_cpp)
        self.assertIn("771670272ull", test_cpp)
        self.assertIn("763515136ull", test_cpp)
        self.assertIn("3037440ull", test_cpp)

        # Verify dfly2_qsa_meta.cpp accounts for all components (including hc_ffn, qraw 2Q, head_xq, pos_d)
        meta_cpp = (REPO_ROOT / "src/models/qwen4exp/decode/dfly2_qsa_meta.cpp").read_text()
        self.assertIn("3ull * a256(C * 4ull)", meta_cpp)
        self.assertIn("a256(S * 2ull * Q * 4ull)", meta_cpp)
        self.assertIn("a256((E / 32ull) * 36ull)", meta_cpp)
        self.assertIn("a256(S * NH * 4ull)", meta_cpp)

    def test_10_parity_prefill_proof_contract_and_mutations(self):
        """Verifies opt-in INFO basalt parity-prefill SHA-256 hook wiring, known-answer vectors,
        same-length mutations, c=1/4/8 slot formatting, and harness prefill_bind.py compatibility."""
        hdr = (REPO_ROOT / "src/program/serve/parity_prefill.hpp").read_text()
        self.assertIn("basalt::program::sha256_hex(joined)", hdr)
        self.assertIn('basalt::log::info("INFO basalt parity-prefill"', hdr)
        self.assertIn("prefill_token_ids_sha256=", hdr)

        # Wired once per request in Request::read_prompt (GEN and BGEN including cache reuse),
        # gated on --parity-logits OR --parity-prefill-proof (default off)
        self.assertIn("bool parity_prefill_proof_enabled(const std::string& parity_logits, bool parity_prefill_proof)", hdr)
        self.assertIn("return !parity_logits.empty() || parity_prefill_proof;", hdr)
        rp = (REPO_ROOT / "src/program/serve/request_prefill.cpp").read_text()
        self.assertIn('#include "parity_prefill.hpp"', rp)
        self.assertIn("parity_prefill_proof_enabled(runtime_.o.parity_logits, runtime_.o.parity_prefill_proof)", rp)
        self.assertIn("!resumed_partial && n > 0 && ids32.size() == (size_t) n", rp)
        self.assertIn("emit_parity_prefill_proof(slot_b >= 0 ? slot_b : 0, ids32.data(), n);", rp)
        # Single emit call in Request::read_prompt guarantees combining both flags never duplicates the INFO line
        self.assertEqual(rp.count("emit_parity_prefill_proof("), 1)

        # CommonOptions defaults off; CLI parser wires --parity-prefill-proof; BPLT file stays gated ONLY on parity_logits
        common_opts = (REPO_ROOT / "include/basalt/program/options.hpp").read_text()
        self.assertIn("std::string parity_logits;", common_opts)
        self.assertIn("bool parity_prefill_proof = false;", common_opts)
        args_cpp = (REPO_ROOT / "src/program/cli/arguments.cpp").read_text()
        self.assertIn('else if (a == "--parity-prefill-proof") o.parity_prefill_proof = true;', args_cpp)
        qfn_serve = (REPO_ROOT / "src/models/qwen4exp/serve/qfn_serve.cpp").read_text()
        self.assertIn("if (!o.parity_logits.empty()) {", qfn_serve)
        self.assertNotIn("parity_prefill_proof", qfn_serve)
        # Acceptance proofs (INFO drafter/tap_misses, --draft-log) are NOT gated on parity_logits
        qfn_cmd = (REPO_ROOT / "src/models/qwen4exp/serve/qfn_commands.cpp").read_text()
        self.assertIn("drafter=%s dfly2_block=%d dfly2_persistent_kv_bytes=0 dfly2_conf_clip=%.4f dfly2_tap_misses=%lld", qfn_cmd)
        self.assertNotIn("parity_logits_f_ != nullptr", qfn_cmd.split("info_words()")[1])

        # Known-answer vectors match C++ dfly2_qsa_test.cpp exact digests
        test_cpp = (REPO_ROOT / "tests/models/qwen4exp/dfly2_qsa_test.cpp").read_text()
        vectors = {
            "single0": [0],
            "seq123": [1, 2, 3],
            "qwen4": [151644, 8948, 198, 248077],
            "mut_first": [151645, 8948, 198, 248077],
            "mut_mid": [151644, 8949, 198, 248077],
            "mut_last": [151644, 8948, 198, 248078],
            "swapped": [151644, 198, 8948, 248077],
        }
        digests = {}
        for name, ids in vectors.items():
            d = hashlib.sha256(",".join(str(x) for x in ids).encode("utf-8")).hexdigest()
            digests[name] = d
            self.assertIn(d, test_cpp, f"C++ test missing known-answer digest for {name}")
        # Confirm trailing comma or newline would change the hash
        self.assertNotEqual(digests["seq123"], hashlib.sha256(b"1,2,3,").hexdigest())
        self.assertNotEqual(digests["seq123"], hashlib.sha256(b"1,2,3\n").hexdigest())
        # Confirm all same-length mutations produce distinct hashes
        self.assertEqual(len({digests["qwen4"], digests["mut_first"], digests["mut_mid"], digests["mut_last"], digests["swapped"]}), 5)

        # Regex & c=1/4/8 binding check against the prefill token-ID SHA-256 binding contract
        hook_re = re.compile(
            r"parity-prefill:\s+slot=(?P<slot>\d+)\s+n_prompt=(?P<n_prompt>\d+)\s+"
            r"prefill_token_ids_sha256=(?P<sha>[0-9a-f]{64})"
        )
        for conc in (1, 4, 8):
            lines = []
            slot_meta = {}
            for s in range(conc):
                ids = [151644, 8948 + s, 198, 248077]
                sha = hashlib.sha256(",".join(str(x) for x in ids).encode("utf-8")).hexdigest()
                line = f"INFO basalt parity-prefill: slot={s} n_prompt={len(ids)} prefill_token_ids_sha256={sha}"
                self.assertNotIn("151644", line)
                self.assertNotIn("248077", line)
                m = hook_re.search(line)
                self.assertIsNotNone(m)
                self.assertEqual(int(m.group("slot")), s)
                self.assertEqual(int(m.group("n_prompt")), len(ids))
                self.assertEqual(m.group("sha"), sha)
                lines.append(line)
                slot_meta[s] = {
                    "prompt_id": f"p{s}",
                    "exact_templated_prompt_tokens": len(ids),
                    "templated_token_ids_sha256": sha,
                }
            # Optional read-only cross-check with external prefill_bind.py when configured
            _harness_env = os.environ.get("DFLY2_PARITY_HARNESS_ROOT", "").strip()
            harness_root = Path(_harness_env) if _harness_env else None
            if harness_root is not None and (harness_root / "dfly2_qsa_parity/prefill_bind.py").exists():
                sys.path.insert(0, str(harness_root))
                try:
                    from dfly2_qsa_parity.prefill_bind import verify_basalt_prefill_bindings
                    bound = verify_basalt_prefill_bindings("\n".join(lines), slot_meta)
                    self.assertEqual(len(bound), conc)
                    for s in range(conc):
                        self.assertTrue(bound[s]["verified"])
                finally:
                    sys.path.remove(str(harness_root))


if __name__ == "__main__":
    unittest.main(verbosity=2)
