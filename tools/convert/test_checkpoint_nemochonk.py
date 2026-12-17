"""CPU unit tests for NemoChonk converter, Tekken v15 tokenizer, and Mistral dialect/parser."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "tools"), str(ROOT / "tools" / "convert")):
    if p not in sys.path:
        sys.path.insert(0, p)

import checkpoint_nemochonk as N
from gguf_reader import GGUFFile
from model_file import ModelFile
from serve.models import dialect_for
from serve.models.nemochonk import DEFAULT_SAMPLING, NemoChonk, NemoChonkParser, NemoChonkTemplate
from tools.tokenizer import TekkenV15Tokenizer

REAL_CKPT = pathlib.Path("/data/models/NemoChonk-Nano-95B-A7B-Preview")
REF_VLLM = pathlib.Path("/home/lasse/Work/runs/nemochonk-95b-20261217/ref-vllm")


def test_hybrid_pattern_72_to_40_blocks():
    pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    assert len(pattern) == 72
    blocks = N.parse_hybrid_pattern(pattern)
    assert len(blocks) == 40
    assert sum(b.mixer_type == "gdp" for b in blocks) == 32
    assert sum(b.mixer_type == "dsa" for b in blocks) == 8
    assert sum(b.ffn_type == "dense" for b in blocks) == 4
    assert sum(b.ffn_type == "moe" for b in blocks) == 28
    assert sum(b.ffn_type == "none" for b in blocks) == 8

    # Verify exact 44 safetensors layers.<id> IDs
    slot_ids = sorted(
        {b.mixer_slot for b in blocks} | {b.dense_ffn_slot for b in blocks if b.dense_ffn_slot is not None}
    )
    assert len(slot_ids) == 44
    assert [b.block_idx for b in blocks if b.ffn_type == "dense"] == [0, 1, 38, 39]
    assert [b.mixer_slot for b in blocks if b.mixer_type == "dsa"] == [5, 12, 21, 30, 39, 48, 57, 64]
    assert [b.block_idx for b in blocks if b.ffn_type == "none"] == [2, 6, 11, 16, 21, 26, 31, 35]


def test_mxfp4_repack_bit_exact_against_ref_vllm():
    import importlib.util
    import torch

    spec = importlib.util.spec_from_file_location(
        "ref_mxfp4", str(REF_VLLM / "tests" / "quantization" / "reference_mxfp4.py")
    )
    ref_mxfp4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mxfp4)

    rng = np.random.default_rng(42)
    rows, cols = 64, 768
    codes = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
    scales = rng.integers(110, 130, size=(rows, cols // 32), dtype=np.uint8)

    packed = N.mxfp4_repack_ocp_to_ggml(codes, scales)
    assert packed.size == rows * (cols // 32) * 17
    deq_ggml = N.mxfp4_dequant_ggml(packed, cols)
    deq_ref = ref_mxfp4.dq_mxfp4_torch(
        torch.from_numpy(codes), torch.from_numpy(scales), torch.bfloat16
    ).float().numpy()
    np.testing.assert_array_equal(deq_ggml, deq_ref)

    # Also verify exact blob byte size for NemoChonk routed experts (768 <-> 4096)
    assert N.mxfp4_expert_blob_bytes(768, 4096) == 3_342_336


@pytest.mark.skipif(not REAL_CKPT.is_dir(), reason="real checkpoint not present")
def test_real_checkpoint_mxfp4_and_mxfp8_packing():
    import importlib.util
    import torch
    from tools.nemochonk_golden_capture import dequantize_mxfp8, quantize_weight_to_mxfp8

    spec = importlib.util.spec_from_file_location(
        "ref_mxfp4_real", str(REF_VLLM / "tests" / "quantization" / "reference_mxfp4.py")
    )
    ref_mxfp4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref_mxfp4)

    ck = N.NemoChonkCheckpoint(REAL_CKPT)
    assert N.is_nemochonk_checkpoint(REAL_CKPT)
    assert len(ck.blocks) == 40

    # Real MXFP4 expert bit-exactness
    w1_c = ck.read_array("layers.5.experts.0.w1.weight")
    w1_s = ck.read_array("layers.5.experts.0.w1.weight_scale")
    packed = N.mxfp4_repack_ocp_to_ggml(w1_c, w1_s)
    deq_basalt = N.mxfp4_dequant_ggml(packed, 768)
    deq_ref = ref_mxfp4.dq_mxfp4_torch(
        torch.from_numpy(w1_c.copy()), torch.from_numpy(w1_s.copy()), torch.bfloat16
    ).float().numpy()
    np.testing.assert_array_equal(deq_basalt, deq_ref)

    # Real MXFP8 weight packing bit-exactness (first 128 rows of layers.5.attention.wq)
    wq_u16 = ck.read_array("layers.5.attention.wq.weight")[:128]
    qs_f32 = ck.read_array("layers.5.attention.wq.qscale_weight")[:128]
    packed_mx8 = N.pack_bf16_qscale_to_mxfp8(wq_u16, qs_f32)
    deq_np = N.mxfp8_dequant_ggml(packed_mx8, 3072)

    wq_t = torch.from_numpy(wq_u16.copy()).view(torch.bfloat16)
    qs_t = torch.from_numpy(qs_f32.copy())
    qw_t, ew_t = quantize_weight_to_mxfp8(wq_t, qs_t)
    deq_t = dequantize_mxfp8(qw_t, ew_t).numpy()
    np.testing.assert_allclose(deq_np, deq_t, rtol=0, atol=1e-6)


def test_synthetic_pack_roundtrip_and_vision_separability(tmp_path: pathlib.Path):
    from safetensors.numpy import save_file

    ck_dir = tmp_path / "mini_ckpt"
    ck_dir.mkdir()
    # Mini 2-block NemoChonk: "M-*E" -> block 0 = GDP+Dense (slots 0,1), block 1 = DSA+MoE (slot 2)
    D, H_ff, L_dim, E_ff, V = 128, 128, 64, 128, 64
    n_exp = 2
    params = {
        "dim": D,
        "n_layers": 4,
        "head_dim": 64,
        "hidden_dim": H_ff,
        "n_heads": 2,
        "n_kv_heads": 1,
        "norm_eps": 1e-5,
        "vocab_size": V,
        "max_position_embeddings": 4096,
        "hybrid_layer_pattern": "M-*E",
        "squared_relu_tanh_clamp_scale": 16.0,
        "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 32, "conv_kernel_size": 4, "num_householder": 3},
        "dsa": {"topk": 16, "n_heads": 2, "head_dim": 64, "norm_eps": 1e-6, "fp8_indexer": True, "fp8_kv_cache": True},
        "moe": {
            "num_experts": n_exp, "num_experts_per_tok": 2, "routed_scale": 3.16,
            "expert_hidden_dim": E_ff, "num_shared_experts": 1, "expert_latent_dim": L_dim,
            "shortcut_moe_pos1": True, "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score",
        },
        "mtp": {"n_layers": 1, "depth": 3, "is_moe": True, "shortcut_moe": True},
        "vision_encoder": {"hidden_size": 64, "num_hidden_layers": 1, "patch_size": 14},
    }
    (ck_dir / "params.json").write_text(json.dumps(params))
    (ck_dir / "tekken.json").write_text(json.dumps({"config": {"version": "v15"}, "vocab": [], "special_tokens": []}))

    def bf16(shape):
        # Stored as raw BF16 via torch or simple uint16 bit-cast (0x3F80 = 1.0 in BF16)
        return np.full(shape, 0x3F80, dtype=np.uint16)

    # safetensors.numpy doesn't have native bfloat16 dtype, so use torch.bfloat16 via safetensors.torch
    import torch
    from safetensors.torch import save_file as save_pt

    def t_bf16(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16) * 0.1

    def t_qscale(r, c):
        return torch.full((r, c // 32), 2.0 ** -10, dtype=torch.float32)

    tensors = {
        "tok_embeddings.weight": t_bf16(V, D),
        "output.weight": t_bf16(V, D),
        "norm.weight": t_bf16(D),
        "wide_residual_readout.read_logit": t_bf16(3),
        # Slot 0: GDP
        "layers.0.attention_norm.weight": t_bf16(D),
        "layers.0.attention_connection.reader.read_logit": t_bf16(3),
        "layers.0.attention_connection.writer.write_logit": t_bf16(3),
        "layers.0.attention_connection.writer.discount.retention_logit": t_bf16(3),
        "layers.0.attention.wq.weight": t_bf16(128, D),
        "layers.0.attention.wk.weight": t_bf16(384, D),
        "layers.0.attention.wv.weight": t_bf16(192, D),
        "layers.0.attention.wo_gate.weight": t_bf16(64, D),
        "layers.0.attention.w_decay.weight": t_bf16(2, D),
        "layers.0.attention.w_beta.weight": t_bf16(6, D),
        "layers.0.attention.wo.weight": t_bf16(D, 64),
        "layers.0.attention.q_conv1d.weight": t_bf16(128, 4),
        "layers.0.attention.k_conv1d.weight": t_bf16(384, 4),
        "layers.0.attention.v_conv1d.weight": t_bf16(192, 4),
        "layers.0.attention.decay.A_log": t_bf16(2),
        "layers.0.attention.decay.dt_bias": t_bf16(2),
        "layers.0.attention.o_norm.weight": t_bf16(64),
        # Slot 1: Dense FFN
        "layers.1.ffn_norm.weight": t_bf16(D),
        "layers.1.ffn_connection.reader.read_logit": t_bf16(3),
        "layers.1.ffn_connection.writer.write_logit": t_bf16(3),
        "layers.1.ffn_connection.writer.discount.retention_logit": t_bf16(3),
        "layers.1.ffn.ffn.w1.weight": t_bf16(H_ff, D),
        "layers.1.ffn.ffn.w1.qscale_weight": t_qscale(H_ff, D),
        "layers.1.ffn.ffn.w2.weight": t_bf16(D, H_ff),
        "layers.1.ffn.ffn.w2.qscale_weight": t_qscale(D, H_ff),
        # Slot 2: DSA + Shortcut MoE
        "layers.2.attention_norm.weight": t_bf16(D),
        "layers.2.attention_connection.reader.read_logit": t_bf16(3),
        "layers.2.attention_connection.writer.write_logit": t_bf16(3),
        "layers.2.attention_connection.writer.discount.retention_logit": t_bf16(3),
        "layers.2.attention.wq.weight": t_bf16(128, D),
        "layers.2.attention.wq.qscale_weight": t_qscale(128, D),
        "layers.2.attention.wk.weight": t_bf16(64, D),
        "layers.2.attention.wk.qscale_weight": t_qscale(64, D),
        "layers.2.attention.wv.weight": t_bf16(64, D),
        "layers.2.attention.wv.qscale_weight": t_qscale(64, D),
        "layers.2.attention.wo.weight": t_bf16(D, 128),
        "layers.2.attention.wo.qscale_weight": t_qscale(D, 128),
        "layers.2.attention.indexer.q_input_norm.weight": t_bf16(D),
        "layers.2.attention.indexer.q_input_norm.bias": t_bf16(D),
        "layers.2.attention.indexer.wq_b.weight": t_bf16(128, D),
        "layers.2.attention.indexer.wq_b.qscale_weight": t_qscale(128, D),
        "layers.2.attention.indexer.wk.weight": t_bf16(64, D),
        "layers.2.attention.indexer.k_norm.weight": t_bf16(64),
        "layers.2.attention.indexer.k_norm.bias": t_bf16(64),
        "layers.2.attention.indexer.weights_proj.weight": t_bf16(2, D),
        "layers.2.ffn_norm.weight": t_bf16(D),
        "layers.2.ffn_connection.reader.read_logit": t_bf16(3),
        "layers.2.ffn_connection.writer.write_logit": t_bf16(3),
        "layers.2.ffn_connection.writer.discount.retention_logit": t_bf16(3),
        "layers.2.shortcut_moe_reader.read_logit": t_bf16(3),
        "layers.2.shortcut_moe_pre_norm.weight": t_bf16(D),
        "layers.2.gate.weight": t_bf16(n_exp, D),
        "layers.2.router_biases": torch.zeros(n_exp, dtype=torch.float32),
        "layers.2.routed_expert_down_proj.weight": t_bf16(L_dim, D),
        "layers.2.routed_expert_norm.weight": t_bf16(L_dim),
        "layers.2.routed_expert_up_proj.weight": t_bf16(D, L_dim),
        "layers.2.shared_experts.w1.weight": t_bf16(E_ff, D),
        "layers.2.shared_experts.w1.qscale_weight": t_qscale(E_ff, D),
        "layers.2.shared_experts.w2.weight": t_bf16(D, E_ff),
        "layers.2.shared_experts.w2.qscale_weight": t_qscale(D, E_ff),
        # Vision (separable)
        "vision_encoder.ln_pre.weight": t_bf16(64),
        "vision_language_adapter.w_in.weight": t_bf16(D, 64),
    }
    for e in range(n_exp):
        tensors[f"layers.2.experts.{e}.w1.weight"] = torch.randint(0, 256, (E_ff, L_dim // 2), dtype=torch.uint8)
        tensors[f"layers.2.experts.{e}.w1.weight_scale"] = torch.full((E_ff, L_dim // 32), 118, dtype=torch.uint8)
        tensors[f"layers.2.experts.{e}.w2.weight"] = torch.randint(0, 256, (L_dim, E_ff // 2), dtype=torch.uint8)
        tensors[f"layers.2.experts.{e}.w2.weight_scale"] = torch.full((L_dim, E_ff // 32), 118, dtype=torch.uint8)

    save_pt(tensors, str(ck_dir / "consolidated-00001-of-00001.safetensors"))

    pack_with_vis = tmp_path / "mini_vis.basalt"
    meta_v = N.build_pack(ck_dir, pack_with_vis, pack_mxfp8=True, include_vision=True, workers=1, force=True)
    assert meta_v["arch"] == "nemochonk"
    assert meta_v["has_vision"] is True
    assert meta_v["vision_tensors"] == 2

    mf = ModelFile(str(pack_with_vis))
    names = set(mf.names())
    assert {"gguf", "experts", "experts.layout", "vision/pixtral", "vision/pixtral.index", "tokenizer/tekken.json", "meta"} <= names
    layout_txt = mf.read("experts.layout").decode()
    assert "# experts v8:" in layout_txt and "non_gated 1" in layout_txt
    assert f"1 39 39 0 {N.mxfp4_expert_blob_bytes(L_dim, E_ff)} -1" in layout_txt

    # Verify GGUF section parses cleanly
    gguf_bytes = mf.read("gguf")
    gguf_tmp = tmp_path / "extracted.gguf"
    gguf_tmp.write_bytes(gguf_bytes)
    gf = GGUFFile(gguf_tmp)
    assert gf.metadata["general.architecture"] == "nemochonk"
    assert gf.metadata["nemochonk.block_count"] == 2
    tmap = {t.name: t for t in gf.tensors}
    assert tmap["blk.0.ffn_w1.weight"].type_id == N.MXFP8
    assert tmap["blk.1.attn_q.weight"].type_id == N.MXFP8
    assert tmap["blk.0.gdp_q.weight"].type_id == N.BF16

    # Separable vision (--no-vision)
    pack_no_vis = tmp_path / "mini_novis.basalt"
    meta_nv = N.build_pack(ck_dir, pack_no_vis, pack_mxfp8=True, include_vision=False, workers=1, force=True)
    assert meta_nv["has_vision"] is False
    mf2 = ModelFile(str(pack_no_vis))
    assert "vision/pixtral" not in set(mf2.names())


@pytest.mark.skipif(not (REAL_CKPT / "tekken.json").is_file(), reason="tekken.json not present")
def test_tekken_v15_tokenizer_roundtrip():
    tk = TekkenV15Tokenizer.from_file(REAL_CKPT / "tekken.json")
    assert tk.version == "v15"
    assert tk.vocab_size == 262144
    assert tk.num_special == 1000
    assert tk.bos_id == 1 and tk.eos_id == 2
    assert tk.special_to_id["[INST]"] == 3
    assert tk.special_to_id["[/INST]"] == 4
    assert tk.special_to_id["[TOOL_CALLS]"] == 9
    assert tk.special_to_id["[ARGS]"] == 32
    assert tk.special_to_id["[THINK]"] == 34
    assert tk.special_to_id["[/THINK]"] == 35
    assert tk.special_to_id["[MODEL_SETTINGS]"] == 36

    samples = [
        "Hello, world!",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]Hi![/INST][THINK]Plan[/THINK]Hello!</s>",
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Copenhagen\", \"units\": \"metric\"}",
        "Unicode: café, 日本語, 🚀🔥, e\u0301 combining, 1234567890",
    ]
    for s in samples:
        ids = tk.encode(s, parse_special=True)
        assert tk.decode(ids) == s


def test_nemochonk_dialect_template_and_streaming_parser():
    d = dialect_for("nemochonk")
    assert isinstance(d, NemoChonk)
    assert d.default_sampling == {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    assert d.effort_level("low") == "low"
    assert d.effort_level("high") == "high"
    assert d.effort_level("max") == "max"

    tpl = d.template()
    for eff in ("low", "high", "max"):
        rendered = tpl.render(
            [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "2+2?"}],
            reasoning_effort=eff,
        )
        assert f'[MODEL_SETTINGS]{{"reasoning_effort": "{eff}"}}[/MODEL_SETTINGS]' in rendered
        assert "[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT]" in rendered
        assert "[INST]2+2?[/INST]" in rendered

    reply = (
        '[THINK]Let me check weather and time.[/THINK]'
        'Sure! '
        '[TOOL_CALLS]weather[ARGS]{"city": "Paris", "meta": {"a": "x}y"}}'
        '[TOOL_CALLS]clock[CALL_ID]cid_99[ARGS]{"tz": "UTC"}'
        ' Done.'
    )

    # Test arbitrary chunk sizes (including 1-char streaming!)
    for step in (1, 2, 3, 7, len(reply)):
        p = d.parser(thinking=True, tools=[], stream_tools=True)
        events = []
        for i in range(0, len(reply), step):
            events.extend(p.feed(reply[i : i + step]))
        events.extend(p.finish())

        reasoning = "".join(e.text for e in events if e.kind == "reasoning")
        content = "".join(e.text for e in events if e.kind == "content")
        calls = [e.call for e in events if e.kind == "tool_call"]
        streamed_args = {}
        for e in events:
            if e.kind == "tool_args":
                streamed_args[e.call.name] = streamed_args.get(e.call.name, "") + e.text

        assert reasoning == "Let me check weather and time."
        assert content == "Sure!  Done."
        assert len(calls) == 2
        assert calls[0].name == "weather"
        assert calls[0].arguments == {"city": "Paris", "meta": {"a": "x}y"}}
        assert calls[1].name == "clock"
        assert calls[1].id == "cid_99"
        assert calls[1].arguments == {"tz": "UTC"}
        assert json.loads(streamed_args["weather"]) == calls[0].arguments
        assert json.loads(streamed_args["clock"]) == calls[1].arguments
