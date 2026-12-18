"""A nemochonk pack (Mistral NemoChonk-Nano-95B-A7B-Preview: 3-stream wide_residual, hybrid GDP rank-3 /
DSA sparse MQA, Clamped-ReLU^2 dense & latent shortcut MXFP4 MoE, sequential MoE MTP, separable Pixtral vision)
straight from the official safetensors checkpoint (`mistralai/NemoChonk-Nano-95B-A7B-Preview`).

Pack sections:
  experts             28 trunk MoE layers x 512 non-gated [w1 | w2] blobs packed bit-exact as ggml MXFP4
                      (type 39: 17 B / 32 values = 1 UE8M0 scale + 16 split-half nibble bytes, 3,342,336 B/expert)
  experts.layout      v8 layout table (`layer 39 39 offset blob_bytes -1`, non-gated 2-matrix blobs)
  mtp/experts         1 MTP MoE layer (`mtp_layers.0`) x 512 non-gated [w1 | w2] MXFP4 blobs
  mtp/experts.layout  v8 layout table for `mtp/experts`
  gguf                trunk + MTP non-routed weights:
                        - 112 BF16 + F32 `qscale_weight` tensors packed into native MXFP8 (type 46: block_mxfp8,
                          4 UE8M0 bytes + 128 E4M3 bytes per 128 values), or kept BF16+qscale when --pack-mxfp8=off
                        - GDP mixers, latent down/up projections, router gates, embeddings, lm_head in BF16
                        - norms, wide_residual logits, GDP A_log/dt_bias, router_biases in F32
  vision/pixtral      optional separable Pixtral vision encoder + patch_merger + adapter (BF16 raw payload)
  vision/pixtral.index JSON tensor table (name, dtype, shape, offset, bytes) for --vision resident|cpu-stage|off
  tokenizer/tekken.json verbatim tekken.json v15 (`n4-v6`)
  meta                pack metadata + exact 40-block geometry and 72-slot -> 40-block mapping

Needs numpy only (no PyTorch dependency).
"""
from __future__ import annotations

import base64
import json
import multiprocessing
import os
import pathlib
import re
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import checkpoint as C  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_writer import DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUFWriter  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, Stream  # noqa: E402
from tokenizer import BYTE_TO_UNICODE  # noqa: E402

ARCH = "nemochonk"
F32 = 0
BF16 = 30
MXFP4 = 39
MXFP8 = 46
TYPE_ID = {"F32": F32, "BF16": BF16, "MXFP4": MXFP4, "MXFP8": MXFP8}
EXPERTS_PER_JOB = 16

MXFP4_VALUES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
E4M3_TABLE = S.fp8_e4m3_table()

EXPERT_RE = re.compile(r"^(layers\.(\d+)|mtp_layers\.(\d+))\.experts\.(\d+)\.(w[12])\.(weight|weight_scale)$")
VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
)


@dataclass(frozen=True)
class BlockMap:
    block_idx: int
    mixer_type: str        # "gdp" or "dsa"
    ffn_type: str          # "none", "dense", or "moe"
    mixer_slot: int        # safetensors `layers.<mixer_slot>`
    dense_ffn_slot: int | None  # safetensors `layers.<dense_ffn_slot>` for M- blocks only


def parse_hybrid_pattern(pattern: str) -> list[BlockMap]:
    """Map NemoChonk's 72-slot hybrid_layer_pattern -> 40 logical decoder blocks & 44 safetensors slot IDs."""
    blocks: list[BlockMap] = []
    for slot_idx, ch in enumerate(pattern):
        if ch == "M":
            blocks.append(BlockMap(len(blocks), "gdp", "none", slot_idx, None))
        elif ch == "*":
            blocks.append(BlockMap(len(blocks), "dsa", "none", slot_idx, None))
        elif ch == "-":
            if not blocks or blocks[-1].ffn_type != "none":
                raise S.ConvertError(f"Unexpected '-' at pattern index {slot_idx}")
            prev = blocks[-1]
            blocks[-1] = BlockMap(prev.block_idx, prev.mixer_type, "dense", prev.mixer_slot, slot_idx)
        elif ch == "E":
            if not blocks or blocks[-1].ffn_type != "none":
                raise S.ConvertError(f"Unexpected 'E' at pattern index {slot_idx}")
            prev = blocks[-1]
            blocks[-1] = BlockMap(prev.block_idx, prev.mixer_type, "moe", prev.mixer_slot, None)
        else:
            raise S.ConvertError(f"Unknown hybrid_layer_pattern symbol {ch!r} at {slot_idx}")
    return blocks


def mxfp4_repack_ocp_to_ggml(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Repack OCP MXFP4 (codes [rows, cols/2] uint8: elem 2j in low nibble, 2j+1 in high nibble;
    scales [rows, cols/32] uint8 UE8M0) bit-exact into Basalt's ggml block_mxfp4 (type 39):
    17 bytes per 32 elements = [1 UE8M0 scale byte | 16 split-half nibble bytes (j in lo, j+16 in hi)].
    """
    rows, half = codes.shape
    cols = half * 2
    if cols % 32 != 0 or scales.shape != (rows, cols // 32):
        raise S.ConvertError(f"mxfp4_repack: shape mismatch codes={codes.shape} scales={scales.shape}")
    v = np.empty((rows, cols), dtype=np.uint8)
    v[:, 0::2] = codes & 0x0F
    v[:, 1::2] = (codes >> 4) & 0x0F
    v = v.reshape(rows, cols // 32, 2, 16)
    out = np.empty((rows, cols // 32, 17), dtype=np.uint8)
    out[..., 0] = scales
    out[..., 1:] = v[:, :, 0, :] | (v[:, :, 1, :] << 4)
    return out.reshape(-1)


def mxfp4_dequant_ggml(raw: np.ndarray, cols: int) -> np.ndarray:
    """Dequantize Basalt ggml block_mxfp4 (type 39, 17B/32) -> float32 [rows, cols]."""
    b = raw.reshape(-1, cols // 32, 17)
    d = np.ldexp(np.float32(1.0), b[..., 0].astype(np.int32) - 127).astype(np.float32)[..., None]
    q = b[..., 1:]
    vals = np.concatenate([MXFP4_VALUES[q & 0x0F], MXFP4_VALUES[(q >> 4) & 0x0F]], axis=-1) * d
    return vals.reshape(-1, cols)


def mxfp8_scale_f32_to_ue8m0(qscale_f32: np.ndarray) -> np.ndarray:
    """Convert exact power-of-two FP32 qscale_weight [out, in/32] -> UE8M0 uint8 exponents."""
    s = np.ascontiguousarray(qscale_f32, dtype=np.float32)
    bits = s.view(np.uint32)
    if np.any((bits & np.uint32(0x807FFFFF)) != 0):
        raise S.ConvertError("qscale_weight contains non-power-of-two or negative entries")
    exp = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.uint8)
    if np.any((exp < 1) | (exp > 254)):
        raise S.ConvertError("qscale_weight exponent out of UE8M0 [1, 254] range")
    return exp


def pack_bf16_qscale_to_mxfp8(weight_bf16_u16: np.ndarray, qscale_f32: np.ndarray) -> np.ndarray:
    """Pack NemoChonk BF16 weight [rows, cols] + FP32 qscale_weight [rows, cols/32] into
    Basalt native GGML_TYPE_MXFP8 (type 46: block_mxfp8 = 4 UE8M0 + 128 E4M3 per 128 values).
    """
    rows, cols = weight_bf16_u16.shape
    if cols % 128 != 0 or qscale_f32.shape != (rows, cols // 32):
        raise S.ConvertError(
            f"pack_mxfp8: expected cols % 128 == 0 and scale {(rows, cols // 32)}, "
            f"got weight {(rows, cols)} scale {qscale_f32.shape}"
        )
    ue8m0 = mxfp8_scale_f32_to_ue8m0(qscale_f32)
    w_f32 = S._bf16_to_f32(np.ascontiguousarray(weight_bf16_u16))
    # Exact scale division in float64 before E4M3 RTNE rounding
    w_blk = w_f32.reshape(rows, cols // 32, 32).astype(np.float64)
    sc = np.ascontiguousarray(qscale_f32, dtype=np.float32).astype(np.float64)[:, :, None]
    scaled = np.clip(w_blk / sc, -448.0, 448.0)
    codes = Q.e4m3_round(scaled).reshape(rows, cols)
    return C.mxfp8_rows(codes, ue8m0)


def mxfp8_dequant_ggml(raw: np.ndarray, cols: int) -> np.ndarray:
    """Dequantize Basalt block_mxfp8 (type 46, 132B/128) -> float32 [rows, cols]."""
    b = raw.reshape(-1, cols // 128, 132)
    scales_u8 = b[..., :4].reshape(-1, cols // 32)
    codes_u8 = b[..., 4:].reshape(-1, cols // 32, 32)
    d = np.ldexp(np.float32(1.0), scales_u8.astype(np.int32) - 127).astype(np.float32)[..., None]
    return (E4M3_TABLE[codes_u8] * d).reshape(-1, cols)


def mxfp4_expert_blob_bytes(n_lat: int, n_ff: int) -> int:
    """Byte size of one non-gated 2-matrix MXFP4 expert [w1 (n_ff x n_lat) | w2 (n_lat x n_ff)]."""
    w1_row = (n_lat // 32) * 17
    w2_row = (n_ff // 32) * 17
    return n_ff * w1_row + n_lat * w2_row


def is_nemochonk_checkpoint(ck_dir: pathlib.Path) -> bool:
    p = ck_dir / "params.json"
    if not p.is_file():
        return False
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        isinstance(d, dict)
        and "hybrid_layer_pattern" in d
        and "gdp" in d
        and isinstance(d.get("residual"), dict)
        and "wide_residual" in d["residual"]
    )


class NemoChonkCheckpoint:
    """Header-indexed reader for Mistral NemoChonk consolidated safetensors checkpoints."""

    def __init__(self, ck_dir: pathlib.Path | str):
        self.dir = pathlib.Path(ck_dir)
        params_path = self.dir / "params.json"
        if not params_path.is_file():
            raise S.ConvertError(f"missing {params_path}")
        self.params = json.loads(params_path.read_text(encoding="utf-8"))
        self.blocks = parse_hybrid_pattern(self.params["hybrid_layer_pattern"])
        self.shards = sorted(self.dir.glob("consolidated-*.safetensors"))
        if not self.shards:
            self.shards = sorted(self.dir.glob("*.safetensors"))
        if not self.shards:
            raise S.ConvertError(f"{self.dir}: no safetensors files found")
        self.t: dict[str, tuple[pathlib.Path, int, str, list[int], int]] = {}
        for p in self.shards:
            head, base = S.read_safetensors_header(p)
            for k, v in head.items():
                if k == "__metadata__":
                    continue
                off0, off1 = v["data_offsets"]
                self.t[k] = (p, base + off0, v["dtype"], list(v["shape"]), off1 - off0)

    def read_raw(self, name: str) -> bytes:
        p, off, _, _, nbytes = self.t[name]
        with open(p, "rb") as f:
            f.seek(off)
            data = f.read(nbytes)
        if len(data) != nbytes:
            raise S.ConvertError(f"{name}: short read {len(data)}/{nbytes}")
        return data

    def read_array(self, name: str) -> np.ndarray:
        _, _, dt, shape, _ = self.t[name]
        raw = self.read_raw(name)
        np_dt = {"U8": np.uint8, "F32": "<f4", "BF16": "<u2", "F16": "<u2"}[dt]
        return np.frombuffer(raw, dtype=np_dt).reshape(shape)


def _map_non_routed_tensors(ck: NemoChonkCheckpoint, pack_mxfp8: bool) -> list[tuple[str, str, str, list[int]]]:
    """Build ordered list of (gguf_name, ck_weight_name, target_form, gguf_ne) for trunk + MTP non-routed weights."""
    specs: list[tuple[str, str, str, list[int]]] = []
    p = ck.params

    def add(gguf_name: str, ck_name: str, form: str | None = None):
        if ck_name not in ck.t:
            raise S.ConvertError(f"missing expected tensor: {ck_name}")
        _, _, dt, shape, _ = ck.t[ck_name]
        qs = ck_name[:-len(".weight")] + ".qscale_weight" if ck_name.endswith(".weight") else ""
        has_qs = bool(qs and qs in ck.t)
        if form is None:
            if has_qs and pack_mxfp8:
                form = "MXFP8"
            elif dt == "F32":
                form = "F32"
            elif dt == "BF16":
                form = "BF16"
            else:
                raise S.ConvertError(f"unsupported dtype {dt} for {ck_name}")
        ne = list(reversed(shape))  # GGUF innermost-first shape
        specs.append((gguf_name, ck_name, form, ne))
        if has_qs and not pack_mxfp8:
            _, _, _, qsh, _ = ck.t[qs]
            specs.append((gguf_name + ".qscale", qs, "F32", list(reversed(qsh))))

    # Globals
    add("token_embd.weight", "tok_embeddings.weight", "BF16")
    add("output.weight", "output.weight", "BF16")
    add("output_norm.weight", "norm.weight", "F32")
    add("wide_readout.read_logit", "wide_residual_readout.read_logit", "F32")

    # 40 Logical Blocks
    for blk in ck.blocks:
        b = f"blk.{blk.block_idx}."
        lp = f"layers.{blk.mixer_slot}."
        add(b + "attn_norm.weight", lp + "attention_norm.weight", "F32")
        add(b + "wr_attn.read_logit", lp + "attention_connection.reader.read_logit", "F32")
        add(b + "wr_attn.write_logit", lp + "attention_connection.writer.write_logit", "F32")
        add(b + "wr_attn.retention_logit", lp + "attention_connection.writer.discount.retention_logit", "F32")

        if blk.mixer_type == "gdp":
            add(b + "gdp_q.weight", lp + "attention.wq.weight", "BF16")
            add(b + "gdp_k.weight", lp + "attention.wk.weight", "BF16")
            add(b + "gdp_v.weight", lp + "attention.wv.weight", "BF16")
            add(b + "gdp_gate.weight", lp + "attention.wo_gate.weight", "BF16")
            add(b + "gdp_decay.weight", lp + "attention.w_decay.weight", "BF16")
            add(b + "gdp_beta.weight", lp + "attention.w_beta.weight", "BF16")
            add(b + "gdp_o.weight", lp + "attention.wo.weight", "BF16")
            add(b + "gdp_q_conv1d.weight", lp + "attention.q_conv1d.weight", "BF16")
            add(b + "gdp_k_conv1d.weight", lp + "attention.k_conv1d.weight", "BF16")
            add(b + "gdp_v_conv1d.weight", lp + "attention.v_conv1d.weight", "BF16")
            add(b + "gdp_a_log", lp + "attention.decay.A_log", "F32")
            add(b + "gdp_dt_bias", lp + "attention.decay.dt_bias", "F32")
            add(b + "gdp_o_norm.weight", lp + "attention.o_norm.weight", "F32")
        else:
            add(b + "attn_q.weight", lp + "attention.wq.weight")
            add(b + "attn_k.weight", lp + "attention.wk.weight")
            add(b + "attn_v.weight", lp + "attention.wv.weight")
            add(b + "attn_output.weight", lp + "attention.wo.weight")
            add(b + "idx_q_norm.weight", lp + "attention.indexer.q_input_norm.weight", "F32")
            add(b + "idx_q_norm.bias", lp + "attention.indexer.q_input_norm.bias", "F32")
            add(b + "idx_wq_b.weight", lp + "attention.indexer.wq_b.weight")
            add(b + "idx_wk.weight", lp + "attention.indexer.wk.weight", "BF16")
            add(b + "idx_k_norm.weight", lp + "attention.indexer.k_norm.weight", "F32")
            add(b + "idx_k_norm.bias", lp + "attention.indexer.k_norm.bias", "F32")
            add(b + "idx_weights_proj.weight", lp + "attention.indexer.weights_proj.weight", "BF16")

        if blk.ffn_type == "dense":
            assert blk.dense_ffn_slot is not None
            fp = f"layers.{blk.dense_ffn_slot}."
            add(b + "ffn_norm.weight", fp + "ffn_norm.weight", "F32")
            add(b + "wr_ffn.read_logit", fp + "ffn_connection.reader.read_logit", "F32")
            add(b + "wr_ffn.write_logit", fp + "ffn_connection.writer.write_logit", "F32")
            add(b + "wr_ffn.retention_logit", fp + "ffn_connection.writer.discount.retention_logit", "F32")
            add(b + "ffn_w1.weight", fp + "ffn.ffn.w1.weight")
            add(b + "ffn_w2.weight", fp + "ffn.ffn.w2.weight")
        elif blk.ffn_type == "moe":
            add(b + "ffn_norm.weight", lp + "ffn_norm.weight", "F32")
            add(b + "wr_ffn.read_logit", lp + "ffn_connection.reader.read_logit", "F32")
            add(b + "wr_ffn.write_logit", lp + "ffn_connection.writer.write_logit", "F32")
            add(b + "wr_ffn.retention_logit", lp + "ffn_connection.writer.discount.retention_logit", "F32")
            add(b + "wr_sc.read_logit", lp + "shortcut_moe_reader.read_logit", "F32")
            add(b + "sc_norm.weight", lp + "shortcut_moe_pre_norm.weight", "F32")
            add(b + "ffn_gate_inp.weight", lp + "gate.weight", "BF16")
            add(b + "exp_probs_b.bias", lp + "router_biases", "F32")
            add(b + "ffn_routed_down.weight", lp + "routed_expert_down_proj.weight", "BF16")
            add(b + "ffn_latent_norm.weight", lp + "routed_expert_norm.weight", "F32")
            add(b + "ffn_routed_up.weight", lp + "routed_expert_up_proj.weight", "BF16")
            add(b + "ffn_w1_shexp.weight", lp + "shared_experts.w1.weight")
            add(b + "ffn_w2_shexp.weight", lp + "shared_experts.w2.weight")

    # MTP (`mtp_layers.0`)
    if "mtp_linear.weight" in ck.t:
        add("mtp.linear.weight", "mtp_linear.weight")
        add("mtp.norm_e.weight", "mtp_norm_e.weight", "F32")
        add("mtp.norm_h.weight", "mtp_norm_h.weight", "F32")
        add("mtp.norm.weight", "mtp_norm.weight", "F32")
        mp = "mtp_layers.0."
        mb = "mtp.0."
        add(mb + "attn_norm.weight", mp + "attention_norm.weight", "F32")
        add(mb + "attn_q.weight", mp + "attention.wq.weight")
        add(mb + "attn_k.weight", mp + "attention.wk.weight")
        add(mb + "attn_v.weight", mp + "attention.wv.weight")
        add(mb + "attn_output.weight", mp + "attention.wo.weight")
        add(mb + "idx_q_norm.weight", mp + "attention.indexer.q_input_norm.weight", "F32")
        add(mb + "idx_q_norm.bias", mp + "attention.indexer.q_input_norm.bias", "F32")
        add(mb + "idx_wq_b.weight", mp + "attention.indexer.wq_b.weight")
        add(mb + "idx_wk.weight", mp + "attention.indexer.wk.weight", "BF16")
        add(mb + "idx_k_norm.weight", mp + "attention.indexer.k_norm.weight", "F32")
        add(mb + "idx_k_norm.bias", mp + "attention.indexer.k_norm.bias", "F32")
        add(mb + "idx_weights_proj.weight", mp + "attention.indexer.weights_proj.weight", "BF16")
        add(mb + "ffn_norm.weight", mp + "ffn_norm.weight", "F32")
        add(mb + "sc_norm.weight", mp + "shortcut_moe_pre_norm.weight", "F32")
        add(mb + "ffn_gate_inp.weight", mp + "gate.weight", "BF16")
        add(mb + "exp_probs_b.bias", mp + "router_biases", "F32")
        add(mb + "ffn_routed_down.weight", mp + "routed_expert_down_proj.weight", "BF16")
        add(mb + "ffn_latent_norm.weight", mp + "routed_expert_norm.weight", "F32")
        add(mb + "ffn_routed_up.weight", mp + "routed_expert_up_proj.weight", "BF16")
        add(mb + "ffn_w1_shexp.weight", mp + "shared_experts.w1.weight")
        add(mb + "ffn_w2_shexp.weight", mp + "shared_experts.w2.weight")

    return specs


def _expected_bytes(form: str, ne: list[int]) -> int:
    n = int(np.prod(ne))
    if form == "F32":
        return 4 * n
    if form == "BF16":
        return 2 * n
    if form == "MXFP8":
        return (n // 128) * 132
    if form == "MXFP4":
        return (n // 32) * 17
    raise S.ConvertError(f"unknown form {form}")


def _encode_tensor(ck: NemoChonkCheckpoint, ck_name: str, form: str) -> bytes:
    _, _, dt, shape, _ = ck.t[ck_name]
    if form == "BF16":
        if dt == "BF16":
            return ck.read_raw(ck_name)
        arr = ck.read_array(ck_name).astype(np.float64)
        return Q.bf16_round(arr).tobytes()
    if form == "F32":
        if dt == "F32":
            return ck.read_raw(ck_name)
        if dt == "BF16":
            return S._bf16_to_f32(ck.read_array(ck_name)).astype("<f4").tobytes()
        raise S.ConvertError(f"cannot convert {ck_name} ({dt}) to F32")
    if form == "MXFP8":
        qs_name = ck_name[:-len(".weight")] + ".qscale_weight"
        w_u16 = ck.read_array(ck_name)
        qs_f32 = ck.read_array(qs_name)
        return pack_bf16_qscale_to_mxfp8(w_u16, qs_f32).tobytes()
    raise S.ConvertError(f"unknown form {form}")


def _repack_expert_chunk(args) -> bytes | str:
    """Worker job: repack a batch of non-gated [w1 | w2] MXFP4 experts into ggml block_mxfp4."""
    try:
        entries = args
        chunks: list[bytes] = []
        for w1_info, s1_info, w2_info, s2_info in entries:
            for (path, off, shape), (spath, soff, sshape) in ((w1_info, s1_info), (w2_info, s2_info)):
                with open(path, "rb") as f:
                    f.seek(off)
                    c = np.frombuffer(f.read(int(np.prod(shape))), dtype=np.uint8).reshape(shape)
                with open(spath, "rb") as f:
                    f.seek(soff)
                    s = np.frombuffer(f.read(int(np.prod(sshape))), dtype=np.uint8).reshape(sshape)
                chunks.append(mxfp4_repack_ocp_to_ggml(c, s).tobytes())
        return b"".join(chunks)
    except Exception as exc:
        return f"expert repack failed: {exc}"


def _build_expert_entries(ck: NemoChonkCheckpoint, layer_prefix: str, n_expert: int) -> list:
    out = []
    for e in range(n_expert):
        p = f"{layer_prefix}.experts.{e}"
        w1 = ck.t[f"{p}.w1.weight"]
        s1 = ck.t[f"{p}.w1.weight_scale"]
        w2 = ck.t[f"{p}.w2.weight"]
        s2 = ck.t[f"{p}.w2.weight_scale"]
        out.append((
            (str(w1[0]), w1[1], tuple(w1[3])),
            (str(s1[0]), s1[1], tuple(s1[3])),
            (str(w2[0]), w2[1], tuple(w2[3])),
            (str(s2[0]), s2[1], tuple(s2[3])),
        ))
    return out


def _build_basalt_tokenizer_sections(tekken_data: dict) -> dict[str, bytes]:
    """Derive Basalt's C++ BPE sections (vocab.json, merges.txt, token_type.json, tokenizer.json) from tekken.json v15."""
    cfg = tekken_data.get("config") or {}
    num_special = int(cfg.get("default_num_special_tokens", 1000))
    vocab_size = int(cfg.get("default_vocab_size", num_special + len(tekken_data.get("vocab") or [])))

    vocab_map: dict[str, int] = {}
    token_types: list[int] = [1] * vocab_size

    # Special tokens [0 .. num_special-1]
    special_ids: dict[str, int] = {}
    for st in tekken_data.get("special_tokens") or []:
        rank = int(st["rank"])
        tok = str(st["token_str"])
        is_ctrl = bool(st.get("is_control", True))
        if 0 <= rank < vocab_size:
            vocab_map[tok] = rank
            token_types[rank] = 3 if is_ctrl else 4
            if tok in ("<s>", "</s>", "<pad>", "<unk>"):
                special_ids[tok] = rank

    # BPE tokens [num_special .. vocab_size-1] encoded in GPT-2 byte alphabet
    b2u = BYTE_TO_UNICODE
    raw_entries = tekken_data.get("vocab") or []
    bytes_to_rank: dict[bytes, int] = {}
    rank_to_spelled: dict[int, str] = {}
    ordered_raw: list[tuple[int, bytes]] = []
    for entry in raw_entries:
        rank = int(entry["rank"])
        raw = base64.b64decode(entry["token_bytes"])
        bytes_to_rank[raw] = rank
        spelled = "".join(b2u[b] for b in raw)
        rank_to_spelled[rank] = spelled
        tid = num_special + rank
        if tid < vocab_size and spelled not in vocab_map:
            vocab_map[spelled] = tid
            token_types[tid] = 1
        ordered_raw.append((rank, raw))

    # Derive exact tiktoken/tekken BPE merge list in ascending rank order
    merges: list[str] = []
    for rank, raw in ordered_raw:
        if len(raw) < 2:
            continue
        # Reconstruct the split (left, right) with minimal max-rank among valid sub-tokens < rank
        best_pair: tuple[int, int] | None = None
        best_key: tuple[int, int] | None = None
        for split in range(1, len(raw)):
            rl = bytes_to_rank.get(raw[:split])
            rr = bytes_to_rank.get(raw[split:])
            if rl is not None and rr is not None and rl < rank and rr < rank:
                key = (max(rl, rr), min(rl, rr))
                if best_key is None or key < best_key:
                    best_key = key
                    best_pair = (rl, rr)
        if best_pair is not None:
            merges.append(f"{rank_to_spelled[best_pair[0]]} {rank_to_spelled[best_pair[1]]}")

    tok_json = {
        "model": "gpt2",
        "pre": "tekken_v15",
        "vocab_size": vocab_size,
        "n_merges": len(merges),
        "special_ids": special_ids,
        "add_bos_token": False,
        "pre_pattern": cfg.get("pattern", ""),
    }
    return {
        "tokenizer/vocab.json": json.dumps(vocab_map, ensure_ascii=False).encode("utf-8"),
        "tokenizer/merges.txt": ("\n".join(merges) + ("\n" if merges else "")).encode("utf-8"),
        "tokenizer/token_type.json": json.dumps(token_types).encode("utf-8"),
        "tokenizer/tokenizer.json": (json.dumps(tok_json, ensure_ascii=False, indent=1) + "\n").encode("utf-8"),
    }


def verify_nemochonk_pack(pack_path: pathlib.Path | str, workers: int = 8) -> dict:
    """Verify a NemoChonk `.basalt` pack: section SHA-256 checksums, 2 MiB alignment, meta.gguf_kv/tensors
    bounds & 32B alignment, experts.layout v8 totals, and optional vision/pixtral.index bounds.
    """
    t0 = time.time()
    mf = ModelFile(str(pack_path))
    names = mf.names()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        checksums = dict(zip(names, ex.map(mf.verify, names)))
    problems: list[str] = []
    for sname in names:
        off, sz = mf.section(sname)
        if off % SECTION_ALIGN != 0:
            problems.append(f"section {sname}: offset {off} not {SECTION_ALIGN}-byte aligned")
        if not checksums[sname]:
            problems.append(f"section {sname}: SHA-256 mismatch")

    meta = json.loads(mf.read("meta"))
    if meta.get("arch") != ARCH:
        problems.append(f"meta.arch={meta.get('arch')!r}, expected {ARCH!r}")
    if not isinstance(meta.get("gguf_kv"), dict) or not isinstance(meta.get("tensors"), dict):
        problems.append("meta missing gguf_kv or tensors directory required by ModelFile::register_gguf_view")
    else:
        _, gguf_sz = mf.section("gguf")
        for tname, info in meta["tensors"].items():
            toff = int(info["offset"])
            tbytes = int(info["bytes"])
            if toff % DEFAULT_ALIGNMENT != 0:
                problems.append(f"tensor {tname}: offset {toff} not {DEFAULT_ALIGNMENT}-byte aligned")
            if toff + tbytes > gguf_sz:
                problems.append(f"tensor {tname}: [{toff}, {toff + tbytes}) exceeds gguf section ({gguf_sz})")

    if "experts" in names and "experts.layout" in names:
        _, exp_sz = mf.section("experts")
        layout_txt = mf.read("experts.layout").decode("utf-8")
        m_tot = re.search(r"total (\d+)", layout_txt.splitlines()[0])
        if not m_tot or int(m_tot.group(1)) != exp_sz:
            problems.append(f"experts section size {exp_sz} != experts.layout total")

    if "mtp/experts" in names and "mtp/experts.layout" in names:
        _, mexp_sz = mf.section("mtp/experts")
        mlayout_txt = mf.read("mtp/experts.layout").decode("utf-8")
        m_tot = re.search(r"total (\d+)", mlayout_txt.splitlines()[0])
        if not m_tot or int(m_tot.group(1)) != mexp_sz:
            problems.append(f"mtp/experts section size {mexp_sz} != mtp/experts.layout total")

    if "vision/pixtral" in names and "vision/pixtral.index" in names:
        _, vis_sz = mf.section("vision/pixtral")
        vidx = json.loads(mf.read("vision/pixtral.index"))
        v_end = max((int(e["offset"]) + int(e["bytes"]) for e in vidx), default=0)
        if v_end != vis_sz:
            problems.append(f"vision/pixtral size {vis_sz} != index extent {v_end}")

    result = {
        "ok": len(problems) == 0,
        "pack": str(pack_path),
        "sections": len(names),
        "tensors": len(meta.get("tensors") or {}),
        "size_bytes": pathlib.Path(pack_path).stat().st_size,
        "elapsed_sec": round(time.time() - t0, 2),
        "problems": problems,
    }
    return result


def build_pack(
    ck_dir: pathlib.Path | str,
    out_path: pathlib.Path | str,
    *,
    pack_mxfp8: bool = True,
    include_vision: bool = True,
    workers: int = 8,
    force: bool = False,
    name: str | None = None,
) -> dict:
    """Convert a NemoChonk checkpoint directory into a `.basalt` pack file."""
    out = pathlib.Path(out_path)
    if out.exists() and not force:
        raise S.ConvertError(f"{out} exists (pass --force to overwrite)")
    ck = NemoChonkCheckpoint(ck_dir)
    p = ck.params
    n_blocks = len(ck.blocks)
    n_expert = int(p["moe"]["num_experts"])
    n_lat = int(p["moe"]["expert_latent_dim"])
    n_ff_exp = int(p["moe"]["expert_hidden_dim"])
    blob_bytes = mxfp4_expert_blob_bytes(n_lat, n_ff_exp)
    layer_bytes = n_expert * blob_bytes

    moe_blocks = [blk for blk in ck.blocks if blk.ffn_type == "moe"]
    has_mtp = "mtp_linear.weight" in ck.t
    vision_keys = sorted(k for k in ck.t if k.startswith(VISION_PREFIXES)) if include_vision else []

    specs = _map_non_routed_tensors(ck, pack_mxfp8=pack_mxfp8)

    # GGUF metadata (streaming GGUF v3 header with 32-byte tensor alignment)
    gw = GGUFWriter(alignment=DEFAULT_ALIGNMENT)
    gw.add("general.architecture", ARCH, "string")
    gw.add("general.name", name or "NemoChonk-Nano-95B-A7B-Preview", "string")
    gw.add(f"{ARCH}.block_count", n_blocks, "u32")
    gw.add(f"{ARCH}.embedding_length", int(p["dim"]), "u32")
    gw.add(f"{ARCH}.vocab_size", int(p["vocab_size"]), "u32")
    gw.add(f"{ARCH}.context_length", int(p["max_position_embeddings"]), "u32")
    gw.add(f"{ARCH}.feed_forward_length", int(p["hidden_dim"]), "u32")
    gw.add(f"{ARCH}.attention.head_count", int(p["n_heads"]), "u32")
    gw.add(f"{ARCH}.attention.head_count_kv", int(p["n_kv_heads"]), "u32")
    gw.add(f"{ARCH}.attention.key_length", int(p["head_dim"]), "u32")
    gw.add(f"{ARCH}.attention.layer_norm_rms_epsilon", float(p["norm_eps"]), "f32")
    gw.add(f"{ARCH}.expert_count", n_expert, "u32")
    gw.add(f"{ARCH}.expert_used_count", int(p["moe"]["num_experts_per_tok"]), "u32")
    gw.add(f"{ARCH}.expert_feed_forward_length", n_ff_exp, "u32")
    gw.add(f"{ARCH}.expert_latent_length", n_lat, "u32")
    gw.add(f"{ARCH}.expert_shared_count", int(p["moe"]["num_shared_experts"]), "u32")
    gw.add(f"{ARCH}.expert_weights_scale", float(p["moe"]["routed_scale"]), "f32")
    gw.add(f"{ARCH}.clamped_relu2_limit", float(p["squared_relu_tanh_clamp_scale"]), "f32")
    gw.add(f"{ARCH}.wide_residual_streams", int(p["residual"]["wide_residual"]["num_residuals"]), "u32")
    gw.add(f"{ARCH}.wide_residual_max_forget", float(p["residual"]["wide_residual"]["retention"]["max_forget"]), "f32")
    gw.add(f"{ARCH}.hybrid_layer_pattern", p["hybrid_layer_pattern"], "string")
    gw.add(f"{ARCH}.gdp.head_count", int(p["gdp"]["n_qk_heads"]), "u32")
    gw.add(f"{ARCH}.gdp.key_dim", int(p["gdp"]["qk_head_dim"]), "u32")
    gw.add(f"{ARCH}.gdp.value_dim", int(p["gdp"]["v_head_dim"]), "u32")
    gw.add(f"{ARCH}.gdp.conv_kernel", int(p["gdp"]["conv_kernel_size"]), "u32")
    gw.add(f"{ARCH}.gdp.num_householder", int(p["gdp"]["num_householder"]), "u32")
    gw.add(f"{ARCH}.dsa.topk", int(p["dsa"]["topk"]), "u32")
    gw.add(f"{ARCH}.dsa.head_count", int(p["dsa"]["n_heads"]), "u32")
    gw.add(f"{ARCH}.dsa.head_dim", int(p["dsa"]["head_dim"]), "u32")
    gw.add(f"{ARCH}.dsa.norm_eps", float(p["dsa"]["norm_eps"]), "f32")
    gw.add(f"{ARCH}.mtp.depth", int(p["mtp"]["depth"]) if has_mtp else 0, "u32")
    gw.add("tokenizer.ggml.model", "tekken", "string")
    gw.add("tokenizer.ggml.pre", "tekken_v15", "string")

    # Build GGUF v3 header + tensor directory with relative offsets aligned to DEFAULT_ALIGNMENT
    hdr = bytearray()
    hdr += struct.pack("<I", GGUF_MAGIC)
    hdr += struct.pack("<I", 3)
    hdr += struct.pack("<Q", len(specs))
    hdr += struct.pack("<Q", len(gw.metadata))
    for k, (tname, val) in gw.metadata.items():
        hdr += gw._kv_bytes(k, tname, val)
    rel_off = 0
    rel_offsets: list[int] = []
    for gguf_name, _, form, ne in specs:
        nb = gguf_name.encode("utf-8")
        hdr += struct.pack("<Q", len(nb)) + nb
        hdr += struct.pack("<I", len(ne))
        hdr += struct.pack(f"<{len(ne)}Q", *ne)
        hdr += struct.pack("<I", TYPE_ID[form])
        hdr += struct.pack("<Q", rel_off)
        rel_offsets.append(rel_off)
        sz = _expected_bytes(form, ne)
        rel_off += (sz + DEFAULT_ALIGNMENT - 1) // DEFAULT_ALIGNMENT * DEFAULT_ALIGNMENT
    hdr_pad = (-len(hdr)) % DEFAULT_ALIGNMENT
    hdr += b"\x00" * hdr_pad
    gguf_hdr = bytes(hdr)
    gguf_data_base = len(gguf_hdr)

    gguf_kv_meta = {k: val for k, (_, val) in gw.metadata.items()}
    tensors_meta = {
        gguf_name: {
            "type_id": TYPE_ID[form],
            "shape": ne,
            "offset": gguf_data_base + r_off,
            "bytes": _expected_bytes(form, ne),
        }
        for (gguf_name, _, form, ne), r_off in zip(specs, rel_offsets)
    }

    partial, w = S.stage_pack(out)
    ok = False
    try:
        t_start = time.time()
        print(f"nemochonk: packing {len(specs)} non-routed tensors ({'MXFP8' if pack_mxfp8 else 'BF16'}) ...", flush=True)
        # 1. GGUF section (header + aligned tensor payloads)
        def gguf_chunks():
            yield gguf_hdr
            for _, ck_name, form, ne in specs:
                payload = _encode_tensor(ck, ck_name, form)
                want = _expected_bytes(form, ne)
                if len(payload) != want:
                    raise S.ConvertError(f"{ck_name}: encoded {len(payload)} B, expected {want} B")
                yield payload
                pad = (-len(payload)) % DEFAULT_ALIGNMENT
                if pad:
                    yield b"\x00" * pad

        w.add_chunks("gguf", gguf_chunks())
        print(f"nemochonk: gguf section done in {time.time() - t_start:.1f}s", flush=True)

        # 2. Routed trunk experts (`experts` + `experts.layout` v8 non-gated)
        def expert_jobs(prefixes: list[str]):
            for pref in prefixes:
                entries = _build_expert_entries(ck, pref, n_expert)
                for s in range(0, n_expert, EXPERTS_PER_JOB):
                    yield entries[s : s + EXPERTS_PER_JOB]

        if moe_blocks:
            t_exp = time.time()
            print(f"nemochonk: repacking {len(moe_blocks)} x {n_expert} trunk MXFP4 experts ({workers} workers) ...", flush=True)
            trunk_prefixes = [f"layers.{blk.mixer_slot}" for blk in moe_blocks]
            if workers <= 1:
                def trunk_chunks():
                    for j in expert_jobs(trunk_prefixes):
                        res = _repack_expert_chunk(j)
                        if isinstance(res, str):
                            raise S.ConvertError(res)
                        yield res
                w.add_chunks("experts", trunk_chunks())
            else:
                with multiprocessing.Pool(workers) as pool:
                    def trunk_chunks_mp():
                        for res in S.bounded_imap(pool, _repack_expert_chunk, expert_jobs(trunk_prefixes), workers * 2):
                            if isinstance(res, str):
                                raise S.ConvertError(res)
                            yield res
                    w.add_chunks("experts", trunk_chunks_mp())
            print(f"nemochonk: trunk experts done in {time.time() - t_exp:.1f}s", flush=True)

            total_trunk_exp = len(moe_blocks) * layer_bytes
            layout_lines = [
                f"# experts v8: layer gu_type d_type offset blob_bytes up_type "
                f"(n_expert {n_expert}, total {total_trunk_exp}, non_gated 1, clamped_relu2 {p['squared_relu_tanh_clamp_scale']})"
            ]
            for i, blk in enumerate(moe_blocks):
                layout_lines.append(f"{blk.block_idx} {MXFP4} {MXFP4} {i * layer_bytes} {blob_bytes} -1")
            w.add_bytes("experts.layout", ("\n".join(layout_lines) + "\n").encode("utf-8"))

        # 3. MTP routed experts (`mtp/experts` + `mtp/experts.layout`)
        if has_mtp and "mtp_layers.0.experts.0.w1.weight" in ck.t:
            t_m = time.time()
            print(f"nemochonk: repacking 1 x {n_expert} MTP MXFP4 experts ...", flush=True)
            if workers <= 1:
                def mtp_chunks():
                    for j in expert_jobs(["mtp_layers.0"]):
                        res = _repack_expert_chunk(j)
                        if isinstance(res, str):
                            raise S.ConvertError(res)
                        yield res
                w.add_chunks("mtp/experts", mtp_chunks())
            else:
                with multiprocessing.Pool(workers) as pool:
                    def mtp_chunks_mp():
                        for res in S.bounded_imap(pool, _repack_expert_chunk, expert_jobs(["mtp_layers.0"]), workers * 2):
                            if isinstance(res, str):
                                raise S.ConvertError(res)
                            yield res
                    w.add_chunks("mtp/experts", mtp_chunks_mp())
            print(f"nemochonk: MTP experts done in {time.time() - t_m:.1f}s", flush=True)
            mtp_layout = (
                f"# experts v8: layer gu_type d_type offset blob_bytes up_type "
                f"(n_expert {n_expert}, total {layer_bytes}, non_gated 1, clamped_relu2 {p['squared_relu_tanh_clamp_scale']})\n"
                f"0 {MXFP4} {MXFP4} 0 {blob_bytes} -1\n"
            )
            w.add_bytes("mtp/experts.layout", mtp_layout.encode("utf-8"))

        # 4. Separable Pixtral Vision Encoder (`vision/pixtral` + `vision/pixtral.index`)
        if vision_keys:
            vis_index = []
            vis_off = 0
            for k in vision_keys:
                _, _, dt, shape, nbytes = ck.t[k]
                vis_index.append({"name": k, "dtype": dt, "shape": shape, "offset": vis_off, "bytes": nbytes})
                vis_off += nbytes

            def vis_chunks():
                for k in vision_keys:
                    yield ck.read_raw(k)

            w.add_chunks("vision/pixtral", vis_chunks())
            w.add_bytes("vision/pixtral.index", (json.dumps(vis_index, indent=2) + "\n").encode("utf-8"))

        # 5. Tokenizer (`tokenizer/tekken.json` + Basalt C++ BPE sections)
        tekken_path = ck.dir / "tekken.json"
        if tekken_path.is_file():
            raw_tekken = tekken_path.read_bytes()
            w.add_bytes("tokenizer/tekken.json", raw_tekken)
            t_tok = time.time()
            tok_secs = _build_basalt_tokenizer_sections(json.loads(raw_tekken.decode("utf-8")))
            for sec_name, sec_bytes in tok_secs.items():
                w.add_bytes(sec_name, sec_bytes)
            print(f"nemochonk: tokenizer sections done in {time.time() - t_tok:.1f}s", flush=True)

        # 6. Metadata (`meta`, including `gguf_kv` and `tensors` for ModelFile::register_gguf_view)
        meta = {
            "arch": ARCH,
            "name": name or "NemoChonk-Nano-95B-A7B-Preview",
            "pack_mxfp8": pack_mxfp8,
            "has_mtp": has_mtp,
            "has_vision": bool(vision_keys),
            "vision_tensors": len(vision_keys),
            "gguf_kv": gguf_kv_meta,
            "tensors": tensors_meta,
            "geometry": {
                "block_count": n_blocks,
                "embedding_length": int(p["dim"]),
                "vocab_size": int(p["vocab_size"]),
                "context_length": int(p["max_position_embeddings"]),
                "feed_forward_length": int(p["hidden_dim"]),
                "attention_head_count": int(p["n_heads"]),
                "attention_head_count_kv": int(p["n_kv_heads"]),
                "attention_head_dim": int(p["head_dim"]),
                "norm_eps": float(p["norm_eps"]),
                "wide_residual_streams": int(p["residual"]["wide_residual"]["num_residuals"]),
                "wide_residual_max_forget": float(p["residual"]["wide_residual"]["retention"]["max_forget"]),
                "hybrid_layer_pattern": p["hybrid_layer_pattern"],
                "blocks": [
                    {
                        "block": blk.block_idx,
                        "mixer": blk.mixer_type,
                        "ffn": blk.ffn_type,
                        "mixer_slot": blk.mixer_slot,
                        "dense_ffn_slot": blk.dense_ffn_slot,
                    }
                    for blk in ck.blocks
                ],
                "gdp": p["gdp"],
                "dsa": {
                    "topk": int(p["dsa"]["topk"]),
                    "n_heads": int(p["dsa"]["n_heads"]),
                    "head_dim": int(p["dsa"]["head_dim"]),
                    "norm_eps": float(p["dsa"]["norm_eps"]),
                    "fp8_indexer": bool(p["dsa"]["fp8_indexer"]),
                    "fp8_kv_cache": bool(p["dsa"]["fp8_kv_cache"]),
                },
                "moe": {
                    "expert_count": n_expert,
                    "expert_used_count": int(p["moe"]["num_experts_per_tok"]),
                    "expert_hidden_dim": n_ff_exp,
                    "expert_latent_dim": n_lat,
                    "num_shared_experts": int(p["moe"]["num_shared_experts"]),
                    "routed_scale": float(p["moe"]["routed_scale"]),
                    "shortcut_moe_pos1": bool(p["moe"]["shortcut_moe_pos1"]),
                    "non_gated": True,
                    "clamped_relu2_limit": float(p["squared_relu_tanh_clamp_scale"]),
                    "router_bias_space": p["moe"]["router_bias_space"],
                    "renorm_strategy": p["moe"]["renorm_strategy"],
                },
                "mtp": p.get("mtp"),
                "vision_encoder": p.get("vision_encoder") if vision_keys else None,
            },
        }
        w.add_bytes("meta", (json.dumps(meta, indent=2) + "\n").encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            finally:
                partial.unlink(missing_ok=True)

    S.publish_pack(partial, out, force)
    return meta


def build(a, Job, source_record) -> None:
    """Entrypoint called by tools/convert/convert.py --checkpoint DIR --out MODEL.basalt."""
    del Job, source_record
    workers = a.workers or min(os.cpu_count() or 4, 16)
    build_pack(
        a.checkpoint,
        a.out,
        pack_mxfp8=not getattr(a, "no_pack_mxfp8", False),
        include_vision=not getattr(a, "no_vision", False),
        workers=workers,
        force=bool(a.force),
        name=getattr(a, "name", None),
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Convert Mistral NemoChonk checkpoint to .basalt pack.")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--verify", default=None, help="Verify an existing nemochonk .basalt pack (SHA-256 + bounds)")
    ap.add_argument("--no-pack-mxfp8", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--name", default=None)
    ns = ap.parse_args()
    if ns.verify:
        res = verify_nemochonk_pack(ns.verify, workers=ns.workers)
        print(json.dumps(res, indent=2))
        raise SystemExit(0 if res["ok"] else 1)
    if not ns.checkpoint or not ns.out:
        ap.error("--checkpoint and --out are required unless --verify is given")
    build_pack(
        ns.checkpoint,
        ns.out,
        pack_mxfp8=not ns.no_pack_mxfp8,
        include_vision=not ns.no_vision,
        workers=ns.workers,
        force=ns.force,
        name=ns.name,
    )
    res = verify_nemochonk_pack(ns.out, workers=ns.workers)
    print("verify:", json.dumps(res, indent=2), flush=True)
    if not res["ok"]:
        raise SystemExit(1)
