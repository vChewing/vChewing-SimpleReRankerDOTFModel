#!/usr/bin/env python3
# (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
# ====================
# This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

"""Generate deterministic synthetic PKSM0001/PKSM0002/PKSM0003 fixtures for the Swift reader tests.

The tiny GPT-2 models use the INMU example sentences below.
No Project Key code or weights are copied; the expected log10 probabilities are
computed by an independent Python forward pass below.
"""

from __future__ import annotations

import json
import math
import random
import struct
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Sources" / "DOTFSupportMaterials4Tests" / "Resources" / "pksm"
LN_EPS = 1e-5
CLS = 2
SEP = 3
UNK = 1
MAX_CONTEXT_PREFIX = 112
CONTEXT_STEP = 16
SOFT = set("，、：「」『』（）〈〉《》“”‘’—…·－ 　")

EXAMPLE_SENTENCES = [
    "非常的新鮮，非常的美味",
    "已經等不及了，快端上來罷",
    "已經品鑑得夠多了，快端下去罷",
    "鴨蛋莫鴨蛋，牡蠣莫牡蠣",
    "這是什麼梗啊，求雷普",
    "你是一個，一個一個一個",
    "請原諒我罷，我什麼都會做的",
    "既然是這樣的話，後半段也可以放出來的罷",
    "這麼簡單的表達式，想必自己也能推出來罷",
    "逸一時，誤一世，逸久逸久罷已齡",
]

SEGMENTATIONS = [
    ["非常", "的", "新鮮", "，", "非常", "的", "美味"],
    ["已經", "等不及", "了", "，", "快", "端", "上來", "罷"],
    ["已經", "品鑑", "得", "夠多", "了", "，", "快", "端", "下去", "罷"],
    ["鴨蛋", "莫", "鴨蛋", "，", "牡蠣", "莫", "牡蠣"],
    ["這", "是", "什麼", "梗", "啊", "，", "求", "雷普"],
    ["你", "是", "一個", "，", "一個", "一個", "一個"],
    ["請", "原諒", "我", "罷", "，", "我", "什麼", "都", "會", "做", "的"],
    ["既然", "是", "這樣", "的", "話", "，", "後半段", "也", "可以", "放", "出來", "的", "罷"],
    ["這麼", "簡單", "的", "表達式", "，", "想必", "自己", "也", "能", "推", "出來", "罷"],
    ["逸", "一時", "，", "誤", "一世", "，", "逸久", "逸久", "罷", "已", "齡"],
]

CHAR_POOL = list(dict.fromkeys("".join(EXAMPLE_SENTENCES)))


def segment_pairs(segmentations):
    pairs = []
    for words in segmentations:
        context = ""
        for word in words:
            pairs.append((context, word))
            context += word
    return pairs


ITEM_PAIRS = segment_pairs(SEGMENTATIONS)


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f16(value: float) -> float:
    return struct.unpack("<e", struct.pack("<e", value))[0]


def is_han(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2FFFF
    )


def make_vector(n: int, rng: random.Random, weight: bool = False) -> list[float]:
    center = 1.0 if weight else 0.0
    return [f32(center + rng.gauss(0.0, 0.08)) for _ in range(n)]


def make_matrix(rows: int, cols: int, rng: random.Random) -> list[list[float]]:
    return [[f32(rng.gauss(0.0, 0.12)) for _ in range(cols)] for _ in range(rows)]


def quantize_rows(matrix: list[list[float]]) -> tuple[list[float], list[list[int]]]:
    scales: list[float] = []
    rows: list[list[int]] = []
    for row in matrix:
        peak = max((abs(v) for v in row), default=0.0)
        scale = f32(peak / 127.0) if peak else f32(1.0)
        if scale == 0 or not math.isfinite(scale):
            scale = f32(1.0)
        q = [max(-127, min(127, int(round(v / scale)))) for v in row]
        scales.append(scale)
        rows.append(q)
    return scales, rows


def dequantize_rows(scales: list[float], rows: list[list[int]]) -> list[list[float]]:
    return [[f32(q * scale) for q in row] for row, scale in zip(rows, scales)]


def build_model(layers: int = 2, heads: int = 2, embd: int = 8, ctx: int = 64,
                seed: int = 503):
    rng = random.Random(seed)
    vocab = 5 + len(CHAR_POOL)
    model = {
        "layers": layers,
        "heads": heads,
        "embd": embd,
        "ctx": ctx,
        "vocab": vocab,
        "chars": list(CHAR_POOL),
        "wte": make_matrix(vocab, embd, rng),
        "pos": [f32(rng.gauss(0.0, 0.05)) for _ in range(ctx * embd)],
        "layers_w": [],
        "lnf_w": make_vector(embd, rng, True),
        "lnf_b": make_vector(embd, rng),
    }
    for _ in range(layers):
        model["layers_w"].append({
            "ln1_w": make_vector(embd, rng, True),
            "ln1_b": make_vector(embd, rng),
            "attn_w": make_matrix(embd, 3 * embd, rng),
            "attn_b": make_vector(3 * embd, rng),
            "proj_w": make_matrix(embd, embd, rng),
            "proj_b": make_vector(embd, rng),
            "ln2_w": make_vector(embd, rng, True),
            "ln2_b": make_vector(embd, rng),
            "fc_w": make_matrix(embd, 4 * embd, rng),
            "fc_b": make_vector(4 * embd, rng),
            "fc_proj_w": make_matrix(4 * embd, embd, rng),
            "fc_proj_b": make_vector(embd, rng),
        })
    return model


def codepoints_for(model: dict) -> list[int]:
    return [0] * 5 + [ord(ch) for ch in model["chars"]]


def quantize_model(model: dict) -> dict:
    out = dict(model)
    out["wte_scales"], out["wte_q"] = quantize_rows(model["wte"])
    out["wte"] = dequantize_rows(out["wte_scales"], out["wte_q"])
    layer_out = []
    for layer in model["layers_w"]:
        item = dict(layer)
        for key in ("attn", "proj", "fc", "fc_proj"):
            matrix_key = key + "_w"
            scales, q = quantize_rows(layer[matrix_key])
            item[key + "_scales"] = scales
            item[key + "_q"] = q
            item[matrix_key] = dequantize_rows(scales, q)
        layer_out.append(item)
    out["layers_w"] = layer_out
    return out


def quantize_v1_to_f16(model: dict) -> dict:
    out = dict(model)
    out["wte"] = [[f16(v) for v in row] for row in model["wte"]]
    out["pos"] = [f16(v) for v in model["pos"]]
    out["lnf_w"] = [f16(v) for v in model["lnf_w"]]
    out["lnf_b"] = [f16(v) for v in model["lnf_b"]]
    layer_out = []
    for layer in model["layers_w"]:
        item = {}
        for key, value in layer.items():
            if value and isinstance(value[0], list):
                item[key] = [[f16(v) for v in row] for row in value]
            else:
                item[key] = [f16(v) for v in value]
        layer_out.append(item)
    out["layers_w"] = layer_out
    return out


def write_v1(path: Path, model: dict):
    out = bytearray()
    out += b"PKSM0001"
    out += struct.pack("<5I", model["vocab"], model["layers"], model["heads"],
                       model["embd"], model["ctx"])
    out += struct.pack(f"<{model['vocab']}I", *codepoints_for(model))

    def vector(values: list[float]):
        out.extend(struct.pack(f"<{len(values)}e", *values))

    def matrix(rows: list[list[float]]):
        for row in rows:
            out.extend(struct.pack(f"<{len(row)}e", *row))

    matrix(model["wte"])
    vector(model["pos"])
    for layer in model["layers_w"]:
        vector(layer["ln1_w"])
        vector(layer["ln1_b"])
        matrix(layer["attn_w"])
        vector(layer["attn_b"])
        matrix(layer["proj_w"])
        vector(layer["proj_b"])
        vector(layer["ln2_w"])
        vector(layer["ln2_b"])
        matrix(layer["fc_w"])
        vector(layer["fc_b"])
        matrix(layer["fc_proj_w"])
        vector(layer["fc_proj_b"])
    vector(model["lnf_w"])
    vector(model["lnf_b"])
    path.write_bytes(out)


def write_v2(path: Path, model: dict, flags: int = 0, self_norm_logz: float | None = None):
    if self_norm_logz is not None:
        flags |= 2
    out = bytearray()
    out += b"PKSM0002"
    out += struct.pack("<6I", model["vocab"], model["layers"], model["heads"],
                       model["embd"], model["ctx"], flags)
    out += struct.pack(f"<{model['vocab']}I", *codepoints_for(model))

    def matrix(scales: list[float], rows: list[list[int]]):
        out.extend(struct.pack(f"<{len(scales)}f", *scales))
        for row in rows:
            out.extend(struct.pack(f"<{len(row)}b", *row))

    matrix(model["wte_scales"], model["wte_q"])
    out += struct.pack(f"<{len(model['pos'])}f", *model["pos"])
    for layer in model["layers_w"]:
        for key in ("ln1_w", "ln1_b"):
            out += struct.pack(f"<{len(layer[key])}f", *layer[key])
        matrix(layer["attn_scales"], layer["attn_q"])
        out += struct.pack(f"<{len(layer['attn_b'])}f", *layer["attn_b"])
        matrix(layer["proj_scales"], layer["proj_q"])
        out += struct.pack(f"<{len(layer['proj_b'])}f", *layer["proj_b"])
        for key in ("ln2_w", "ln2_b"):
            out += struct.pack(f"<{len(layer[key])}f", *layer[key])
        matrix(layer["fc_scales"], layer["fc_q"])
        out += struct.pack(f"<{len(layer['fc_b'])}f", *layer["fc_b"])
        matrix(layer["fc_proj_scales"], layer["fc_proj_q"])
        out += struct.pack(f"<{len(layer['fc_proj_b'])}f", *layer["fc_proj_b"])
    out += struct.pack(f"<{len(model['lnf_w'])}f", *model["lnf_w"])
    out += struct.pack(f"<{len(model['lnf_b'])}f", *model["lnf_b"])
    if flags & 2:
        assert self_norm_logz is not None
        out += struct.pack("<f", f32(self_norm_logz))
    path.write_bytes(out)



def pack_q4_g32(matrix: list[list[float]]) -> tuple[list[bytes], list[list[float]]]:
    """Pack a matrix as Group-32 symmetric INT4 blocks (18 B per 32 cols).

    Returns the packed row bytes (FP16 scale + 16 packed nibble bytes per group)
    and the dequantized float32 values used for the independent golden pass.
    """
    packed_rows: list[bytes] = []
    dequant_rows: list[list[float]] = []
    for row in matrix:
        if len(row) % 32 != 0:
            raise ValueError(f"cols={len(row)} must be a multiple of 32")
        packed = bytearray()
        dequant: list[float] = []
        for start in range(0, len(row), 32):
            group = row[start:start + 32]
            peak = max(abs(v) for v in group)
            scale = f32(f16(max(peak / 7.0, 1e-7)))
            nibbles = []
            for v in group:
                q = max(-7, min(7, int(round(v / scale))))
                nibbles.append(q + 8)
                dequant.append(f32(scale * q))
            packed.extend(struct.pack("<e", scale))
            for i in range(16):
                packed.append(nibbles[i] | (nibbles[16 + i] << 4))
        packed_rows.append(bytes(packed))
        dequant_rows.append(dequant)
    return packed_rows, dequant_rows


def quantize_model_q4(model: dict) -> dict:
    out = dict(model)
    out["wte_scales"], out["wte_q"] = quantize_rows(model["wte"])
    out["wte"] = dequantize_rows(out["wte_scales"], out["wte_q"])
    layer_out = []
    for layer in model["layers_w"]:
        item = dict(layer)
        for key in ("attn", "proj", "fc", "fc_proj"):
            matrix_key = key + "_w"
            packed, dequant = pack_q4_g32(layer[matrix_key])
            item[key + "_q4"] = packed
            item[matrix_key] = dequant
        layer_out.append(item)
    out["layers_w"] = layer_out
    return out


def write_v3(path: Path, model: dict, flags: int = 0, self_norm_logz: float | None = None):
    if model["embd"] % 32 != 0:
        raise ValueError("PKSM0003 requires embd % 32 == 0")
    if self_norm_logz is not None:
        flags |= 2
    out = bytearray()
    out += b"PKSM0003"
    out += struct.pack("<6I", model["vocab"], model["layers"], model["heads"],
                       model["embd"], model["ctx"], flags)
    out += struct.pack(f"<{model['vocab']}I", *codepoints_for(model))

    def vector(values: list[float]):
        out.extend(struct.pack(f"<{len(values)}f", *values))

    def int8_matrix(scales: list[float], rows: list[list[int]]):
        out.extend(struct.pack(f"<{len(scales)}f", *scales))
        for row in rows:
            out.extend(struct.pack(f"<{len(row)}b", *row))

    def q4_matrix(packed_rows: list[bytes]):
        for packed in packed_rows:
            out.extend(packed)

    int8_matrix(model["wte_scales"], model["wte_q"])
    vector(model["pos"])
    for layer in model["layers_w"]:
        vector(layer["ln1_w"])
        vector(layer["ln1_b"])
        q4_matrix(layer["attn_q4"])
        vector(layer["attn_b"])
        q4_matrix(layer["proj_q4"])
        vector(layer["proj_b"])
        vector(layer["ln2_w"])
        vector(layer["ln2_b"])
        q4_matrix(layer["fc_q4"])
        vector(layer["fc_b"])
        q4_matrix(layer["fc_proj_q4"])
        vector(layer["fc_proj_b"])
    vector(model["lnf_w"])
    vector(model["lnf_b"])
    if flags & 2:
        assert self_norm_logz is not None
        out += struct.pack("<f", f32(self_norm_logz))
    path.write_bytes(out)

def build_favored_model(favored: bool = True) -> dict:
    chars = ["候", "選", "字", "自"]
    vocab = 5 + len(chars)
    embd = 2
    ctx = 16
    empty_vec = [0.0] * embd
    layer = {
        "ln1_w": [0.0] * embd, "ln1_b": [0.0] * embd,
        "attn_w": [[0.0] * (3 * embd) for _ in range(embd)],
        "attn_b": [0.0] * (3 * embd),
        "proj_w": [[0.0] * embd for _ in range(embd)],
        "proj_b": [0.0] * embd,
        "ln2_w": [0.0] * embd, "ln2_b": [0.0] * embd,
        "fc_w": [[0.0] * (4 * embd) for _ in range(embd)],
        "fc_b": [0.0] * (4 * embd),
        "fc_proj_w": [[0.0] * embd for _ in range(4 * embd)],
        "fc_proj_b": [0.0] * embd,
    }
    wte = [[0.0] * embd for _ in range(vocab)]
    if favored:
        wte[5 + chars.index("自")] = [10.0, 0.0]
    return {
        "layers": 1, "heads": 1, "embd": embd, "ctx": ctx,
        "vocab": vocab, "chars": chars,
        "wte": wte,
        "pos": [0.0] * (ctx * embd),
        "layers_w": [layer],
        "lnf_w": empty_vec,
        "lnf_b": [1.0, 0.0] if favored else [0.0, 0.0],
    }


def layer_norm(x: list[float], w: list[float], b: list[float]) -> list[float]:
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + LN_EPS)
    return [(x[i] - mean) * inv * w[i] + b[i] for i in range(len(x))]


def affine(x: list[float], w: list[list[float]], b: list[float]) -> list[float]:
    out = list(b)
    for i, xi in enumerate(x):
        if xi == 0:
            continue
        row = w[i]
        for j in range(len(out)):
            out[j] += xi * row[j]
    return out


def gelu(v: float) -> float:
    return 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))


def forward_hidden(model: dict, ids: list[int]) -> list[list[float]]:
    d = model["embd"]
    heads = model["heads"]
    hd = d // heads
    h = [
        [model["wte"][tok][j] + model["pos"][t * d + j] for j in range(d)]
        for t, tok in enumerate(ids)
    ]
    for layer in model["layers_w"]:
        qkv = [affine(layer_norm(row, layer["ln1_w"], layer["ln1_b"]),
                      layer["attn_w"], layer["attn_b"]) for row in h]
        att = [[0.0] * d for _ in ids]
        for t in range(len(ids)):
            for head in range(heads):
                off = head * hd
                q = qkv[t][off:off + hd]
                scores = []
                for j in range(t + 1):
                    k = qkv[j][d + off:d + off + hd]
                    scores.append(sum(q[z] * k[z] for z in range(hd)) / math.sqrt(hd))
                mx = max(scores)
                exps = [math.exp(s - mx) for s in scores]
                total = sum(exps)
                for z in range(hd):
                    att[t][off + z] = sum(
                        exps[j] / total * qkv[j][2 * d + off + z] for j in range(t + 1)
                    )
        h2 = []
        for t in range(len(ids)):
            p = affine(att[t], layer["proj_w"], layer["proj_b"])
            h2.append([h[t][j] + p[j] for j in range(d)])
        new_h = []
        for t in range(len(ids)):
            ln2 = layer_norm(h2[t], layer["ln2_w"], layer["ln2_b"])
            ff1 = [gelu(v) for v in affine(ln2, layer["fc_w"], layer["fc_b"])]
            ff2 = affine(ff1, layer["fc_proj_w"], layer["fc_proj_b"])
            new_h.append([h2[t][j] + ff2[j] for j in range(d)])
        h = new_h
    return [layer_norm(row, model["lnf_w"], model["lnf_b"]) for row in h]


def model_score(model: dict, tokens: list[int], self_norm_logz: float | None = None) -> float:
    """Returns log10 P(tokens + [SEP] | [CLS]); tokens exclude [CLS]."""
    input_ids = [CLS] + tokens
    hidden = forward_hidden(model, input_ids)
    d = model["embd"]
    vocab = model["vocab"]
    total = 0.0
    for pos, target in enumerate(tokens + [SEP]):
        h = hidden[pos]
        if self_norm_logz is not None:
            log_z = self_norm_logz
        else:
            logits = [
                sum(h[z] * model["wte"][tok][z] for z in range(d))
                for tok in range(vocab)
            ]
            mx = max(logits)
            log_z = mx + math.log(sum(math.exp(v - mx) for v in logits))
        dot = sum(h[z] * model["wte"][target][z] for z in range(d))
        total += (dot - log_z) / math.log(10.0)
    return total


def token_id(model: dict, ch: str) -> int | None:
    if ch in model["chars"]:
        return 5 + model["chars"].index(ch)
    return None


def encode_candidate(model: dict, candidate: str) -> list[int]:
    return [token_id(model, ch) if token_id(model, ch) is not None else UNK for ch in candidate]


def encode_context(model: dict, context: str, longest: int) -> list[int]:
    sentence_before: list[int] = []
    han = 0
    for ch in reversed(context):
        if han >= MAX_CONTEXT_PREFIX:
            break
        cp = ord(ch)
        if is_han(ch):
            sentence_before.append(cp)
            han += 1
        elif ch not in SOFT and (not sentence_before or sentence_before[-1] != 0):
            sentence_before.append(0)
    if han == 0:
        return []
    sentence_before.reverse()
    prefix: list[int] = []
    for cp in reversed(sentence_before):
        if cp == 0:
            prefix.extend([CLS, SEP])
        else:
            tok = token_id(model, chr(cp))
            if tok is None:
                break
            prefix.append(tok)
    prefix.reverse()
    room = max(0, model["ctx"] - 1 - longest)
    if len(prefix) > room:
        start = len(prefix) - room
        start = min(len(prefix), ((start + CONTEXT_STEP - 1) // CONTEXT_STEP) * CONTEXT_STEP)
        prefix = prefix[start:]
    return prefix


def make_items() -> list[tuple[str, list[str]]]:
    groups: dict[str, list[str]] = {}

    def add(context: str, candidate: str):
        bucket = groups.setdefault(context, [])
        if candidate not in bucket:
            bucket.append(candidate)

    for before, word in ITEM_PAIRS:
        add(before, word)
    add("", "候選字")
    add("", "美味")
    add("非常的新鮮。非常的", "美味")
    add("非常的新鮮，非常的", "美味")
    add("非常A12新鮮", "美味")
    add("非常的新鮮" * 15, "美味")
    add("已經等不及了，快端上來", "罷")
    add("已經等不及了，快端上來", "美味")
    add("已經等不及了，快端上來", "快端上來")
    add("非常的新鮮", "美味龘")
    return list(groups.items())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = build_model()
    v1 = quantize_v1_to_f16(base)
    v2 = quantize_model(base)
    self_norm_logz = f32(math.log(base["vocab"]) + 0.25)
    base_q4 = build_model(layers=2, heads=2, embd=32, ctx=128, seed=503)
    v3 = quantize_model_q4(base_q4)
    v3_self_norm_logz = f32(math.log(v3["vocab"]) + 0.25)
    favored = build_favored_model()
    uniform = build_favored_model(favored=False)

    write_v1(OUT / "synthetic-v1-fp16.pksm", v1)
    write_v2(OUT / "synthetic-v2-int8.pksm", v2)
    write_v2(OUT / "synthetic-v2-int8-selfnorm.pksm", v2, self_norm_logz=self_norm_logz)
    write_v3(OUT / "synthetic-v3-q4.pksm", v3)
    write_v3(OUT / "synthetic-v3-q4-selfnorm.pksm", v3, self_norm_logz=v3_self_norm_logz)
    write_v1(OUT / "synthetic-v1-favored.pksm", favored)
    write_v1(OUT / "synthetic-v1-uniform.pksm", uniform)

    lines = []
    item_count = 0
    for context, candidates in make_items():
        longest = max(len(c) for c in candidates)
        prefix = encode_context(v1, context, longest)
        for candidate in candidates:
            cand = encode_candidate(v1, candidate)
            v1_score = model_score(v1, prefix + cand)
            v2_score = model_score(v2, prefix + cand)
            self_score = model_score(v2, prefix + cand, self_norm_logz=self_norm_logz)
            lines.append(
                "\t".join([
                    context, candidate, repr(v1_score), repr(v2_score), repr(self_score)
                ])
            )
            item_count += 1
    (OUT / "items-pksm.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    v3_lines = []
    for context, candidates in make_items():
        longest = max(len(c) for c in candidates)
        prefix = encode_context(v3, context, longest)
        for candidate in candidates:
            cand = encode_candidate(v3, candidate)
            v3_score = model_score(v3, prefix + cand)
            v3_self_score = model_score(v3, prefix + cand, self_norm_logz=v3_self_norm_logz)
            v3_lines.append(
                "\t".join([context, candidate, repr(v3_score), repr(v3_self_score)])
            )
    (OUT / "items-pksm-v3.tsv").write_text("\n".join(v3_lines) + "\n", encoding="utf-8")
    favored_path = OUT / "synthetic-v1-favored.pksm"
    favored_crc = zlib.crc32(favored_path.read_bytes()) & 0xFFFFFFFF
    manifest = {
        "schema": "vchewing-rerank-v1",
        "weight": 1.0,
        "margin": 0.0,
        "tau": 0.0,
        "context_runes": favored["ctx"],
        "max_candidates": 8,
        "min_syllables": 1,
        "max_syllables": favored["ctx"] - 1,
        "score_base": "log10",
        "identifier": "org.vchewing.rerank.pksm.fixture.favored",
        "model": favored_path.name,
        "model_crc32": f"{favored_crc:08x}",
        "model_version": "1",
    }
    (OUT / "manifest-favored.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote 7 models, {item_count} items, and manifest-favored.json to {OUT}")


if __name__ == "__main__":
    main()
