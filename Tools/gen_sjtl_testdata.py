#!/usr/bin/env python3
# (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
# ====================
# This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

"""Generate self-contained synthetic SJTL fixtures for the Swift reader tests.

The fixtures are deterministic random models written in the SJTL0001-0006
binary layout.  The expected log-likelihoods are computed by a small independent
Python forward pass below; nothing here is copied from another project.
"""

from __future__ import annotations

import math
import random
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Sources" / "DOTFSupportMaterials4Tests" / "Resources" / "sjtl"

HEADER_SIZES = {1: 100, 2: 116, 3: 212, 4: 244, 5: 248, 6: 256}
LN_EPS = 1e-5
HAS_BOUNDARY = False

# Example sentences used for the synthetic fixture vocabulary and test items.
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

# Simple word segmentations for the example sentences.  Every prefix/word pair
# below becomes one test item: the prefix is the context and the word is the
# candidate.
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

# All unique characters from the example sentences form the fixture
# vocabularies (79 characters plus 3 or 4 special tokens).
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

# Boundary/v6 cases, also drawn from the example sentences.
V6_ITEMS = [
    ("非常的新鮮，非常的", "美味"),
    ("已經等不及了，快端上來", "罷"),
    ("鴨蛋莫鴨蛋，牡蠣莫", "牡蠣"),
    ("既然是這樣的話，後半段也可以放出來的", "罷"),
    ("這麼簡單的表達式，想必自己也能推出來的", "罷"),
    ("逸一時，誤一世，逸久逸久罷已", "齡"),
]


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def make_chars(count: int) -> list[str]:
    chars = list(CHAR_POOL)
    i = 0
    while len(chars) < count:
        ch = chr(0x4E00 + i)
        if ch not in chars:
            chars.append(ch)
        i += 1
    return chars[:count]


def make_vector(n: int, rng: random.Random, weight: bool = False) -> list[float]:
    center = 1.0 if weight else 0.0
    return [f32(center + rng.gauss(0.0, 0.08)) for _ in range(n)]


def make_matrix(rows: int, cols: int, rng: random.Random, int8: bool):
    base = [[f32(rng.gauss(0.0, 0.08)) for _ in range(cols)] for _ in range(rows)]
    if not int8:
        return base, ("f32", base)

    qrows: list[list[int]] = []
    scales: list[float] = []
    dequantized: list[list[float]] = []
    for row in base:
        peak = max(abs(v) for v in row)
        scale = f32(peak / 127.0) if peak else f32(1.0)
        if scale == 0 or not math.isfinite(scale):
            scale = f32(1.0)
        q = [max(-127, min(127, int(round(v / scale)))) for v in row]
        qrows.append(q)
        scales.append(scale)
        dequantized.append([f32(qv * scale) for qv in q])
    return dequantized, ("int8", qrows, scales)


def build_model(version: int, weight_type: int, vocab: int, seed: int,
                left_len: int = 0, flags: int = 0, boundary_k: int = 0):
    rng = random.Random(seed)
    dim = 16
    layers = 2
    heads = 2
    ctx = 64
    int8 = weight_type == 1
    boundary = flags == 1
    specials = 4 if boundary else 3
    characters = make_chars(vocab - specials)

    weights = {}
    serialized = []

    def add_matrix(name: str, rows: int, cols: int):
        value, payload = make_matrix(rows, cols, rng, int8)
        weights[name] = value
        serialized.append(("matrix", payload))
        return value

    def add_vector(name: str, n: int, weight: bool = False):
        value = make_vector(n, rng, weight)
        weights[name] = value
        serialized.append(("vector", value))
        return value

    add_matrix("emb", vocab, dim)
    add_matrix("pos", ctx, dim)
    add_vector("lnfW", dim, True)
    add_vector("lnfB", dim)
    for layer in range(layers):
        prefix = f"l{layer}_"
        add_vector(prefix + "ln1W", dim, True)
        add_vector(prefix + "ln1B", dim)
        add_matrix(prefix + "qkvW", dim, 3 * dim)
        add_vector(prefix + "qkvB", 3 * dim)
        add_matrix(prefix + "projW", dim, dim)
        add_vector(prefix + "projB", dim)
        add_vector(prefix + "ln2W", dim, True)
        add_vector(prefix + "ln2B", dim)
        add_matrix(prefix + "fc1W", dim, 4 * dim)
        add_vector(prefix + "fc1B", 4 * dim)
        add_matrix(prefix + "fc2W", 4 * dim, dim)
        add_vector(prefix + "fc2B", dim)

    levels = [0.3, 2.0, 0.25, 0.6, 2.0, 0.5, 0.9, 2.0, 0.75, 1.2, 1.0, 1.0]
    spec = {
        "version": version,
        "weight_type": weight_type,
        "layers": layers,
        "heads": heads,
        "dim": dim,
        "ctx": ctx,
        "vocab": vocab,
        "characters": characters,
        "chat_alpha": 0.7,
        "chat_tau": 2.0,
        "chat_delta": 0.25 if version >= 2 else 0.0,
        "formal_alpha": 0.5,
        "formal_tau": 1.0,
        "formal_delta": 2.0 if version >= 2 else 0.0,
        "levels": levels,
        "ngram_sha": bytes((i * 17 + 3) & 0xFF for i in range(32)),
        "kn_sha": bytes((i * 29 + 7) & 0xFF for i in range(32)),
        "left_len": left_len,
        "flags": flags,
        "boundary_k": boundary_k,
    }
    model = {
        "spec": spec,
        "weights": weights,
        "serialized": serialized,
        "ids": {ord(ch): i + 3 for i, ch in enumerate(characters)},
        "sep_id": vocab - 1 if boundary else -1,
    }
    return model


def build_header(spec: dict) -> bytes:
    version = spec["version"]
    header = bytearray(HEADER_SIZES[version])
    header[0:8] = f"SJTL{version:04d}".encode("ascii")

    def u32(offset: int, value: int):
        struct.pack_into("<I", header, offset, value)

    def f64(offset: int, value: float):
        struct.pack_into("<d", header, offset, value)

    u32(8, version)
    u32(12, spec["weight_type"])
    u32(16, spec["layers"])
    u32(20, spec["heads"])
    u32(24, spec["dim"])
    u32(28, spec["ctx"])
    u32(32, spec["vocab"])
    f64(36, spec["chat_alpha"])
    f64(44, spec["chat_tau"])
    f64(52, spec["formal_alpha"])
    f64(60, spec["formal_tau"])
    header[68:100] = spec["ngram_sha"]

    if version >= 2:
        f64(100, spec["chat_delta"])
        f64(108, spec["formal_delta"])
    if version >= 3:
        for i, value in enumerate(spec["levels"]):
            f64(116 + 8 * i, value)
    if version >= 4:
        header[212:244] = spec["kn_sha"]
    if version >= 5:
        u32(244, spec["left_len"])
    if version == 6:
        u32(248, spec["flags"])
        u32(252, spec["boundary_k"])
    return bytes(header)


def save_model(model: dict, path: Path):
    spec = model["spec"]
    out = bytearray()
    out += build_header(spec)
    for ch in spec["characters"]:
        out += struct.pack("<I", ord(ch))
    for kind, payload in model["serialized"]:
        if kind == "vector":
            out += struct.pack(f"<{len(payload)}f", *payload)
        elif kind == "matrix":
            if spec["weight_type"] == 0:
                _, matrix = payload
                for row in matrix:
                    out += struct.pack(f"<{len(row)}f", *row)
            else:
                _, qrows, scales = payload
                for row in qrows:
                    out += struct.pack(f"<{len(row)}b", *row)
                out += struct.pack(f"<{len(scales)}f", *scales)
        else:
            raise AssertionError(kind)
    path.write_bytes(out)


def layer_norm(x: list[float], g: list[float], b: list[float]) -> list[float]:
    mean = sum(x) / len(x)
    var = sum((v - mean) ** 2 for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + LN_EPS)
    return [(x[i] - mean) * inv * g[i] + b[i] for i in range(len(x))]


def affine(x: list[float], w: list[list[float]], b: list[float]) -> list[float]:
    out = list(b)
    for i, xi in enumerate(x):
        if xi == 0:
            continue
        row = w[i]
        for j in range(len(out)):
            out[j] += xi * row[j]
    return out


def gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def forward_hidden(model: dict, ids: list[int]) -> list[list[float]]:
    w = model["weights"]
    spec = model["spec"]
    d = spec["dim"]
    heads = spec["heads"]
    hd = d // heads
    tlen = len(ids)
    h = [
        [w["emb"][tok][j] + w["pos"][t][j] for j in range(d)]
        for t, tok in enumerate(ids)
    ]
    for layer in range(spec["layers"]):
        p = f"l{layer}_"
        xn = [layer_norm(row, w[p + "ln1W"], w[p + "ln1B"]) for row in h]
        qkv = [affine(row, w[p + "qkvW"], w[p + "qkvB"]) for row in xn]
        out = [[0.0] * d for _ in range(tlen)]
        for t in range(tlen):
            ot = [0.0] * d
            for head in range(heads):
                off = head * hd
                q = qkv[t][off:off + hd]
                scores = []
                for j in range(t + 1):
                    k = qkv[j][d + off:d + off + hd]
                    dot = sum(q[z] * k[z] for z in range(hd)) / math.sqrt(hd)
                    scores.append(dot)
                m = max(scores)
                exps = [math.exp(s - m) for s in scores]
                total = sum(exps)
                for z in range(hd):
                    ot[off + z] = sum(
                        exps[j] / total * qkv[j][2 * d + off + z]
                        for j in range(t + 1)
                    )
            out[t] = ot
        h2 = []
        for t in range(tlen):
            proj = affine(out[t], w[p + "projW"], w[p + "projB"])
            h2.append([h[t][j] + proj[j] for j in range(d)])
        for t in range(tlen):
            ln2 = layer_norm(h2[t], w[p + "ln2W"], w[p + "ln2B"])
            ff1 = [gelu(v) for v in affine(ln2, w[p + "fc1W"], w[p + "fc1B"])]
            ff2 = affine(ff1, w[p + "fc2W"], w[p + "fc2B"])
            h[t] = [h2[t][j] + ff2[j] for j in range(d)]
    return [layer_norm(row, w["lnfW"], w["lnfB"]) for row in h]


def log_prob10(model: dict, hidden: list[float], target: int) -> float:
    w = model["weights"]
    spec = model["spec"]
    vocab = spec["vocab"]
    dim = spec["dim"]
    if target < 0 or target >= vocab:
        return 0.0
    logits = [
        sum(hidden[z] * w["emb"][tok][z] for z in range(dim))
        for tok in range(vocab)
    ]
    m = max(logits)
    total = sum(math.exp(lg - m) for lg in logits)
    return (logits[target] - m - math.log(total)) / math.log(10.0)


def encode_id(model: dict, ch: str) -> int:
    return model["ids"].get(ord(ch), 1)


def encode_key_ch(model: dict, ch: str) -> int:
    if model["spec"]["flags"] == 1 and ch == "\x00":
        return model["sep_id"]
    return encode_id(model, ch)


def model_ll(model: dict, key: str, candidate: str) -> float:
    spec = model["spec"]
    cand = list(candidate)
    if not cand:
        return 0.0
    if len(cand) > spec["ctx"] - 1:
        raise ValueError("candidate too long")
    key_runes = list(key)
    keep = spec["ctx"] - 1 - len(cand)
    if len(key_runes) > keep:
        key_runes = key_runes[len(key_runes) - keep:]
    ids = [2]
    ids.extend(encode_key_ch(model, ch) for ch in key_runes)
    base = len(ids)
    ids.extend(encode_id(model, ch) for ch in cand)
    hidden = forward_hidden(model, ids)
    total = 0.0
    for j in range(len(cand)):
        total += log_prob10(model, hidden[base - 1 + j], ids[base + j])
    return total


def is_han(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2EBEF
        or 0x30000 <= cp <= 0x3134F
        or 0x2F800 <= cp <= 0x2FA1F
        or cp == 0x3007
    )


def last_runes(text: str, n: int) -> str:
    if n <= 0:
        return ""
    chars = list(text)
    if len(chars) <= n:
        return text
    return "".join(chars[len(chars) - n:])


def context_key(before: str) -> str:
    tail: list[str] = []
    for ch in reversed(before):
        if len(tail) >= 2 or not is_han(ch):
            break
        tail.append(ch)
    if not tail:
        return "^"
    return "".join(reversed(tail))


def key_for(model: dict, before: str) -> str:
    left_len = model["spec"]["left_len"]
    if left_len > 0:
        return last_runes(before, left_len)
    return context_key(before)


def key_for_len(model: dict, before: str, n: int) -> str:
    spec = model["spec"]
    if spec["flags"] != 1 or spec["left_len"] <= 0:
        return key_for(model, before)
    raw = list(last_runes(before, spec["left_len"]))
    keep = spec["ctx"] - 1 - n

    def fit(chars: list[str]) -> list[str]:
        if keep <= 0:
            return []
        if len(chars) > keep:
            chars = chars[len(chars) - keep:]
        if chars and chars[0] == "\x00":
            chars = chars[1:]
        return chars

    long: list[str] = []
    for ch in raw:
        if is_han(ch):
            long.append(ch)
        elif long and long[-1] != "\x00":
            long.append("\x00")
    long = fit(long)
    han = sum(1 for ch in long if ch != "\x00")
    if han >= spec["boundary_k"]:
        return "".join(long)
    ship = context_key("".join(raw))
    if ship == "^":
        ship = ""
    return "".join(fit(list(ship)))


def fmt(value: float) -> str:
    return repr(value)


def main():
    v1_vocab = len(CHAR_POOL) + 3
    v6_vocab = len(CHAR_POOL) + 4
    models = {
        "synthetic-v1-f32.sjtl": build_model(1, 0, v1_vocab, 101, left_len=0, flags=0, boundary_k=0),
        "synthetic-v1-int8.sjtl": build_model(1, 1, v1_vocab, 102, left_len=0, flags=0, boundary_k=0),
        "synthetic-v2-int8.sjtl": build_model(2, 1, v1_vocab, 103, left_len=0, flags=0, boundary_k=0),
        "synthetic-v3-int8.sjtl": build_model(3, 1, v1_vocab, 104, left_len=0, flags=0, boundary_k=0),
        "synthetic-v4-int8.sjtl": build_model(4, 1, v1_vocab, 105, left_len=0, flags=0, boundary_k=0),
        "synthetic-v6-int8.sjtl": build_model(6, 1, v6_vocab, 106, left_len=62, flags=1, boundary_k=4),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        save_model(model, OUT / name)

    f32_model = models["synthetic-v1-f32.sjtl"]
    int8_model = models["synthetic-v1-int8.sjtl"]
    lines = []
    for before, candidate in ITEM_PAIRS:
        ll_f32 = model_ll(f32_model, before, candidate)
        ll_int8 = model_ll(int8_model, before, candidate)
        lines.append(f"{before}\t{candidate}\t{fmt(ll_f32)}\t{fmt(ll_int8)}")
    (OUT / "items.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    v6_model = models["synthetic-v6-int8.sjtl"]
    v6_lines = []
    for before, candidate in V6_ITEMS:
        n = len(candidate)
        key = key_for_len(v6_model, before, n)
        value = model_ll(v6_model, key, candidate)
        shown_key = key.replace("\x00", "|")
        v6_lines.append(f"{before}\t{n}\t{candidate}\t{shown_key}\t{fmt(value)}")
    (OUT / "items-v6.tsv").write_text("\n".join(v6_lines) + "\n", encoding="utf-8")
    print(f"wrote {len(models)} models and {len(lines)} + {len(v6_lines)} items to {OUT}")


if __name__ == "__main__":
    main()
