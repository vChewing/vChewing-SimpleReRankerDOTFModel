# (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
# ====================
# This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

"""Small char-level DOTF (decoder-only transformer) forward/backward in numpy.

This is the reference implementation used for training and for checking the
Swift DOTFSupport model implementation. It intentionally has no dependencies
beyond numpy.
"""

from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np

PAD, UNK, BOS = 0, 1, 2
SPECIALS = ["<pad>", "<unk>", "<bos>"]
MAGIC = b"DOTF0001"
EPS = 1e-5


def config_from_args(*, layers: int, heads: int, dim: int, ffn: int, ctx: int,
                     chars: list[str]) -> dict[str, Any]:
    if dim % heads != 0:
        raise ValueError("dim must be divisible by heads")
    return {
        "layers": layers,
        "heads": heads,
        "dim": dim,
        "ffn": ffn,
        "ctx": ctx,
        "chars": list(chars),
        "specials": list(SPECIALS),
        "vocab_size": len(chars) + 3,
    }


def layer_names(i: int) -> list[str]:
    return [
        f"l{i}.ln1_g", f"l{i}.ln1_b", f"l{i}.wqkv", f"l{i}.bqkv",
        f"l{i}.wo", f"l{i}.bo", f"l{i}.ln2_g", f"l{i}.ln2_b",
        f"l{i}.w1", f"l{i}.b1", f"l{i}.w2", f"l{i}.b2",
    ]


def tensor_names(cfg: dict[str, Any]) -> list[str]:
    out = ["tok_emb", "pos_emb", "lnf_g", "lnf_b", "wout", "bout"]
    for i in range(cfg["layers"]):
        out.extend(layer_names(i))
    return out


def init_params(cfg: dict[str, Any], seed: int = 1234) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    d = cfg["dim"]
    v = cfg["vocab_size"]
    f = cfg["ffn"]

    def normal(shape, scale=0.02):
        return rng.normal(0.0, scale, shape).astype(np.float64)

    p: dict[str, np.ndarray] = {
        "tok_emb": normal((v, d)),
        "pos_emb": normal((cfg["ctx"], d)),
        "lnf_g": np.ones(d, dtype=np.float64),
        "lnf_b": np.zeros(d, dtype=np.float64),
        "wout": normal((d, v)),
        "bout": np.zeros(v, dtype=np.float64),
    }
    for i in range(cfg["layers"]):
        p[f"l{i}.ln1_g"] = np.ones(d, dtype=np.float64)
        p[f"l{i}.ln1_b"] = np.zeros(d, dtype=np.float64)
        p[f"l{i}.wqkv"] = normal((d, 3 * d))
        p[f"l{i}.bqkv"] = np.zeros(3 * d, dtype=np.float64)
        p[f"l{i}.wo"] = normal((d, d), 0.02 / np.sqrt(max(1, cfg["layers"])))
        p[f"l{i}.bo"] = np.zeros(d, dtype=np.float64)
        p[f"l{i}.ln2_g"] = np.ones(d, dtype=np.float64)
        p[f"l{i}.ln2_b"] = np.zeros(d, dtype=np.float64)
        p[f"l{i}.w1"] = normal((d, f))
        p[f"l{i}.b1"] = np.zeros(f, dtype=np.float64)
        p[f"l{i}.w2"] = normal((f, d), 0.02 / np.sqrt(max(1, cfg["layers"])))
        p[f"l{i}.b2"] = np.zeros(d, dtype=np.float64)
    return p


def ln_forward(x: np.ndarray, g: np.ndarray, b: np.ndarray):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + EPS)
    xhat = (x - mu) * inv
    return xhat * g + b, (xhat, inv, g)


def ln_backward(dy: np.ndarray, cache):
    xhat, inv, g = cache
    dxhat = dy * g
    dx = inv * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))
    dgamma = (dy * xhat).sum(axis=tuple(range(dy.ndim - 1)))
    dbeta = dy.sum(axis=tuple(range(dy.ndim - 1)))
    return dx, dgamma, dbeta


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def gelu_grad(x: np.ndarray) -> np.ndarray:
    c = 0.7978845608028654
    u = c * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * x * x)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def forward(params: dict[str, np.ndarray], x: np.ndarray, cfg: dict[str, Any],
            need_cache: bool = True):
    """x: int array [B, T]. Returns (logits, cache)."""
    x = np.asarray(x, dtype=np.int64)
    b, t = x.shape
    d = cfg["dim"]
    hdim = d // cfg["heads"]
    heads = cfg["heads"]
    h = params["tok_emb"][x] + params["pos_emb"][:t]

    layers_cache = []
    for i in range(cfg["layers"]):
        ln1, c1 = ln_forward(h, params[f"l{i}.ln1_g"], params[f"l{i}.ln1_b"])
        qkv = ln1 @ params[f"l{i}.wqkv"] + params[f"l{i}.bqkv"]
        q, k, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(b, t, heads, hdim).transpose(0, 2, 1, 3)
        k = k.reshape(b, t, heads, hdim).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, heads, hdim).transpose(0, 2, 1, 3)
        scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(hdim)
        mask = np.triu(np.ones((t, t), dtype=bool), 1)
        scores = np.where(mask, -1.0e30, scores)
        att = softmax(scores, axis=-1)
        out = (att @ v).transpose(0, 2, 1, 3).reshape(b, t, d)
        proj = out @ params[f"l{i}.wo"] + params[f"l{i}.bo"]
        h2 = h + proj
        ln2, c2 = ln_forward(h2, params[f"l{i}.ln2_g"], params[f"l{i}.ln2_b"])
        ff1 = ln2 @ params[f"l{i}.w1"] + params[f"l{i}.b1"]
        ff2 = gelu(ff1)
        ff = ff2 @ params[f"l{i}.w2"] + params[f"l{i}.b2"]
        h = h2 + ff
        layers_cache.append({
            "ln1": c1, "ln1_out": ln1, "q": q, "k": k, "v": v,
            "att": att, "out": out, "ln2": c2, "ln2_out": ln2,
            "ff1": ff1, "ff2": ff2,
        })

    xnf, c_f = ln_forward(h, params["lnf_g"], params["lnf_b"])
    logits = xnf @ params["wout"] + params["bout"]
    cache = {
        "x": x, "T": t, "layers": layers_cache, "lnf": c_f,
        "xnf": xnf, "h": h,
    } if need_cache else None
    return logits, cache


def backward(params: dict[str, np.ndarray], cache: dict[str, Any],
             dlogits: np.ndarray, cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    x = cache["x"]
    b, t = x.shape
    d = cfg["dim"]
    hdim = d // cfg["heads"]
    heads = cfg["heads"]
    grads = {name: np.zeros_like(val, dtype=np.float64) for name, val in params.items()}

    xnf = cache["xnf"]
    grads["wout"] = xnf.reshape(-1, d).T @ dlogits.reshape(-1, cfg["vocab_size"])
    grads["bout"] = dlogits.sum(axis=(0, 1))
    d_xnf = dlogits @ params["wout"].T
    d_h, dg, db = ln_backward(d_xnf, cache["lnf"])
    grads["lnf_g"] += dg
    grads["lnf_b"] += db

    for i in reversed(range(cfg["layers"])):
        lc = cache["layers"][i]
        dh = d_h
        # MLP branch
        grads[f"l{i}.w2"] = lc["ff2"].reshape(-1, cfg["ffn"]).T @ dh.reshape(-1, d)
        grads[f"l{i}.b2"] = dh.sum(axis=(0, 1))
        d_ff2 = dh @ params[f"l{i}.w2"].T
        d_ff1 = d_ff2 * gelu_grad(lc["ff1"])
        grads[f"l{i}.w1"] = lc["ln2_out"].reshape(-1, d).T @ d_ff1.reshape(-1, cfg["ffn"])
        grads[f"l{i}.b1"] = d_ff1.sum(axis=(0, 1))
        d_ln2 = d_ff1 @ params[f"l{i}.w1"].T
        d_h2 = dh
        dx, dg, db = ln_backward(d_ln2, lc["ln2"])
        grads[f"l{i}.ln2_g"] += dg
        grads[f"l{i}.ln2_b"] += db
        d_h2 = d_h2 + dx

        # Attention branch
        d_proj = d_h2
        grads[f"l{i}.wo"] = lc["out"].reshape(-1, d).T @ d_proj.reshape(-1, d)
        grads[f"l{i}.bo"] = d_proj.sum(axis=(0, 1))
        d_out = (d_proj @ params[f"l{i}.wo"].T).reshape(b, t, heads, hdim).transpose(0, 2, 1, 3)
        d_att = d_out @ lc["v"].transpose(0, 1, 3, 2)
        d_v = lc["att"].transpose(0, 1, 3, 2) @ d_out
        d_scores = lc["att"] * (d_att - (d_att * lc["att"]).sum(axis=-1, keepdims=True))
        d_q = (d_scores @ lc["k"]) / np.sqrt(hdim)
        d_k = (d_scores.transpose(0, 1, 3, 2) @ lc["q"]) / np.sqrt(hdim)
        dq = d_q.transpose(0, 2, 1, 3).reshape(b, t, d)
        dk = d_k.transpose(0, 2, 1, 3).reshape(b, t, d)
        dv = d_v.transpose(0, 2, 1, 3).reshape(b, t, d)
        d_qkv = np.concatenate([dq, dk, dv], axis=-1)
        grads[f"l{i}.wqkv"] = lc["ln1_out"].reshape(-1, d).T @ d_qkv.reshape(-1, 3 * d)
        grads[f"l{i}.bqkv"] = d_qkv.sum(axis=(0, 1))
        d_ln1 = d_qkv @ params[f"l{i}.wqkv"].T
        dx, dg, db = ln_backward(d_ln1, lc["ln1"])
        grads[f"l{i}.ln1_g"] += dg
        grads[f"l{i}.ln1_b"] += db
        d_h = d_h2 + dx

    np.add.at(grads["tok_emb"], x, d_h)
    grads["pos_emb"][:t] += d_h.sum(axis=0)
    return grads


def score_candidate(model_params: dict[str, np.ndarray], cfg: dict[str, Any],
                    context: str, candidate: str, ids: dict[str, int]) -> float:
    """Return log10 P(candidate | context) using a sliding causal window."""
    ctx_chars = list(context)[-max(0, cfg["ctx"] - 1):]
    ctx_ids = [ids.get(ch, UNK) for ch in ctx_chars]
    cand_ids = [ids.get(ch, UNK) for ch in candidate]
    if not cand_ids:
        return 0.0
    total = 0.0
    left = [BOS] + ctx_ids
    pos = 0
    while pos < len(cand_ids):
        room = cfg["ctx"] - 1
        chunk = cand_ids[pos:pos + max(1, room)]
        ctx_keep = left[-(cfg["ctx"] - len(chunk)):]
        seq = ctx_keep + chunk
        logits, _ = forward(model_params, np.array([seq], dtype=np.int64), cfg, need_cache=False)
        # Candidate token j is predicted from logits at position len(ctx_keep)-1+j.
        for j, tok in enumerate(chunk):
            row = logits[0, len(ctx_keep) - 1 + j].astype(np.float64)
            row -= row.max()
            lse = np.log(np.exp(row).sum())
            total += (row[tok] - lse) / np.log(10.0)
        left = (left + chunk)[-(cfg["ctx"] - 1):]
        pos += len(chunk)
    return float(total)


def save_model(path: str, params: dict[str, np.ndarray], cfg: dict[str, Any]) -> bytes:
    data = bytearray()
    tensors = []
    for name in tensor_names(cfg):
        arr = np.asarray(params[name], dtype="<f4")
        offset = len(data)
        data.extend(arr.tobytes())
        tensors.append({"name": name, "shape": list(arr.shape), "offset": offset})
    header = {
        "format": "dotf-v1",
        "config": cfg,
        "tensors": tensors,
    }
    hb = json.dumps(header, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    blob = MAGIC + struct.pack("<I", len(hb)) + hb + bytes(data)
    with open(path, "wb") as f:
        f.write(blob)
    return blob


def load_model(path: str):
    with open(path, "rb") as f:
        blob = f.read()
    if blob[:8] != MAGIC:
        raise ValueError("bad DOTF magic")
    hlen = struct.unpack("<I", blob[8:12])[0]
    header = json.loads(blob[12:12 + hlen].decode("utf-8"))
    payload = blob[12 + hlen:]
    cfg = header["config"]
    params = {}
    for entry in header["tensors"]:
        name = entry["name"]
        shape = entry["shape"]
        off = entry["offset"]
        count = 1
        for s in shape:
            count *= s
        arr = np.frombuffer(payload, dtype="<f4", count=count, offset=off).reshape(shape).copy()
        params[name] = arr
    return params, cfg
