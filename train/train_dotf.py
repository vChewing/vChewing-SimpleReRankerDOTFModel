#!/usr/bin/env python3
# (c) 2026 and onwards The vChewing Project (LGPL v3.0 License or later).
# ====================
# This code is released under the SPDX-License-Identifier: `LGPL-3.0-or-later`.

"""Train a small DOTF (char-level decoder-only transformer) and update the
existing `vchewing-rerank-v1` manifest's model path and checksum.

The trainer does not generate host policy fields. To create a new manifest,
run the reranker's `--write-draft-manifest` command and calibrate its policy
values separately.

Usage:
    python3 train/train_dotf.py --corpus RawTexts/GenshinChronicle/sample-article-about-genshin-teyvat-story.txt --out-dir .
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dotf_numpy as dn  # noqa: E402

# NumPy/Accelerate on some macOS builds emits spurious floating point flags
# from BLAS matmuls even when every output element is finite. Training checks
# the loss and gradients explicitly below.
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(all="ignore")


def read_corpus(path: str) -> tuple[list[str], list[Path]]:
    p = Path(path)
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*.txt") if f.is_file())
    if not files:
        raise SystemExit(f"no .txt corpus files under {path}")
    lines: list[str] = []
    for f in files:
        for raw in f.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("//"):
                continue
            lines.append(s)
    if not lines:
        raise SystemExit("corpus is empty")
    return lines, files


def build_vocab(lines: list[str], min_freq: int, max_chars: int) -> list[str]:
    counts = Counter("".join(lines))
    chars = [c for c, n in sorted(counts.items(), key=lambda kv: (-kv[1], ord(kv[0])))
             if n >= min_freq]
    if max_chars > 0:
        chars = chars[:max_chars]
    return chars


def make_chunks(lines: list[str], vocab: dict[str, int], ctx: int) -> list[np.ndarray]:
    chunks: list[np.ndarray] = []
    for line in lines:
        toks = [vocab.get(c, dn.UNK) for c in line]
        pos = 0
        while pos < len(toks):
            piece = toks[pos:pos + ctx - 1]
            chunks.append(np.asarray([dn.BOS] + piece, dtype=np.int64))
            if pos + len(piece) >= len(toks):
                break
            pos += max(1, len(piece) - 1)
    return chunks


def batch_from_chunks(chunks: list[np.ndarray], idx: np.ndarray):
    seqs = [chunks[i] for i in idx]
    t = max(len(s) for s in seqs)
    x = np.zeros((len(seqs), t), dtype=np.int64)
    y = np.zeros((len(seqs), t), dtype=np.int64)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s
        if len(s) > 1:
            y[i, :len(s) - 1] = s[1:]
    mask = y != dn.PAD
    return x, y, mask


def loss_and_grads(params, x, y, mask, cfg):
    logits, cache = dn.forward(params, x, cfg, need_cache=True)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    b, t = y.shape
    flat_y = y.reshape(-1)
    flat_mask = mask.reshape(-1)
    flat_probs = probs.reshape(-1, cfg["vocab_size"])
    rows = np.arange(b * t)
    nll = -np.log(flat_probs[rows, flat_y] + 1e-30)
    denom = max(1, int(flat_mask.sum()))
    loss = float(nll[flat_mask].sum() / denom)
    dlogits = probs.copy()
    dlogits.reshape(-1, cfg["vocab_size"])[rows, flat_y] -= 1.0
    dlogits *= (mask[..., None] / denom)
    grads = dn.backward(params, cache, dlogits, cfg)
    return loss, grads


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="RawTexts/GenshinChronicle/sample-article-about-genshin-teyvat-story.txt", help="corpus file or directory")
    ap.add_argument("--out-dir", default=".", help="directory containing manifest.json")
    ap.add_argument("--model-rel", default="model/dotf.bin")
    ap.add_argument("--epochs", type=float, default=1500.0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=384)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--min-freq", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=0, help="0 = no cap")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--log-every", type=int, default=25)
    args = ap.parse_args()

    lines, files = read_corpus(args.corpus)
    chars = build_vocab(lines, args.min_freq, args.max_chars)
    vocab = {c: i + 3 for i, c in enumerate(chars)}
    cfg = dn.config_from_args(layers=args.layers, heads=args.heads, dim=args.dim,
                              ffn=args.ffn, ctx=args.ctx, chars=chars)
    chunks = make_chunks(lines, vocab, args.ctx)
    print(f"corpus files: {len(files)}, lines: {len(lines)}, chars: {sum(len(x) for x in lines)}")
    print(f"vocab: {len(chars)} chars (+3 specials), chunks: {len(chunks)}")
    params = dn.init_params(cfg, seed=args.seed)
    nparams = sum(v.size for v in params.values())
    print(f"params: {nparams:,} ({nparams * 4 / 1e6:.2f} MB float32)")

    rng = np.random.default_rng(args.seed + 1)
    steps_per_epoch = math.ceil(len(chunks) / args.batch_size)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    warmup = min(50, max(0, total_steps // 10))
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps, wd = 0.9, 0.95, 1e-8, 0.01
    t0 = time.time()

    for step in range(1, total_steps + 1):
        idx = rng.integers(0, len(chunks), size=args.batch_size)
        x, y, mask = batch_from_chunks(chunks, idx)
        loss, grads = loss_and_grads(params, x, y, mask, cfg)
        if not math.isfinite(loss) or not all(np.isfinite(g).all() for g in grads.values()):
            raise SystemExit(f"non-finite loss or gradient at step {step}")

        # Global gradient clipping.
        gnorm = math.sqrt(sum(float((g * g).sum()) for g in grads.values()))
        if gnorm > 1.0:
            scale = 1.0 / gnorm
            for g in grads.values():
                g *= scale

        if step <= warmup:
            lr = args.lr * step / max(1, warmup)
        else:
            progress = (step - warmup) / max(1, total_steps - warmup)
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))

        for k in params:
            g = grads[k]
            if g.ndim >= 2:
                g = g + wd * params[k]
            m[k] = beta1 * m[k] + (1 - beta1) * g
            v[k] = beta2 * v[k] + (1 - beta2) * (g * g)
            mhat = m[k] / (1 - beta1 ** step)
            vhat = v[k] / (1 - beta2 ** step)
            params[k] -= lr * mhat / (np.sqrt(vhat) + eps)

        if step == 1 or step % args.log_every == 0 or step == total_steps:
            print(f"step {step}/{total_steps} loss {loss:.4f} lr {lr:.2e} "
                  f"gnorm {gnorm:.2f} elapsed {time.time() - t0:.1f}s", flush=True)

    out_dir = Path(args.out_dir)
    model_path = out_dir / args.model_rel
    model_path.parent.mkdir(parents=True, exist_ok=True)
    blob = dn.save_model(str(model_path), params, cfg)
    crc = f"{zlib.crc32(blob) & 0xffffffff:08x}"
    print(f"wrote {model_path} ({len(blob)} bytes, crc32 {crc})")
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(existing, dict):
            raise SystemExit(f"existing manifest is not a JSON object: {manifest_path}")
        existing["model"] = args.model_rel
        existing["model_crc32"] = crc
        manifest_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"updated {manifest_path} (model and model_crc32 only)")
    else:
        print(
            f"no manifest at {manifest_path}; run `reranker --write-draft-manifest {model_path} --output {manifest_path}` to create one, then calibrate its policy values"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
