#!/usr/bin/env python3
"""Offline cross-entropy calibration for Transformer + PPMd probability fusion."""

import argparse
import numpy as np


ART_SEP = np.array(
    [0x08, 0x08, 0x25, 0xAC, 0x65, 0x27, 0x05,
     0x08, 0x08, 0x08, 0x08, 0x25, 0xAC, 0x68, 0x27],
    dtype=np.uint8,
)


def compute_article_tokens(tokens: np.ndarray, max_tok: int = 1 << 17) -> np.ndarray:
    """Compute article_tokens_ before predicting token[i+1] for each row i."""
    n = len(tokens)
    pos = np.zeros(n, dtype=np.int32)
    cur = 0
    for i in range(n):
        cur += 1
        if cur >= max_tok or (i >= 14 and np.array_equal(tokens[i - 14 : i + 1], ART_SEP)):
            cur = 0
        pos[i] = cur
    return pos


def eval_stream(name: str, ppmd_p: np.ndarray, tf_p: np.ndarray, targets: np.ndarray,
                art_pos: np.ndarray) -> dict[str, np.ndarray]:
    # Clamp exactly like Predictor::LoadTransformerProbs / TransformerByteUpdate
    p_ppmd = np.where(ppmd_p >= 1e-6, ppmd_p, 1e-6).astype(np.float64)
    p_tf = np.where(tf_p >= 1e-6, tf_p, 1e-6).astype(np.float64)
    p_ppmd /= p_ppmd.sum(axis=1, keepdims=True)
    p_tf /= p_tf.sum(axis=1, keepdims=True)

    idx = np.arange(len(targets))
    tf_tgt = p_tf[idx, targets]
    ppmd_tgt = p_ppmd[idx, targets]

    base_bits = -np.log2(tf_tgt).sum()
    ppmd_bits = -np.log2(ppmd_tgt).sum()
    print(f"\n=== {name} (N={len(targets):,d}) ===")
    print(f"  Transformer raw: {base_bits / 8.0:,.1f} B ({base_bits / len(targets):.5f} bpb)")
    print(f"  PPMd raw:        {ppmd_bits / 8.0:,.1f} B ({ppmd_bits / len(targets):.5f} bpb)")

    # Breakdown by article position bucket (valid for non-reset tokens art_pos > 0)
    buckets = [
        ("pos == 0 (reset)", art_pos == 0),
        ("pos in [1..4]", (art_pos >= 1) & (art_pos <= 4)),
        ("pos in [5..16]", (art_pos >= 5) & (art_pos <= 16)),
        ("pos in [17..64]", (art_pos >= 17) & (art_pos <= 64)),
        ("pos in [65..512]", (art_pos >= 65) & (art_pos <= 512)),
        ("pos in [513..1024]", (art_pos >= 513) & (art_pos <= 1024)),
        ("pos > 1024", art_pos > 1024),
    ]
    for label, mask in buckets:
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        tf_b = -np.log2(tf_tgt[mask]).sum() / 8.0
        pm_b = -np.log2(ppmd_tgt[mask]).sum() / 8.0
        best_w = 0.0
        best_db = 0.0
        for w in np.linspace(0.0, 1.0, 21):
            mix = (1.0 - w) * p_tf[mask] + w * p_ppmd[mask]
            mix /= mix.sum(axis=1, keepdims=True)
            b = -np.log2(mix[np.arange(cnt), targets[mask]]).sum() / 8.0
            if b - tf_b < best_db:
                best_db = b - tf_b
                best_w = float(w)
        print(f"  {label:20s}: n={cnt:7,d} | TF={tf_b:8.1f} B | PPMd={pm_b:8.1f} B | best_lin(w={best_w:.2f})={best_db:+.1f} B")

    # Temperature sweep on TF logits (only on active positions art_pos > 0)
    log_tf = np.log(p_tf)
    log_pm = np.log(p_ppmd)
    active = art_pos > 0
    act_idx = np.arange(int(active.sum()))
    act_tgt = targets[active]

    print("  -- Global temperature scaling on TF (power tau_inv) --")
    for inv_t in (0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06):
        z = np.exp(inv_t * log_tf[active])
        z /= z.sum(axis=1, keepdims=True)
        b = -np.log2(z[act_idx, act_tgt]).sum() / 8.0
        tf_b = -np.log2(tf_tgt[active]).sum() / 8.0
        print(f"    inv_temp={inv_t:.2f}: delta={b - tf_b:+.1f} B")

    print("  -- Global log-linear blend (1-w)*log(TF) + w*log(PPMd) --")
    for w in (0.00, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
        z = np.exp((1.0 - w) * log_tf[active] + w * log_pm[active])
        z /= z.sum(axis=1, keepdims=True)
        b = -np.log2(z[act_idx, act_tgt]).sum() / 8.0
        tf_b = -np.log2(tf_tgt[active]).sum() / 8.0
        print(f"    w={w:.2f}: delta={b - tf_b:+.1f} B")

    print("  -- Global linear blend (1-w)*TF + w*PPMd --")
    for w in (0.00, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20):
        z = (1.0 - w) * p_tf[active] + w * p_ppmd[active]
        z /= z.sum(axis=1, keepdims=True)
        b = -np.log2(z[act_idx, act_tgt]).sum() / 8.0
        tf_b = -np.log2(tf_tgt[active]).sum() / 8.0
        print(f"    w={w:.2f}: delta={b - tf_b:+.1f} B")

    return {"p_ppmd": p_ppmd, "p_tf": p_tf, "targets": targets, "art_pos": art_pos}


def load_dump(prefix: str):
    tokens = np.fromfile(f"{prefix}.bytes", dtype=np.uint8)
    ppmd_p = np.fromfile(f"{prefix}.ppmd", dtype=np.float16).reshape(-1, 205).astype(np.float32)
    tf_p = np.fromfile(f"{prefix}.tf", dtype=np.float16).reshape(-1, 205).astype(np.float32)
    assert len(tokens) == len(ppmd_p) == len(tf_p), (len(tokens), len(ppmd_p), len(tf_p))
    art_pos = compute_article_tokens(tokens[:-1])
    return ppmd_p[:-1], tf_p[:-1], tokens[1:], art_pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefixes", nargs="+", help="Dump prefixes (having .bytes .ppmd .tf)")
    args = ap.parse_args()
    for pfx in args.prefixes:
        ppmd_p, tf_p, targets, art_pos = load_dump(pfx)
        eval_stream(pfx, ppmd_p, tf_p, targets, art_pos)


if __name__ == "__main__":
    main()
