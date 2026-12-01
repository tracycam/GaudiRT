#!/usr/bin/env python3
"""Distribution of local routed choices per (token, card) from frozen router outputs.

Usage: routed_choice_distribution.py <truth-files...> [--ranges 8] [--experts 384]

For every saved stage (decode_1..4, prefill) and layer in the truth files, the
router indices of each token are split into `ranges` contiguous groups of
experts; the number of a token's six choices that land in each group is the
number of local experts that card holds. Prints, per layer and overall, the
fraction of (token, card) pairs with 0..6 local choices, the same for the
busiest card of each token, and the same under interleaved assignment
(expert e -> card e mod ranges).
"""

import argparse
from collections import Counter
import itertools
from pathlib import Path

import numpy as np
from safetensors import safe_open

LAYERS = ("0", "1", "2", "8", "14", "20", "24", "39")


def stages_of(path: Path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = [k for k in f.keys() if k.endswith(".router.indices")]
    return sorted({k.split(".")[0] for k in keys})


def distribution(counts, tokens, cards):
    """counts: [tokens, cards] int matrix -> fractions for 0..6."""
    hist = np.bincount(counts.ravel(), minlength=7)[:7].astype(np.float64)
    return hist / hist.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("truth", nargs="+", type=Path)
    ap.add_argument("--ranges", type=int, default=8)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--layers", default=",".join(LAYERS))
    a = ap.parse_args()
    layers = a.layers.split(",")
    total_contiguous = []
    stage_keys = []
    total_interleaved = []
    total_busy = []
    for path in a.truth:
        stages = stages_of(path)
        print(f"FILE {path.name} stages={','.join(stages)}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            for stage in stages:
                for layer in layers:
                    key = f"{stage}.layer_{layer}.router.indices"
                    if key not in f.keys():
                        continue
                    ids = f.get_tensor(key).numpy().reshape(-1, 6)
                    tokens = ids.shape[0]
                    contiguous = np.zeros((tokens, a.ranges), np.int64)
                    interleaved = np.zeros((tokens, a.ranges), np.int64)
                    width = a.experts // a.ranges
                    for c in range(a.ranges):
                        lo, hi = c * width, (c + 1) * width
                        contiguous[:, c] = ((ids >= lo) & (ids < hi)).sum(axis=1)
                        interleaved[:, c] = (ids % a.ranges == c).sum(axis=1)
                    dc = distribution(contiguous, tokens, a.ranges)
                    di = distribution(interleaved, tokens, a.ranges)
                    busy = np.bincount(contiguous.max(axis=1), minlength=7)[:7] / tokens
                    total_contiguous.append(contiguous)
                    stage_keys.append(stage)
                    total_interleaved.append(interleaved)
                    total_busy.append(contiguous.max(axis=1))
                    print(f"DIST stage={stage} layer={layer} tokens={tokens}"
                          f" contiguous={' '.join(f'{v:.4f}' for v in dc)}"
                          f" interleaved={' '.join(f'{v:.4f}' for v in di)}"
                          f" busiest={' '.join(f'{v:.4f}' for v in busy)}")
    for stage in ("decode", "prefill"):
        picked = [m for m, key in zip(total_contiguous, stage_keys) if key.startswith(stage)]
        if not picked:
            continue
        cat = np.concatenate([m.ravel() for m in picked])
        print(f"STAGE {stage} pairs={cat.size} contiguous="
              f"{' '.join(f'{v:.4f}' for v in np.bincount(cat, minlength=7)[:7] / cat.size)}")
    cat = np.concatenate([m.ravel() for m in total_contiguous])
    hist = np.bincount(cat, minlength=7)[:7] / cat.size
    cat_i = np.concatenate([m.ravel() for m in total_interleaved])
    hist_i = np.bincount(cat_i, minlength=7)[:7] / cat_i.size
    busy = np.concatenate(total_busy)
    hist_b = np.bincount(busy, minlength=7)[:7] / busy.size
    print(f"OVERALL pairs={cat.size} contiguous={' '.join(f'{v:.4f}' for v in hist)}"
          f" interleaved={' '.join(f'{v:.4f}' for v in hist_i)}"
          f" busiest={' '.join(f'{v:.4f}' for v in hist_b)}")
    print("mean_local_per_card=%.4f mean_busiest=%.4f"
          % (cat.mean(), busy.mean()))


if __name__ == "__main__":
    main()
