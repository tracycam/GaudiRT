#!/usr/bin/env python3
"""Prepare checkpoint experts and frozen router fixtures for routed-expert tests."""

import argparse
import json
from pathlib import Path
import resource
import sys
import time

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from gaudirt_prep.experts import prepare_experts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--cpuref", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    names = ("w1", "w3", "w2")
    E = 384
    index = json.loads((args.model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shards = {
        index[f"layers.0.ffn.experts.{e}.{p}.weight"] for e in range(E) for p in names
    }
    if len(shards) != 1:
        raise ValueError("layer-0 expert benchmark expects one checkpoint shard")
    weights = {p: [] for p in names}
    scales = {p: [] for p in names}
    with safe_open(args.model / next(iter(shards)), framework="pt", device="cpu") as f:
        for e in range(E):
            for p in names:
                key = f"layers.0.ffn.experts.{e}.{p}"
                weights[p].append(f.get_tensor(key + ".weight"))
                scales[p].append(f.get_tensor(key + ".scale"))
    packed_bytes = sum(w.numel() for p in names for w in weights[p])
    touch = sum(
        int(w.view(torch.uint8).reshape(-1)[::4096].sum())
        for p in names
        for w in weights[p]
    )
    start = time.perf_counter()
    up = prepare_experts([weights["w1"], weights["w3"]], [scales["w1"], scales["w3"]])
    down = prepare_experts([weights["w2"]], [scales["w2"]])
    elapsed = time.perf_counter() - start
    print(
        "PREP packed_bytes",
        packed_bytes,
        "seconds",
        elapsed,
        "GB_s",
        packed_bytes / elapsed / 1e9,
        "threads",
        torch.get_num_threads(),
        "peak_RSS_KiB",
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "touch",
        touch,
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, result in (("up", up), ("down", down)):
        for field in ("codes", "row_scale"):
            result[field].numpy().tofile(args.output / f"{name}_{field}.bin")
    with safe_open(args.truth, framework="pt", device="cpu") as f:
        for stage in ("prefill", "decode_1", "decode_2", "decode_3", "decode_4"):
            prefix = f"{stage}.layer_0.router."
            x = f.get_tensor(prefix + "input").contiguous()
            ids = f.get_tensor(prefix + "indices").to(torch.int32).contiguous()
            w = f.get_tensor(prefix + "weights").contiguous()
            x.view(torch.uint16).numpy().tofile(args.output / f"{stage}_input.bin")
            ids.numpy().tofile(args.output / f"{stage}_ids.bin")
            w.numpy().tofile(args.output / f"{stage}_weights.bin")
    print("PREP_FILES_WRITTEN", flush=True)


if __name__ == "__main__":
    main()
