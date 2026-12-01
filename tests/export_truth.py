#!/usr/bin/env python3
"""Export named safetensors as little-endian raw files and a TSV manifest."""
import argparse
from collections.abc import Mapping
from pathlib import Path
import sys

from safetensors import safe_open
import torch


def write_named(output, tensors):
    if sys.byteorder != "little":
        raise RuntimeError("raw tensor exporter requires a little-endian host")
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for name, tensor in (tensors.items() if isinstance(tensors, Mapping) else tensors):
        tensor = tensor.contiguous()
        filename = f"tensor_{len(entries):05}.bin"
        raw = tensor.view(torch.uint16) if tensor.dtype == torch.bfloat16 else tensor
        (output / filename).write_bytes(raw.numpy().tobytes())
        entries.append((name, str(tensor.dtype).removeprefix("torch."),
                        ",".join(map(str, tensor.shape)), filename))
    (output / "manifest.tsv").write_text("".join("\t".join(row)+"\n" for row in entries), encoding="utf-8")


def export(inputs, output, names):
    # Optional alias=source entries keep the manifest independent of checkpoint prefixes.
    pairs = [tuple(name.split("=", 1)) if "=" in name else (name, name) for name in names]
    if any(not alias or not source for alias, source in pairs):
        raise ValueError("empty tensor name or alias")
    pending = {alias: source for alias, source in pairs}
    if len(pending) != len(pairs):
        raise ValueError("duplicate output tensor names")
    def tensors():
        for source in inputs:
            with safe_open(str(source), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                for alias, source in pairs:
                    if alias in pending and source in keys:
                        yield alias, f.get_tensor(source)
                        del pending[alias]
        if pending:
            raise KeyError(f"missing tensors: {sorted(pending)}")
    write_named(output, tensors())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("names", nargs="+", help="tensor name or output_alias=source_name")
    args = parser.parse_args()
    export(args.input, args.output, args.names)
