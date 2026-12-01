#!/usr/bin/env python3
"""Compare official and normalized-BF16 sparse-attention rounding conventions."""
import argparse
import sys
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open


def named(directory, name):
    for line in (directory / 'manifest.tsv').read_text().splitlines():
        key, dtype, shape, filename = line.split('\t')
        if key == name:
            if dtype != 'bfloat16':
                raise ValueError('expected BF16')
            return torch.from_numpy(np.fromfile(directory / filename, np.uint16).copy()).view(torch.bfloat16).reshape(*map(int, shape.split(',')))
    raise KeyError(name)


def ordered(x):
    bits = x.contiguous().view(torch.int16).to(torch.int32) & 65535
    return torch.where(bits & 32768 != 0, 32768 - (bits & 32767), 32768 + bits)


def report(name, a, b):
    a, b = a.reshape(-1, 512), b.reshape(-1, 512)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('nonfinite attention output')
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    significant = bf.abs() >= bf.abs().amax(-1, keepdim=True) * 1e-3
    small = ~significant
    rel = diff.double().norm(dim=-1) / bf.double().norm(dim=-1).clamp_min(1e-300)
    print(name, 'different_fraction', float((a != b).float().mean()),
          'gt1_fraction', float(((ordered(a)-ordered(b)).abs()[significant] > 1).float().mean()),
          'near_max_abs', float(diff[small].max()) if small.any() else 0,
          'max_row_relative_l2', float(rel.max()), 'max_abs', float(diff.max()), flush=True)


def normalized(q, kv, idx, sink):
    index = idx[0].long()
    valid = index >= 0
    values = kv[0, index.clamp_min(0)].double()
    scores = torch.bmm(q[0].double(), values.transpose(1, 2)) * (512**-0.5)
    scores.masked_fill_(~valid[:, None, :], -torch.inf)
    maximum = torch.maximum(scores.amax(-1), sink.double().unsqueeze(0))
    exp = torch.exp(scores-maximum.unsqueeze(-1))
    denominator = exp.sum(-1)+torch.exp(sink.double().unsqueeze(0)-maximum)
    probs = (exp/denominator.unsqueeze(-1)).bfloat16().double()
    return torch.bmm(probs, values).bfloat16().unsqueeze(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--truth', type=Path, required=True)
    p.add_argument('--cpuref', type=Path, required=True)
    p.add_argument('--device-dir', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(16)
    sys.path.insert(0, str(a.cpuref))
    import kernel
    kernel.set_accumulation(torch.float64)
    with safe_open(a.truth, framework='pt', device='cpu') as f:
        base = 'prefill.layer_0.attention.'
        q, kv, idx, sink, frozen = (f.get_tensor(base+n) for n in ('q','kv','topk_idxs','attn_sink','sparse_output'))
    official = kernel.sparse_attn(q, kv, sink, idx, 512**-0.5)
    frozen_normalized = normalized(q, kv, idx, sink)
    device = named(a.device_dir, 'attention.sparse_output')
    device_q = named(a.device_dir, 'attention.q')
    device_kv = named(a.device_dir, 'window_kv.computed')
    device_input_normalized = normalized(device_q, device_kv, idx, sink)
    report('official_vs_normalized', official, frozen_normalized)
    report('official_vs_frozen', official, frozen)
    report('device_vs_normalized', device, frozen_normalized)
    report('device_vs_device_input_normalized', device, device_input_normalized)


if __name__ == '__main__':
    main()
