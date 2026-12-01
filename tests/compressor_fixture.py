#!/usr/bin/env python3
"""Export prepared compressor weights and the frozen compressor edges.

The fixture directory holds the prepared tensors, one directory per frozen
stage (prefill, decode_N) with the compressor edges of that stage, and
stages.tsv with one row per stage: name, tokens, first position, emitted rows.
"""
import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open
from gaudirt_prep.compressor import prepare_compressor


def write_raw(path, tensor):
    tensor = tensor.contiguous()
    if tensor.dtype == torch.bfloat16:
        tensor = tensor.view(torch.uint16)
    tensor.numpy().tofile(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--truth', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layer', type=int, required=True)
    parser.add_argument('--ratio', type=int, required=True)
    parser.add_argument('--stages', default='prefill,decode_1,decode_2,decode_3,decode_4')
    parser.add_argument('--max-position', type=int, default=2048)
    args = parser.parse_args()

    torch.set_num_threads(16)
    mapping = json.loads((args.model / 'model.safetensors.index.json').read_text())['weight_map']
    names = ['wkv.weight', 'norm.weight'] + (['wgate.weight'] if args.ratio > 1 else [])
    tensors = {}
    for name in names:
        full = f'layers.{args.layer}.attn.compressor.{name}'
        with safe_open(args.model / mapping[full], framework='pt', device='cpu') as f:
            tensors[name] = f.get_tensor(full)
    prepared = prepare_compressor(tensors, args.layer, args.ratio, args.max_position)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in prepared.items():
        write_raw(args.output / (name + '.bin'), value)

    rows = []
    with safe_open(args.truth, framework='pt', device='cpu') as truth, \
            open(args.output / 'stages.tsv', 'w', encoding='utf-8') as manifest:
        for stage in args.stages.split(','):
            prefix = f'{stage}.layer_{args.layer}.compressor.'
            tokens = truth.get_slice(prefix + 'input').get_shape()[1]
            first = 0 if stage == 'prefill' else 64 + int(stage.split('_')[1]) - 1
            emitted = 0
            if prefix + 'latent' in truth.keys():
                emitted = int(truth.get_slice(prefix + 'latent').get_shape()[-2])
            path = args.output / stage
            path.mkdir(exist_ok=True)
            for name in ('input', 'kv_before_pool', 'score_before_pool', 'kv_state', 'score_state',
                         'latent', 'latent_quantized', 'latent_is_none'):
                if prefix + name in truth.keys():
                    write_raw(path / (name + '.bin'), truth.get_tensor(prefix + name))
            base = first // args.ratio
            manifest.write(f'{stage}\t{tokens}\t{first}\t{emitted}\t{base}\n')
    print(f'prepared compressor layer {args.layer} ratio {args.ratio}', flush=True)


if __name__ == '__main__':
    main()
