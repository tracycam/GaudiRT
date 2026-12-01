#!/usr/bin/env python3
"""Create a device-test fixture using the public CPU weight preparer."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

STAGES = ('prefill', 'decode_1', 'decode_2', 'decode_3', 'decode_4')
MATRICES = ('attn.wq_a', 'attn.wq_b', 'attn.wkv', 'attn.wo_b',
            'shared_expert.w1', 'shared_expert.w2', 'shared_expert.w3')


from gaudirt_prep.dense import OCP, prepare_dense


# Reference-only helper: the group-of-128 activation folding of
# fold_linear.py variant C (remap to the card grid, then round again after the
# group shift). The part itself produces these values in BF16 with
# gk_act_qdq_fp8_g32_bf16_v1; the fixture only needs the reference's numbers to
# state what the activation must equal.
_CARD = OCP[:120].copy()


def _quant_grid(v):
    sign = np.signbit(v)
    a = np.minimum(np.abs(v), 240.)
    hi = np.minimum(np.searchsorted(_CARD, a, side='left'), 119)
    lo = np.maximum(hi - 1, 0)
    d0, d1 = a - _CARD[lo], _CARD[hi] - a
    pick = np.where((d1 < d0) | ((d1 == d0) & ((hi & 1) == 0)), hi, lo)
    return np.where(sign, -_CARD[pick], _CARD[pick])


_LUT = np.stack([_quant_grid(OCP * np.exp2(-float(shift))) for shift in range(128)])
_LUT[:, 127] = _LUT[:, 255] = np.nan


def fold_activation(codes, scales, group=128):
    base = scales.astype(np.int16) - 127
    original = OCP[codes]
    if not np.isfinite(original).all():
        raise ValueError('nonfinite OCP activation')
    blocks = original.reshape(original.shape[0], -1, 32)
    maxima = np.abs(blocks).max(axis=2)
    remap = maxima > 240
    ae = base + remap
    group_blocks = group // 32
    groups = ae.reshape(ae.shape[0], ae.shape[1] // group_blocks, group_blocks)
    shared = np.broadcast_to(groups.max(axis=2, keepdims=True), groups.shape)
    shared = shared.reshape(ae.shape)
    shift = shared - ae
    if shift.max() >= 127:
        raise ValueError('block-to-shared shift is not below 127')
    first = _LUT[np.repeat(remap, 32, axis=1).astype(np.int16), codes]
    first_codes = torch.from_numpy(first.astype(np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    values = _LUT[np.repeat(shift, 32, axis=1), first_codes]
    result = torch.from_numpy(values.astype(np.float32)).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    if np.any((result & 0x78) == 0x78):
        raise ValueError('native FP8 exponent 15')
    group_scales = np.exp2(shared[:, ::group_blocks].astype(np.float64)).astype(np.float32)
    tokens, width = result.shape
    return (result.reshape(tokens, width // group, group).transpose(1, 0, 2).copy(),
            group_scales.T.copy())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--truth', type=Path, required=True)
    ap.add_argument('--cpuref', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--layer', type=int, required=True)
    ap.add_argument('--matrix', choices=MATRICES, required=True)
    args = ap.parse_args()
    torch.set_num_threads(16)
    sys.path.insert(0, str(args.cpuref))
    from kernel import act_quant

    weight_map = json.loads((args.model / 'model.safetensors.index.json').read_text())['weight_map']
    part = args.matrix.split('.')[-1]
    wn = f'layers.{args.layer}.' + (f'attn.{part}' if args.matrix.startswith('attn.') else f'ffn.shared_experts.{part}')
    with safe_open(args.model / weight_map[wn + '.weight'], framework='pt', device='cpu') as f:
        w = f.get_tensor(wn + '.weight').view(torch.uint8).numpy()
        sw = f.get_tensor(wn + '.scale').view(torch.uint8).numpy()
        n, k = w.shape
        if n % 128 or k % 256 or sw.shape != (n//32, k//32):
            raise ValueError('unexpected weight/scale shape')
        output = args.output
        output.mkdir(parents=True, exist_ok=True)
        parts = []
        for row in range(0,n,256):
            end = min(row+256,n)
            prepared = prepare_dense(torch.from_numpy(np.asarray(w[row:end]).copy()).view(torch.float8_e4m3fn),
                                     torch.from_numpy(np.asarray(sw[row//32:end//32]).copy()).view(torch.float8_e8m0fnu))
            parts.append(prepared["weight"])
        # [N,K] BF16 with the block scales applied: the memory order of a device
        # tensor {K,N} (element (k,n) at k + K*n).
        torch.cat(parts, dim=0).contiguous().view(torch.uint16).numpy().tofile(output/'weight.bin')
    with safe_open(args.truth, framework='pt', device='cpu') as f:
        inputs=[]; truths=[]; counts=[]
        for stage in STAGES:
            prefix=f'{stage}.layer_{args.layer}.{args.matrix}'
            x=f.get_tensor(prefix+'.input').reshape(-1,k).contiguous()
            y=f.get_tensor(prefix+'.output').reshape(-1,n).contiguous()
            if x.shape[0] != y.shape[0]: raise ValueError('truth shape mismatch')
            inputs.append(x); truths.append(y); counts.append(len(x))
    x=torch.cat(inputs)
    raw,sc=act_quant(x,32,'ue8m0',torch.float8_e8m0fnu)
    ac,sa=fold_activation(raw.view(torch.uint8).numpy(),sc.view(torch.uint8).numpy(),128)
    a=(OCP[ac]*sa[:,:,None].astype(np.float64)).transpose(1,0,2).reshape(len(x),k)
    # The exact-operand product in FP64: the reference activation times the
    # prepared BF16 weight, rounded once to BF16.
    weight_bf16 = torch.cat(parts, dim=0)
    result = (torch.from_numpy(a) @ weight_bf16.double().T).numpy()
    offset=0
    for stage, count, inp, truth in zip(STAGES,counts,inputs,truths):
        sl=slice(offset,offset+count)
        inp.view(torch.uint16).numpy().tofile(output/f'{stage}.input.bin')
        ac[:,sl,:].copy().tofile(output/f'{stage}.activation.bin')
        sa[:,sl].copy().tofile(output/f'{stage}.activation_scale.bin')
        torch.from_numpy(result[sl].copy()).to(torch.bfloat16).view(torch.uint16).numpy().tofile(output/f'{stage}.variant_c.bin')
        truth.view(torch.uint16).numpy().tofile(output/f'{stage}.truth.bin')
        offset+=count
    (output/'meta.json').write_text(json.dumps({'layer':args.layer,'matrix':args.matrix,'K':k,'N':n,'rows':dict(zip(STAGES,counts))},indent=2)+'\n')
    print('prepared',args.layer,args.matrix,'K',k,'N',n,'rows',counts,flush=True)


if __name__ == '__main__':
    main()
