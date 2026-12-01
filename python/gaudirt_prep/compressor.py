# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU checkpoint preparation for the attention key compressor.

Inputs (checkpoint names of one layer, all CPU BF16):
  wkv.weight   [512, 5120]  projection to the compressed key
  wgate.weight [512, 5120]  softmax gate of the pooling, only when ratio > 1
  norm.weight  [512]        RMSNorm weight of the pooled key
The checkpoint stores both projections as BF16 values; the reference widens
them to FP32 for ratio > 1, so a BF16 operand carries the same values and no
requantisation is needed. A checkpoint that stores them quantised must be
widened before this function; it rejects any other dtype.

Outputs (CPU contiguous):
  wkv      BF16 [512, 5120]
  wgate    BF16 [512, 5120]   (ratio > 1 only)
  norm     BF16 [512]
  rope_table FP32 [max_position, 128], the layer's rotary table as built by
             gaudirt_prep.attention.prepare_rope_table: columns 32:64 cosine,
             96:128 sine, for the 32 adjacent-pair rotations of the 64-value
             tail; the remaining columns are zero.
"""
import torch
from .attention import prepare_rope_table

RATIO_MAX = 64


def prepare_compressor(tensors, layer_id, ratio, max_position):
    if not 0 <= layer_id < 40 or max_position <= 0 or not 1 <= ratio <= RATIO_MAX:
        raise ValueError('invalid layer, ratio or position limit')
    if any(v.device.type != 'cpu' for v in tensors.values()):
        raise ValueError('compressor preparation requires CPU tensors')
    names = ['wkv.weight', 'norm.weight'] + (['wgate.weight'] if ratio > 1 else [])
    missing = [name for name in names if name not in tensors]
    if missing:
        raise ValueError('missing compressor tensors: ' + ', '.join(missing))
    extra = [name for name in tensors if name not in names]
    if extra:
        raise ValueError('unexpected compressor tensors: ' + ', '.join(extra))
    result = {}
    for name, shape in (('wkv.weight', (512, 5120)), ('wgate.weight', (512, 5120)),
                        ('norm.weight', (512,))):
        if name not in tensors:
            continue
        value = tensors[name]
        if value.dtype != torch.bfloat16 or tuple(value.shape) != shape:
            raise ValueError('invalid ' + name + ' dtype or shape')
        if not torch.isfinite(value).all().item():
            raise ValueError(name + ' must be finite')
        result[name.split('.')[0]] = value.contiguous()
    result['rope_table'] = prepare_rope_table(layer_id, max_position)
    return result
