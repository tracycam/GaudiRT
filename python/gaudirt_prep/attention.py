# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU checkpoint preparation for attention projections.

Input keys: wq_a/wq_b/wkv/wo_b/wo_a .weight and .scale, q_norm.weight,
kv_norm.weight. Output dense weights are named <name>.weight, BF16 [N,K] with
each block scale applied (gaudirt_prep.dense.prepare_dense); norm weights are BF16 [1280] and
[512]; wo_a is BF16 [8,1024,4096]; rope_table is FP32 [max_position,128].
For each position, columns 32:64 are cosine and 96:128 are sine for the
32 adjacent-pair rotations; the remaining columns are zero.
"""
import math
import torch
from .dense import prepare_dense


def prepare_attention(tensors, layer_id, max_position):
    if not 0 <= layer_id < 40 or max_position <= 0:
        raise ValueError('invalid layer or position limit')
    if any(v.device.type != 'cpu' for v in tensors.values()):
        raise ValueError('attention preparation requires CPU tensors')
    result = {}
    for name,shape in (('wq_a',(1280,5120)),('wq_b',(32768,1280)),('wkv',(512,5120)),('wo_b',(5120,8192))):
        weight,scale=tensors[name+'.weight'],tensors[name+'.scale']
        if tuple(weight.shape)!=shape or tuple(scale.shape)!=(shape[0]//32,shape[1]//32):
            raise ValueError('invalid '+name+' shape')
        prepared=[]
        for row in range(0,weight.shape[0],256):
            end=min(row+256,weight.shape[0])
            prepared.append(prepare_dense(weight[row:end],scale[row//32:end//32])['weight'])
        result[name+'.weight']=torch.cat(prepared,dim=0)
    for name,width in (('q_norm.weight',1280),('kv_norm.weight',512)):
        w=tensors[name]
        if w.dtype != torch.bfloat16 or tuple(w.shape)!=(width,): raise ValueError('invalid norm weight')
        result[name]=w.contiguous()
    w,s=tensors['wo_a.weight'],tensors['wo_a.scale']
    if tuple(w.shape)!=(8192,4096) or s.ndim!=2 or 8192%s.shape[0] or 4096%s.shape[1]:
        raise ValueError('invalid wo_a shape')
    ob,ib=8192//s.shape[0],4096//s.shape[1]
    if (ob,ib) not in ((32,32),(128,128)): raise ValueError('invalid wo_a block')
    w=(w.unflatten(0,(-1,ob)).unflatten(-1,(-1,ib)).float()*s[:,None,:,None].float()).flatten(2,3).flatten(0,1).bfloat16()
    result['wo_a']=w.reshape(8,1024,4096).contiguous()
    result['rope_table']=prepare_rope_table(layer_id,max_position)
    return result


def prepare_rope_table(layer_id,max_position):
    if not 0 <= layer_id < 40 or max_position <= 0: raise ValueError('invalid layer or position limit')
    dim=64;original=0 if layer_id in (0,1) else 65536;base=10000 if not original else 160000
    freqs=1.0/(base**(torch.arange(0,dim,2,dtype=torch.float32)/dim))
    if original:
        def corrected(rotations):return dim*math.log(original/(rotations*2*math.pi))/(2*math.log(base))
        low=max(math.floor(corrected(32)),0);high=min(math.ceil(corrected(1)),dim-1)
        ramp=((torch.arange(dim//2,dtype=torch.float32)-low)/max(high-low,1e-3)).clamp(0,1)
        smooth=1-ramp;freqs=freqs/16*(1-smooth)+freqs*smooth
    angles=torch.outer(torch.arange(max_position),freqs)
    cis=torch.polar(torch.ones_like(angles),angles)
    table=torch.zeros((max_position,128),dtype=torch.float32)
    table[:,32:64]=cis.real;table[:,96:128]=cis.imag
    return table
