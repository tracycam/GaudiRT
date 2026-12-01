"""CPU checks and real-checkpoint inputs for the row-gather device test."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from gaudirt_prep.experts import prepare_experts


def check():
    assert "gaudirt" not in sys.modules and "_gaudirt_C" not in sys.modules
    # All nibble/delta combinations, with a zero-delta group in each row.
    weights = torch.arange(16, dtype=torch.uint8).view(1, 16, 1).expand(1, 16, 144).contiguous() * 17
    scales = (128 - torch.arange(9, dtype=torch.int16)).to(torch.uint8).view(1, 1, 9).expand(1, 16, 9).contiguous()
    out = prepare_experts([weights], [scales])
    assert torch.all(out["row_scale"] == 2.0)
    signed = prepare_experts([weights.view(torch.int8)], [scales])
    assert torch.equal(out["codes"], signed["codes"])
    subnormal = prepare_experts([weights], [torch.zeros_like(scales)])
    assert torch.all(subnormal["row_scale"].view(torch.int32) == 0x00400000)
    magnitude = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    for n in range(16):
        for d in range(9):
            x = torch.ldexp(magnitude[n & 7], torch.tensor(-d))
            if n & 8: x = -x
            expected = x.to(torch.float8_e4m3fn).view(torch.uint8).item()
            assert torch.all(out["codes"][0, n, d * 32:(d + 1) * 32] == expected)
    bad = scales.clone();bad[0,0,8] = 119
    try: prepare_experts([weights],[bad])
    except ValueError as e: assert ">= -8" in str(e)
    else: raise AssertionError("-9 scale accepted")
    bad = scales.clone();bad[0,0,8] = 255
    try: prepare_experts([weights],[bad])
    except ValueError as e: assert "255" in str(e)
    else: raise AssertionError("NaN scale accepted")
    print("PREP 144 codes and fail-fast checks passed",flush=True)


def real(root, outdir):
    from safetensors import safe_open
    mapping=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    experts=(0,24,122,12); weights={x:[] for x in ("w1","w3","w2")};scales={x:[] for x in weights}
    for e in experts:
        for part in weights:
            key=f"layers.0.ffn.experts.{e}.{part}"
            file=mapping[key+".weight"]
            with safe_open(root/file,framework="pt",device="cpu") as f:
                weights[part].append(f.get_tensor(key+".weight"));scales[part].append(f.get_tensor(key+".scale"))
    outdir.mkdir(parents=True,exist_ok=True)
    for name,parts in (("up",("w1","w3")),("down",("w2",))):
        result=prepare_experts([weights[p] for p in parts],[scales[p] for p in parts])
        offset=0
        for part in parts:
            original=torch.stack([s.view(torch.uint8).to(torch.int32) for s in scales[part]])
            expected=torch.ldexp(torch.ones(original.shape[:-1],dtype=torch.float32),original.amax(-1)-127)
            count=original.shape[1]
            assert torch.equal(result["row_scale"][:,offset:offset+count],expected), "row scale mismatch"
            offset+=count
        result["codes"].numpy().tofile(outdir/f"{name}_codes.bin")
        result["row_scale"].numpy().tofile(outdir/f"{name}_row_scale.bin")
        print("REAL_PREP",name,tuple(result["codes"].shape),flush=True)
    vals=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.])
    sums=[]
    for w,s in zip(weights["w2"],scales["w2"]):
        raw=w.view(torch.uint8);codes=torch.stack((raw&15,raw>>4),dim=-1).reshape(5120,72,32).to(torch.int64)
        exp=s.view(torch.uint8).to(torch.int16);delta=(exp-exp.amax(-1,keepdim=True)).to(torch.int32)
        sums.append(torch.ldexp(vals[codes],delta.unsqueeze(-1)).sum(dim=(1,2)))
    torch.stack(sums).numpy().tofile(outdir/"down_sum.bin")
    print("REAL_EXPERTS",experts,flush=True)


def bench(root):
    from safetensors import safe_open
    E,H,I=384,5120,2304
    mapping=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    names=("w1","w3","w2");weights={p:[] for p in names};scales={p:[] for p in names}
    files={mapping[f"layers.0.ffn.experts.{e}.{p}.weight"] for e in range(E) for p in names}
    if len(files)!=1: raise ValueError("benchmark expects layer 0 expert tensors in one shard")
    with safe_open(root/next(iter(files)),framework="pt",device="cpu") as f:
        for e in range(E):
            for p in names:
                key=f"layers.0.ffn.experts.{e}.{p}"
                weights[p].append(f.get_tensor(key+".weight"));scales[p].append(f.get_tensor(key+".scale"))
    size=sum(w.numel() for p in names for w in weights[p])
    # Fault input pages before timing, so disk I/O is not counted as conversion.
    touch=sum(int(w.view(torch.uint8).reshape(-1)[::4096].sum()) for p in names for w in weights[p])
    start=time.perf_counter()
    up=prepare_experts([weights["w1"],weights["w3"]],[scales["w1"],scales["w3"]]);down=prepare_experts([weights["w2"]],[scales["w2"]]);elapsed=time.perf_counter()-start
    assert up["codes"].shape==(E,2*I,H) and down["codes"].shape==(E,H,I)
    print("BENCH packed_bytes",size,"seconds",elapsed,"GB_s",size/elapsed/1e9,
          "threads",torch.get_num_threads(),"peak_RSS_KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"touch",touch,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=("check","real","bench"));ap.add_argument("root",nargs="?");ap.add_argument("out",nargs="?");ap.add_argument("--threads",type=int,default=4);a=ap.parse_args();torch.set_num_threads(a.threads)
    if a.mode=="check":check()
    elif a.mode=="real":real(Path(a.root),Path(a.out))
    else:bench(Path(a.root))
