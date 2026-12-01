import argparse, json, pathlib, subprocess
import numpy as np, torch
from safetensors import safe_open

torch.set_num_threads(8)


# These are input-dependent activations for the test exporter, not checkpoint
# transformations: the runtime part accepts the resulting weights as input.
def prepare_input(streams, mix, norm, eps):
    x = (mix.unsqueeze(-1) * streams.float()).sum(-2).to(streams.dtype).float()
    return (
        norm.float() * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps))
    ).to(streams.dtype)


def prepare_weights(x, projection):
    return torch.nn.functional.linear(x, projection) * (128**-0.5 * 32**-0.5)


parser = argparse.ArgumentParser(
    description="Export capture-B indexer inputs and compare the device result"
)
parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
parser.add_argument("--truth", type=pathlib.Path, required=True)
parser.add_argument("--workdir", type=pathlib.Path, required=True)
parser.add_argument("--cache", type=pathlib.Path, required=True)
parser.add_argument("--binary", type=pathlib.Path, required=True)
parser.add_argument(
    "--steps", default=",".join(["prefill"] + [f"decode_{i}" for i in range(1, 9)])
)
parser.add_argument("--layers", default="2,8,14,20,24")
args = parser.parse_args()
root = args.checkpoint
norm_eps = json.loads((root / "inference/config.json").read_text())["norm_eps"]
weightmap = json.load(open(root / "model.safetensors.index.json"))["weight_map"]


def checkpoint(name):
    with safe_open(root / weightmap[name], framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def raw(x, p):
    x.contiguous().view(torch.int16).numpy().tofile(p)


def ordered(x):
    b = x.contiguous().view(torch.int16).to(torch.int32) & 65535
    return torch.where((b & 32768) != 0, 32768 - (b & 32767), 32768 + b)


truth = args.truth
p = args.workdir
p.mkdir(parents=True, exist_ok=True)
steps = args.steps.split(",")
layers = [int(x) for x in args.layers.split(",")]
with safe_open(truth, framework="pt", device="cpu") as f:
    for step in steps:
        for layer in layers:
            prefix = f"{step}.layer_{layer}."
            n = prefix + "indexer."
            q = f.get_tensor(n + "q")[0].contiguous()
            keys = f.get_tensor(n + "index_k")[0].contiguous()
            ref = f.get_tensor(n + "index_score")[0].contiguous()
            frozen = f.get_tensor(n + "indices")[0].contiguous()
            streams = f.get_tensor(prefix + "block.input_streams")[0]
            mix = f.get_tensor(prefix + "block.incoming_pre_mix")[0]
            norm = checkpoint(f"layers.{layer}.attn_norm.weight")
            reconstructed = prepare_input(streams, mix, norm, norm_eps)
            if prefix + "compressor.input" in f.keys():
                x = f.get_tensor(prefix + "compressor.input")[0].contiguous()
                print(
                    "input_check",
                    step,
                    layer,
                    "differing",
                    int((x != reconstructed).sum()),
                    flush=True,
                )
            else:
                x = reconstructed
                print("input_reconstructed", step, layer, flush=True)
            weights = prepare_weights(
                x, checkpoint(f"layers.{layer}.attn.indexer.weights_proj.weight")
            )
            M, L = ref.shape
            k = frozen.shape[-1]
            ratio = 2 if layer in (2, 8, 14) else 1
            offset = 1536 if step == "prefill" else 128
            limits = (
                torch.arange(1, M + 1, dtype=torch.int32) // ratio
                if step == "prefill"
                else torch.full((M,), L, dtype=torch.int32)
            )
            raw(q, p / "q.bin")
            raw(keys, p / "index_k.bin")
            raw(weights, p / "weights.bin")
            limits.numpy().tofile(p / "limit.bin")
            cmd = [
                "timeout",
                "-k",
                "5",
                "120",
                str(args.binary),
                str(args.cache),
                str(L),
                str(M),
                str(k),
                str(offset),
                str(p),
                "capture",
            ]
            run = subprocess.run(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            if run.returncode:
                print(
                    "FAIL",
                    step,
                    layer,
                    "status",
                    run.returncode,
                    run.stdout,
                    flush=True,
                )
                raise SystemExit(run.returncode)
            P = (L + 127) // 128 * 128
            padded = (
                torch.from_numpy(np.fromfile(p / "device_scores.bin", np.uint16).copy())
                .view(torch.bfloat16)
                .reshape(M, P)
            )
            if not torch.isneginf(padded[:, L:]).all():
                raise RuntimeError("padding mask mismatch")
            result = padded[:, :L]
            actual = torch.from_numpy(
                np.fromfile(p / "device_indices.bin", np.int32).copy()
            ).reshape(M, k)
            valid = torch.arange(L)[None, :] < limits[:, None]
            if not torch.equal(torch.isneginf(result), torch.isneginf(ref)):
                raise RuntimeError("mask mismatch")
            a = result.float().masked_fill(~valid, 0)
            b = ref.float().masked_fill(~valid, 0)
            delta = (a - b).abs()
            mag = b.abs().amax(-1, keepdim=True)
            significant = valid & (b.abs() >= mag * 1e-3)
            small = valid & ~significant
            stepsdiff = (ordered(result) - ordered(ref)).abs()
            den = significant.sum().item()
            frac = (stepsdiff[significant] > 1).sum().item() / max(den, 1)
            rel = delta.double().norm(dim=-1) / b.double().norm(dim=-1).clamp_min(
                1e-300
            )
            print(
                f"{step} layer={layer} M={M} L={L} max_abs={delta.max().item():.9g} differing_fraction={(stepsdiff[valid] != 0).float().mean().item():.9g} over_one_fraction={frac:.9g} small_max_abs={(delta[small].max().item() if small.any() else 0):.9g} max_row_relative_l2={rel.max().item():.9g}",
                flush=True,
            )
            same = (actual == frozen).all(-1)
            diffrows = (~same).nonzero().flatten()
            unexplained = []
            swaps = []
            explained = 0
            row_d = delta.amax(-1)
            for r in diffrows.tolist():
                aa = set(actual[r][actual[r] >= 0].tolist())
                bb = set(frozen[r][frozen[r] >= 0].tolist())
                sy = aa ^ bb
                if len(aa) != len(bb):
                    unexplained.append(
                        (r, "different_selection_count", len(aa), len(bb))
                    )
                    continue
                swaps.append(len(sy) // 2)
                reach = int(limits[r])
                c = float(ref[r, :reach].float().topk(min(k, reach)).values[-1])
                mag = torch.tensor([abs(c)], dtype=torch.bfloat16)
                bits = int(mag.view(torch.int16).to(torch.int32)[0]) & 65535
                nxt = (
                    torch.tensor([bits + 1], dtype=torch.int16)
                    .view(torch.bfloat16)
                    .float()
                    .item()
                )
                bf_step = nxt - abs(c)
                d = float(row_d[r])
                bound = max(bf_step, 2 * d)
                ds = [
                    (i, float(ref[r, i - offset]), abs(float(ref[r, i - offset]) - c))
                    for i in sy
                    if 0 <= i - offset < reach
                ]
                if len(ds) != len(sy) or any(x[2] > bound for x in ds):
                    unexplained.append(
                        (r, "cut", c, "d", d, "bound", bound, "diff", ds[:6])
                    )
                else:
                    explained += 1
            quant = np.quantile(swaps, [0.5, 0.99, 1]).tolist() if swaps else [0, 0, 0]
            print(
                f"{step} layer={layer} identical={int(same.sum())} explained={explained} unexplained={len(unexplained)} swaps_p50_p99_max={quant} row_d_max={row_d.max().item():.9g} first_unexplained={unexplained[:3]}",
                flush=True,
            )
            if unexplained:
                raise RuntimeError("unexplained index difference")
