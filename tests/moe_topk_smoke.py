import torch
import torch.nn.functional as F

import gaudirt
from gaudirt import compiler


def cpu_router_topk_ref(logits: torch.Tensor, correction_bias, top_k: int,
                        scoring_mode: int, renormalize: bool, routed_scale: float):
    x = logits.float()
    if scoring_mode == 0:
        probs = torch.softmax(x, dim=-1)
    elif scoring_mode == 1:
        probs = torch.sigmoid(x)
    else:
        raise ValueError(f"bad scoring_mode={scoring_mode}")

    if correction_bias is not None:
        scores = probs + correction_bias.float().unsqueeze(0)
        _, idx = torch.topk(scores, k=top_k, dim=-1, sorted=True)
        weights = torch.gather(probs, dim=-1, index=idx)
    elif scoring_mode == 0:
        _, idx = torch.topk(x, k=top_k, dim=-1, sorted=True)
        weights = torch.gather(probs, dim=-1, index=idx)
    else:
        weights, idx = torch.topk(probs, k=top_k, dim=-1, sorted=True)

    if renormalize:
        denom = weights.sum(dim=-1, keepdim=True)
        weights = torch.where(denom > 0, weights / denom, weights)
    if routed_scale != 1.0:
        weights = weights * routed_scale
    return weights, idx.to(torch.int32)


def make_separated_logits(tokens: int, experts: int, seed: int, dtype: torch.dtype):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(tokens, experts, generator=gen, dtype=torch.float32) * 1.5
    if dtype == torch.bfloat16:
        # Ensure all top-12 scores per row have > 1e-3 probability spacing in BF16 (avoid artificial BF16 collisions).
        _, top_idx = torch.topk(base, k=min(16, experts), dim=-1)
        for r in range(tokens):
            vals = torch.linspace(4.5, -0.5, steps=top_idx.shape[1], dtype=torch.float32)
            base[r, top_idx[r]] = vals
    return base.to(dtype)


def assert_router_match(w_dev, id_dev, logits_cpu, bias_cpu, top_k, scoring_mode, renormalize, routed_scale, tag):
    w_ref, id_ref = cpu_router_topk_ref(logits_cpu, bias_cpu, top_k, scoring_mode, renormalize, routed_scale)
    w_got = w_dev.cpu().float()
    id_got = id_dev.cpu().to(torch.int32)

    probs = torch.softmax(logits_cpu.float(), dim=-1) if scoring_mode == 0 else torch.sigmoid(logits_cpu.float())
    rank_scores = (probs + bias_cpu.float().unsqueeze(0)) if bias_cpu is not None else (
        logits_cpu.float() if scoring_mode == 0 else probs
    )
    sorted_vals, _ = torch.sort(rank_scores, dim=-1, descending=True)
    gaps = sorted_vals[:, :top_k] - sorted_vals[:, 1:top_k + 1]
    non_tie = gaps.amin(dim=-1) > 1e-3
    assert non_tie.any(), f"{tag}: expected non-tie tokens"

    id_match = (id_got[non_tie] == id_ref[non_tie]).all().item()
    assert id_match, f"{tag}: topk_ids mismatch:\ngot={id_got[non_tie][:2]}\nref={id_ref[non_tie][:2]}"

    tol = 2e-3 if logits_cpu.dtype == torch.bfloat16 else 1e-5
    max_abs = (w_got - w_ref).abs().max().item()
    assert max_abs <= tol, f"{tag}: weight max_abs={max_abs:.6e} > {tol}"
    return max_abs


class RouterModule(torch.nn.Module):
    def __init__(self, correction_bias, top_k: int, scoring_mode: int,
                 renormalize: bool, routed_scale: float):
        super().__init__()
        self.top_k = top_k
        self.scoring_mode = scoring_mode
        self.renormalize = renormalize
        self.routed_scale = routed_scale
        if correction_bias is not None:
            self.register_buffer("correction_bias", correction_bias)
        else:
            self.correction_bias = None

    def forward(self, logits):
        return torch.ops.gaudirt._moe_router_topk_validated(
            logits,
            self.correction_bias,
            self.top_k,
            self.scoring_mode,
            self.renormalize,
            self.routed_scale,
        )


def main():
    gaudirt.initialize(hbm_bytes=512 * 1024**2)
    dev = torch.device("gaudirt:0")

    configs = [
        # (experts, top_k, scoring_mode, has_bias, renormalize, routed_scale, dtype)
        (128, 8, 0, False, True, 1.0, torch.bfloat16),
        (128, 8, 1, True, True, 2.5, torch.bfloat16),
        (256, 8, 0, False, False, 1.75, torch.float32),
        (512, 8, 1, True, True, 2.0, torch.bfloat16),
        (128, 8, 1, False, False, 1.0, torch.bfloat16),
    ]

    for idx, (experts, top_k, scoring_mode, has_bias, renormalize, routed_scale, dtype) in enumerate(configs):
        bias_cpu = None
        bias_dev = None
        if has_bias:
            gen = torch.Generator(device="cpu").manual_seed(900 + idx)
            bias_cpu = torch.randn(experts, generator=gen, dtype=torch.float32) * 0.2
            bias_dev = bias_cpu.to(dev)

        for tokens in (1, 7, 33, 128):
            logits_cpu = make_separated_logits(tokens, experts, seed=100 * idx + tokens, dtype=dtype)
            logits_dev = logits_cpu.to(dev)
            w_dev, id_dev = torch.ops.gaudirt._moe_router_topk_validated(
                logits_dev, bias_dev, top_k, scoring_mode, renormalize, routed_scale
            )
            max_abs = assert_router_match(
                w_dev, id_dev, logits_cpu, bias_cpu, top_k, scoring_mode, renormalize, routed_scale,
                tag=f"eager(E={experts},T={tokens},mode={scoring_mode},bias={has_bias},renorm={renormalize},dtype={dtype})",
            )
            if tokens == 33:
                print(f"[PASS] eager cfg={idx} E={experts} mode={scoring_mode} bias={has_bias} max_abs={max_abs:.2e}")

        # Compiled FX path + zero warm recompiles across same bucket (T=9->15 in 16, T=65->100 in 128).
        mod = RouterModule(bias_dev, top_k, scoring_mode, renormalize, routed_scale).to(dev)
        compiled = compiler.compile(mod, dynamic_arg_indices=(0,))

        for warmup_t in (15, 100):
            x_warm = make_separated_logits(warmup_t, experts, seed=5000 + idx + warmup_t, dtype=dtype).to(dev)
            w_warm, id_warm = compiled(x_warm)
            gaudirt.synchronize()

        miss_before = gaudirt.recipe_cache_stats()[1]
        for test_t in (9, 15, 65, 100):
            x_cpu = make_separated_logits(test_t, experts, seed=7000 + idx + test_t, dtype=dtype)
            w_c, id_c = compiled(x_cpu.to(dev))
            gaudirt.synchronize()
            assert_router_match(
                w_c, id_c, x_cpu, bias_cpu, top_k, scoring_mode, renormalize, routed_scale,
                tag=f"compiled(E={experts},T={test_t},mode={scoring_mode},bias={has_bias})",
            )
        miss_after = gaudirt.recipe_cache_stats()[1]
        assert miss_after == miss_before, (
            f"Warm recompile detected in moe_router_topk cfg={idx}: {miss_before} -> {miss_after}"
        )
        print(f"[PASS] compiled cfg={idx} E={experts} zero_warm_recompiles ({miss_before}->{miss_after})")

    print("ALL moe_topk_smoke checks PASSED")


if __name__ == "__main__":
    main()
