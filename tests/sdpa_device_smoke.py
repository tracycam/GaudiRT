"""Device smoke and numerical parity tests for generic F.scaled_dot_product_attention."""

import gc
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import gaudirt
from gaudirt.compiler import compile as gaudirt_compile


def check_parity(name: str, got: torch.Tensor, ref: torch.Tensor, min_cos: float, max_rel_l2: float):
    g = got.to("cpu").float().reshape(-1)
    r = ref.to("cpu").float().reshape(-1)
    cos = F.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item()
    rel_l2 = (g - r).norm().item() / max(r.norm().item(), 1e-12)
    max_abs = (g - r).abs().max().item()
    print(f"  [PASS? {name}] cos={cos:.7f} rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}")
    assert math.isfinite(cos) and cos >= min_cos, f"{name}: cos={cos} < {min_cos}"
    assert math.isfinite(rel_l2) and rel_l2 <= max_rel_l2, f"{name}: rel_l2={rel_l2} > {max_rel_l2}"


def run_eager_tests(dev: torch.device):
    print("=== 1. Eager F.scaled_dot_product_attention parity ===")
    torch.manual_seed(42)

    # 1a. BF16 non-causal MHA (4D)
    q = torch.randn(1, 14, 1280, 128, dtype=torch.bfloat16)
    k = torch.randn(1, 14, 1280, 128, dtype=torch.bfloat16)
    v = torch.randn(1, 14, 1280, 128, dtype=torch.bfloat16)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False)
    out = F.scaled_dot_product_attention(q.to(dev), k.to(dev), v.to(dev), is_causal=False)
    check_parity("bf16_noncausal_1280", out, ref, 0.9999, 1e-2)

    # 1b. BF16 causal MHA (4D, custom scale)
    q2 = torch.randn(2, 8, 512, 128, dtype=torch.bfloat16)
    k2 = torch.randn(2, 8, 512, 128, dtype=torch.bfloat16)
    v2 = torch.randn(2, 8, 512, 128, dtype=torch.bfloat16)
    ref2 = F.scaled_dot_product_attention(q2.float(), k2.float(), v2.float(), is_causal=True, scale=0.1)
    out2 = F.scaled_dot_product_attention(q2.to(dev), k2.to(dev), v2.to(dev), is_causal=True, scale=0.1)
    check_parity("bf16_causal_512_scale", out2, ref2, 0.9999, 1e-2)

    # 1c. FP32 non-causal MHA (4D, head_dim=64 like ViT-VAE)
    qf = torch.randn(1, 8, 517, 64, dtype=torch.float32)
    kf = torch.randn(1, 8, 517, 64, dtype=torch.float32)
    vf = torch.randn(1, 8, 517, 64, dtype=torch.float32)
    reff = F.scaled_dot_product_attention(qf, kf, vf, is_causal=False)
    outf = F.scaled_dot_product_attention(qf.to(dev), kf.to(dev), vf.to(dev), is_causal=False)
    check_parity("f32_noncausal_517_d64", outf, reff, 0.999999, 1e-3)

    # 1d. BF16 GQA (H_q=16, H_kv=2, causal — like Qwen3-VL TP=4)
    qg = torch.randn(1, 16, 256, 128, dtype=torch.bfloat16)
    kg = torch.randn(1, 2, 256, 128, dtype=torch.bfloat16)
    vg = torch.randn(1, 2, 256, 128, dtype=torch.bfloat16)
    refg = F.scaled_dot_product_attention(qg.float(), kg.float(), vg.float(), is_causal=True, enable_gqa=True)
    outg = F.scaled_dot_product_attention(qg.to(dev), kg.to(dev), vg.to(dev), is_causal=True, enable_gqa=True)
    check_parity("bf16_gqa_causal_16x2", outg, refg, 0.9999, 1e-2)

    # 1e. 3D non-causal + transposed non-contiguous input
    q3 = torch.randn(128, 4, 64, dtype=torch.bfloat16).transpose(0, 1)  # (4, 128, 64) strided
    k3 = torch.randn(128, 4, 64, dtype=torch.bfloat16).transpose(0, 1)
    v3 = torch.randn(128, 4, 64, dtype=torch.bfloat16).transpose(0, 1)
    ref3 = F.scaled_dot_product_attention(q3.float(), k3.float(), v3.float())
    out3 = F.scaled_dot_product_attention(q3.to(dev), k3.to(dev), v3.to(dev))
    check_parity("bf16_3d_strided", out3, ref3, 0.9999, 1e-2)

    # 1f. Additive float mask & bool mask
    qm = torch.randn(1, 4, 128, 64, dtype=torch.bfloat16)
    km = torch.randn(1, 4, 192, 64, dtype=torch.bfloat16)
    vm = torch.randn(1, 4, 192, 64, dtype=torch.bfloat16)
    add_mask = torch.zeros(1, 1, 128, 192, dtype=torch.bfloat16)
    add_mask[..., 100:] = float("-inf")
    ref_am = F.scaled_dot_product_attention(qm.float(), km.float(), vm.float(), attn_mask=add_mask.float())
    out_am = F.scaled_dot_product_attention(qm.to(dev), km.to(dev), vm.to(dev), attn_mask=add_mask.to(dev))
    check_parity("bf16_additive_mask", out_am, ref_am, 0.9999, 1e-2)

    bool_mask = torch.ones(128, 192, dtype=torch.bool)
    bool_mask[:, 120:] = False
    ref_bm = F.scaled_dot_product_attention(qm.float(), km.float(), vm.float(), attn_mask=bool_mask)
    out_bm = F.scaled_dot_product_attention(qm.to(dev), km.to(dev), vm.to(dev), attn_mask=bool_mask.to(dev))
    check_parity("bf16_bool_mask", out_bm, ref_bm, 0.9999, 1e-2)

    # 1g. Forced Q-slicing parity (GAUDIRT_SDPA_Q_SLICE=300 on L=1280 -> 4*300 + 80 tail)
    os.environ["GAUDIRT_SDPA_Q_SLICE"] = "300"
    try:
        out_qs = F.scaled_dot_product_attention(q.to(dev), k.to(dev), v.to(dev), is_causal=False)
        check_parity("bf16_qsliced_300_L1280", out_qs, ref, 0.9999, 1e-2)
    finally:
        os.environ.pop("GAUDIRT_SDPA_Q_SLICE", None)

    # 1g2. Dynamic FP8 SDPA (GAUDIRT_SDPA_FP8=1): unsliced, Q-sliced, and causal GQA
    os.environ["GAUDIRT_SDPA_FP8"] = "1"
    try:
        out_fp8 = F.scaled_dot_product_attention(q.to(dev), k.to(dev), v.to(dev), is_causal=False)
        check_parity("fp8_noncausal_1280", out_fp8, ref, 0.995, 0.12)
        os.environ["GAUDIRT_SDPA_Q_SLICE"] = "300"
        out_fp8_qs = F.scaled_dot_product_attention(q.to(dev), k.to(dev), v.to(dev), is_causal=False)
        check_parity("fp8_qsliced_300_L1280", out_fp8_qs, ref, 0.995, 0.12)
        os.environ.pop("GAUDIRT_SDPA_Q_SLICE", None)
        out_fp8_gqa = F.scaled_dot_product_attention(
            qg.to(dev), kg.to(dev), vg.to(dev), is_causal=True, enable_gqa=True
        )
        check_parity("fp8_gqa_causal_16x2", out_fp8_gqa, refg, 0.995, 0.12)
    finally:
        os.environ.pop("GAUDIRT_SDPA_Q_SLICE", None)
        os.environ.pop("GAUDIRT_SDPA_FP8", None)

    # 1h. Fail-fast on dropout_p != 0
    try:
        F.scaled_dot_product_attention(q.to(dev), k.to(dev), v.to(dev), dropout_p=0.1)
        raise AssertionError("expected failure for dropout_p != 0")
    except RuntimeError as e:
        assert "dropout_p" in str(e)
        print("  [PASS fail_fast_dropout]", e)


def run_compiled_tests(dev: torch.device):
    print("=== 2. gaudirt.compile FX SegmentedRunner SDPA parity ===")
    torch.manual_seed(123)

    class MiniAttn(nn.Module):
        def __init__(self, hidden=512, heads=8, head_dim=64):
            super().__init__()
            self.heads = heads
            self.head_dim = head_dim
            self.qkv = nn.Linear(hidden, 3 * heads * head_dim, bias=False)
            self.out = nn.Linear(heads * head_dim, hidden, bias=False)

        def forward(self, x):
            # x: (B, L, hidden), B is dynamic dim 0
            B, L, _ = x.shape
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            q = q.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
            k = k.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
            v = v.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
            y = y.transpose(1, 2).reshape(B, L, self.heads * self.head_dim)
            return x + self.out(y)

    mod_cpu = MiniAttn().eval().bfloat16()
    mod_dev = MiniAttn().eval().bfloat16()
    mod_dev.load_state_dict(mod_cpu.state_dict())
    mod_dev = mod_dev.to(dev)

    compiled = gaudirt_compile(mod_dev, dynamic_arg_indices=(0,))
    for b in (1, 2):
        x = torch.randn(b, 256, 512, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = mod_cpu(x.float().bfloat16()).float()
            got = compiled(x.to(dev))
        check_parity(f"compiled_fx_sdpa_B{b}", got, ref, 0.9999, 1.5e-2)

    sched = compiled._gaudirt_last_execution.runner.schedule_summary()
    print("  Compiled schedule:", sched)
    assert any(item[0] == "sdpa" for item in sched), f"expected sdpa segment in {sched}"


def run_perf_check(dev: torch.device):
    print("=== 3. Eager SDPA perf sanity (TP=4 H3 dims: H=14, D=128) ===")
    for L in (1280, 4352):
        q = torch.randn(1, 14, L, 128, dtype=torch.bfloat16, device=dev)
        k = torch.randn(1, 14, L, 128, dtype=torch.bfloat16, device=dev)
        v = torch.randn(1, 14, L, 128, dtype=torch.bfloat16, device=dev)
        # Warmup
        for _ in range(3):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        gaudirt.synchronize()
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        gaudirt.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
        tflops = (4.0 * 14 * L * L * 128) / (ms * 1e-3) / 1e12
        print(f"  L={L}: {ms:.3f} ms ({tflops:.1f} TF/s)")


def main():
    gaudirt.initialize(hbm_bytes=2 << 30)
    try:
        dev = torch.device("gaudirt:0")
        run_eager_tests(dev)
        run_compiled_tests(dev)
        run_perf_check(dev)
        print("ALL SDPA DEVICE TESTS PASSED!")
    finally:
        gc.collect()
        gaudirt.shutdown()


if __name__ == "__main__":
    main()
