"""Live device smoke test for GaudiRT ATen composites, FX lowerings, and extension hooks."""

import os
import sys
import tempfile

import torch
import gaudirt


def _check_close(actual_dev, expected_cpu, *, atol=1e-4, rtol=1e-4, label=""):
    actual = actual_dev.cpu()
    assert actual.shape == expected_cpu.shape, f"{label}: shape {actual.shape} != {expected_cpu.shape}"
    assert actual.dtype == expected_cpu.dtype, f"{label}: dtype {actual.dtype} != {expected_cpu.dtype}"
    assert torch.allclose(actual.float(), expected_cpu.float(), atol=atol, rtol=rtol, equal_nan=True), (
        f"{label}: max_err={(actual.float() - expected_cpu.float()).abs().max().item()}"
    )


def test_aten_composites(device):
    torch.manual_seed(42)

    # 1. var.correction / var.dim
    x_cpu = torch.randn((2, 8, 16), dtype=torch.bfloat16)
    x_dev = x_cpu.to(device)
    for corr in (0, 1):
        for keepdim in (False, True):
            ref = torch.var(x_cpu.float(), dim=(-1,), correction=corr, keepdim=keepdim).to(torch.bfloat16)
            got = torch.var(x_dev, dim=(-1,), correction=corr, keepdim=keepdim)
            _check_close(got, ref, atol=2e-2, rtol=2e-2, label=f"var(corr={corr},keepdim={keepdim})")
    ref_all = torch.var(x_cpu.float(), unbiased=True).to(torch.bfloat16)
    got_all = torch.var(x_dev, unbiased=True)
    _check_close(got_all, ref_all, atol=2e-2, rtol=2e-2, label="var(all)")

    # 2. replication_pad1d (positive pad & negative crop)
    p_cpu = torch.randn((2, 4, 10), dtype=torch.float32)
    p_dev = p_cpu.to(device)
    for pad in ((3, 2), (0, 4), (2, 0), (-2, 3)):
        ref = torch.nn.functional.pad(p_cpu, pad, mode="replicate")
        got = torch.nn.functional.pad(p_dev, pad, mode="replicate")
        _check_close(got, ref, atol=0.0, rtol=0.0, label=f"replication_pad1d({pad})")

    # 3. nan_to_num / nan_to_num_
    n_cpu = torch.tensor([1.5, float("nan"), float("inf"), float("-inf"), -2.25], dtype=torch.float32)
    n_dev = n_cpu.to(device)
    ref_n = torch.nan_to_num(n_cpu, nan=0.0, posinf=100.0, neginf=-100.0)
    got_n = torch.nan_to_num(n_dev, nan=0.0, posinf=100.0, neginf=-100.0)
    _check_close(got_n, ref_n, atol=0.0, rtol=0.0, label="nan_to_num")
    n_dev_ip = n_cpu.to(device)
    n_dev_ip.nan_to_num_(nan=-1.0, posinf=50.0, neginf=-50.0)
    ref_ip = n_cpu.clone().nan_to_num_(nan=-1.0, posinf=50.0, neginf=-50.0)
    _check_close(n_dev_ip, ref_ip, atol=0.0, rtol=0.0, label="nan_to_num_")

    # 4. lerp (Scalar, Tensor, in-place)
    a_cpu = torch.randn((4, 8), dtype=torch.bfloat16)
    b_cpu = torch.randn((4, 8), dtype=torch.bfloat16)
    w_cpu = torch.rand((4, 8), dtype=torch.bfloat16)
    a_dev, b_dev, w_dev = a_cpu.to(device), b_cpu.to(device), w_cpu.to(device)
    _check_close(torch.lerp(a_dev, b_dev, 0.25), torch.lerp(a_cpu.float(), b_cpu.float(), 0.25).to(torch.bfloat16), atol=2e-2, rtol=2e-2, label="lerp.Scalar")
    _check_close(torch.lerp(a_dev, b_dev, w_dev), torch.lerp(a_cpu.float(), b_cpu.float(), w_cpu.float()).to(torch.bfloat16), atol=2e-2, rtol=2e-2, label="lerp.Tensor")
    a_ip = a_cpu.to(device)
    a_ip.lerp_(b_dev, 0.5)
    _check_close(a_ip, torch.lerp(a_cpu.float(), b_cpu.float(), 0.5).to(torch.bfloat16), atol=2e-2, rtol=2e-2, label="lerp_.Scalar")

    # 5. addcmul / addcmul_
    t1_cpu = torch.randn((4, 8), dtype=torch.float32)
    t2_cpu = torch.randn((4, 8), dtype=torch.float32)
    s_cpu = torch.randn((4, 8), dtype=torch.float32)
    s_dev, t1_dev, t2_dev = s_cpu.to(device), t1_cpu.to(device), t2_cpu.to(device)
    _check_close(torch.addcmul(s_dev, t1_dev, t2_dev, value=0.3), torch.addcmul(s_cpu, t1_cpu, t2_cpu, value=0.3), label="addcmul")
    s_ip = s_cpu.to(device)
    s_ip.addcmul_(t1_dev, t2_dev, value=-1.5)
    _check_close(s_ip, s_cpu.clone().addcmul_(t1_cpu, t2_cpu, value=-1.5), label="addcmul_")
    print("[PASS] ATen composites (var, replication_pad1d, nan_to_num, lerp, addcmul)")


def test_fx_lowerings_and_hooks(device):
    torch.manual_seed(7)

    # 1. Same-device to(device=..., dtype=...), repeat_interleave, comparison methods
    def fx_block(x, k):
        xf = x.to(device=x.device, dtype=torch.float32)
        mask = xf.eq(xf) & xf.gt(-100.0) & xf.lt(100.0)
        masked = torch.where(mask, xf, torch.full_like(xf, 0.0))
        k_rep = k.repeat_interleave(3, dim=1)
        return masked.to(dtype=x.dtype), k_rep

    compiled = gaudirt.compile(fx_block, dynamic_arg_indices=())
    x_cpu = torch.randn((1, 4, 16, 32), dtype=torch.bfloat16)
    k_cpu = torch.randn((1, 2, 16, 32), dtype=torch.bfloat16)
    out_m, out_k = compiled(x_cpu.to(device), k_cpu.to(device))
    ref_m, ref_k = fx_block(x_cpu, k_cpu)
    _check_close(out_m, ref_m, atol=2e-2, rtol=2e-2, label="fx_to_and_cmp")
    _check_close(out_k, ref_k, atol=0.0, rtol=0.0, label="fx_repeat_interleave")
    print("[PASS] FX lowerings (same-device to, comparison methods, repeat_interleave)")

    # 2. Fail-fast on cross-device to() inside FX graph
    def bad_cross_device(x):
        return x.to(device="cpu")

    bad_compiled = gaudirt.compile(bad_cross_device, dynamic_arg_indices=())
    failed = False
    try:
        bad_compiled(x_cpu.to(device))
    except RuntimeError as exc:
        assert "cross-device" in str(exc) or "unsupported" in str(exc)
        failed = True
    assert failed, "Expected cross-device cast in FX graph to fail-fast"
    print("[PASS] FX cross-device to() fail-fast")

    # 3. Pluggable register_fx_lowering hook
    hook_calls = []

    def _custom_neg(builder, node):
        hook_calls.append(node.target)
        builder.lower_unary_ewise(node, 10)

    gaudirt.register_fx_lowering(torch.neg, _custom_neg)
    try:
        def hook_fn(x):
            return torch.neg(x) + 1.0

        compiled_hook = gaudirt.compile(hook_fn, dynamic_arg_indices=())
        y_cpu = torch.randn((4, 8), dtype=torch.float32)
        got_h = compiled_hook(y_cpu.to(device))
        _check_close(got_h, torch.neg(y_cpu) + 1.0, label="custom_fx_hook")
        assert len(hook_calls) >= 1, "Custom FX lowering hook was not invoked"
    finally:
        gaudirt.unregister_fx_lowering(torch.neg)
    print("[PASS] register_fx_lowering hook")

    # 4. register_tpc_library validation & deduplication
    missing_raised = False
    try:
        gaudirt.register_tpc_library("/nonexistent/libfake_tpc.so")
    except FileNotFoundError:
        missing_raised = True
    assert missing_raised
    old_gc = os.environ.get("GC_KERNEL_PATH")
    try:
        with tempfile.NamedTemporaryFile(suffix=".so") as tf:
            p1 = gaudirt.register_tpc_library(tf.name)
            p2 = gaudirt.register_tpc_library(tf.name)
            assert p1 == p2
            entries = [p for p in os.environ.get("GC_KERNEL_PATH", "").split(":") if p]
            assert entries.count(p1) == 1
    finally:
        if old_gc is None:
            os.environ.pop("GC_KERNEL_PATH", None)
        else:
            os.environ["GC_KERNEL_PATH"] = old_gc
    print("[PASS] register_tpc_library")


def main():
    gaudirt.initialize()
    device = torch.device(f"gaudirt:{gaudirt.current_device()}")
    try:
        test_aten_composites(device)
        test_fx_lowerings_and_hooks(device)
        assert "habana_frameworks" not in sys.modules
        print("ALL GAUDIRT RUNTIME CONTRACT CHECKS PASSED")
    finally:
        gaudirt.synchronize()


if __name__ == "__main__":
    main()
