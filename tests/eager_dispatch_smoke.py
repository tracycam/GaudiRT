"""Exercise the registered cold operators on actual device tensors."""

import os
import sys

assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
assert "habana_frameworks" not in sys.modules

import torch
import gaudirt
from gaudirt.compiler import compile as gaudirt_compile


def main():
    gaudirt.initialize(hbm_bytes=256 * 1024**2, pinned_bytes=8 * 1024**2)
    source = torch.arange(24, dtype=torch.int32).reshape(4, 6)
    index = torch.tensor([3, 0, 2], dtype=torch.int64)
    device = source.to("gaudirt:0")
    device_index = index.to("gaudirt:0")
    mask = device > 10
    zeros = torch.zeros_like(device)
    cases = (
        (mask, source > 10),
        (torch.where(mask, device, zeros), torch.where(source > 10, source, torch.zeros_like(source))),
        (device + 3, source + 3),
        (torch.cat((device[:2], device[2:]), dim=0), source),
        (torch.index_select(device, 0, device_index), torch.index_select(source, 0, index)),
        (torch.argmax(device, dim=1), torch.argmax(source, dim=1)),
        (device.to(torch.bfloat16), source.to(torch.bfloat16)),
    )
    for actual, expected in cases:
        assert torch.equal(actual.cpu(), expected)
    assert device[2, 3].item() == int(source[2, 3].item())
    assert int(device.to(torch.int64)[1, 2].item()) == int(source[1, 2].item())
    assert bool(mask[3, 5].item()) is bool((source[3, 5] > 10).item())
    assert abs(float(device.to(torch.bfloat16)[0, 4].item()) - float(source[0, 4].item())) == 0.0
    assert abs(float(device.to(torch.float32)[2, 1].item()) - float(source[2, 1].item())) == 0.0
    assert torch.equal(torch.count_nonzero(device - 5, dim=-1).cpu(), torch.count_nonzero(source - 5, dim=-1))
    assert torch.equal(torch.count_nonzero(mask).cpu(), torch.count_nonzero(source > 10))
    assert torch.equal(device.sum().cpu(), source.sum(dtype=source.dtype))
    assert int(device.sum().item()) == int(source.sum().item())
    assert torch.allclose(device.float().mean().cpu(), source.float().mean(), atol=1e-5, rtol=1e-5)
    assert torch.equal(device[0].amax(0).cpu(), source[0].amax(0))

    u = torch.empty((8, 16), dtype=torch.bfloat16, device="gaudirt:0")
    u.uniform_(-0.5, 0.5)
    u_cpu = u.cpu()
    assert bool(torch.isfinite(u_cpu).all()) and float(u_cpu.min()) >= -0.5 and float(u_cpu.max()) <= 0.5
    assert float(u_cpu.max() - u_cpu.min()) > 0.0
    u.normal_(0.0, 1.0)
    u_norm_cpu = u.cpu()
    assert bool(torch.isfinite(u_norm_cpu).all()) and float(u_norm_cpu.max() - u_norm_cpu.min()) > 0.0

    mapping = torch.full((16,), -7, dtype=torch.int32, device="gaudirt:0")
    sel_cpu = torch.tensor([1, 2, 5, 9], dtype=torch.int64)
    vals_dev = torch.tensor([10, 20, 50, 90], dtype=torch.int32, device="gaudirt:0")
    mapping[sel_cpu] = vals_dev
    expected_map = torch.full((16,), -7, dtype=torch.int32)
    expected_map[sel_cpu] = vals_dev.cpu()
    assert torch.equal(mapping.cpu(), expected_map)

    mat_dev = torch.arange(24, dtype=torch.int32, device="gaudirt:0").reshape(4, 6)
    mat_ref = torch.arange(24, dtype=torch.int32).reshape(4, 6)
    col_idx = torch.tensor([4, 1], dtype=torch.int64)
    col_vals = torch.arange(100, 108, dtype=torch.int32, device="gaudirt:0").reshape(4, 2)
    mat_dev[:, col_idx] = col_vals
    mat_ref[:, col_idx] = col_vals.cpu()
    assert torch.equal(mat_dev.cpu(), mat_ref)
    assert torch.equal(mat_dev[:, col_idx].cpu(), mat_ref[:, col_idx])

    del actual, expected, cases, mask, zeros, device, device_index, u, mapping, vals_dev, mat_dev, col_vals

    def _inplace_fx_fn(x, shared, gate_w):
        y = x * 2.0
        g = torch.sigmoid(gate_w) * shared
        y.add_(g)
        y += 0.5
        y.masked_fill_(x < 0, -1.0)
        return y.view(-1)

    compiled_inplace = gaudirt_compile(_inplace_fx_fn, dynamic_arg_indices=(0, 1, 2))
    x_cpu = torch.linspace(-2.0, 2.0, 24, dtype=torch.bfloat16).reshape(4, 6)
    shared_cpu = torch.arange(24, dtype=torch.bfloat16).reshape(4, 6) * 0.25
    gate_cpu = torch.zeros((4, 1), dtype=torch.bfloat16)
    expected_inplace = _inplace_fx_fn(x_cpu, shared_cpu, gate_cpu)
    x_dev = x_cpu.to("gaudirt:0")
    shared_dev = shared_cpu.to("gaudirt:0")
    gate_dev = gate_cpu.to("gaudirt:0")
    for _ in range(2):
        actual_inplace = compiled_inplace(x_dev, shared_dev, gate_dev)
        assert torch.equal(actual_inplace.cpu(), expected_inplace)
        del actual_inplace

    del compiled_inplace, x_dev, shared_dev, gate_dev

    def _partition_helper_fn(x, shared, idx, w_gate):
        h = (x * 2.0)[idx]
        w = w_gate.squeeze().reshape(1, -1)
        gate = torch.nn.functional.linear(h.float(), w)
        out = h.clone()
        out.add_((torch.sigmoid(gate) * shared[idx].float()).to(out.dtype))
        return out

    compiled_part = gaudirt_compile(_partition_helper_fn, dynamic_arg_indices=(0, 1, 2))
    idx_cpu = torch.tensor([0, 2, 3], dtype=torch.int64)
    w_gate_cpu = torch.zeros((1, 6), dtype=torch.float32)
    expected_part = _partition_helper_fn(x_cpu, shared_cpu, idx_cpu, w_gate_cpu)
    x_part = x_cpu.to("gaudirt:0")
    shared_part = shared_cpu.to("gaudirt:0")
    idx_part = idx_cpu.to("gaudirt:0")
    idx_part._gaudirt_validated_rows = x_part.shape[0]
    w_gate_part = w_gate_cpu.to("gaudirt:0")
    actual_part = compiled_part(x_part, shared_part, idx_part, w_gate_part)
    assert torch.allclose(actual_part.cpu(), expected_part, atol=1e-2, rtol=1e-2)
    del actual_part, compiled_part, x_part, shared_part, idx_part, w_gate_part

    import gc

    class _PlainHolder:
        def __init__(self, p, buf):
            self.p = p
            self.buf = gaudirt.mark_static(buf)

        def forward(self, x, idx):
            h = (x * 2.0)[idx]
            return torch.nn.functional.linear(h, self.p) + self.buf

    holder = _PlainHolder(
        torch.nn.Parameter(torch.eye(6, dtype=torch.bfloat16).to("gaudirt:0"), requires_grad=False),
        torch.full((6,), 2.0, dtype=torch.bfloat16).to("gaudirt:0"),
    )
    assert getattr(holder.buf, "_gaudirt_static_binding", False) is True
    assert getattr(holder.p, "_gaudirt_static_binding", False) is False
    compiled_holder = gaudirt_compile(holder.forward, dynamic_arg_indices=(0, 1))
    xh = x_cpu.to("gaudirt:0")
    idxh = torch.tensor([0, 2, 3], dtype=torch.int64).to("gaudirt:0")
    idxh._gaudirt_validated_rows = xh.shape[0]
    expected_h = (x_cpu * 2.0)[torch.tensor([0, 2, 3])] + 2.0
    for _ in range(2):
        yh = compiled_holder(xh, idxh)
        assert torch.allclose(yh.cpu(), expected_h, atol=1e-2, rtol=1e-2)
        del yh
    assert compiled_holder._gaudirt_last_execution._binding_attempted is True
    del compiled_holder, holder, xh, idxh
    gc.collect()

    gaudirt.empty_cache()
    gaudirt.shutdown()
    print("cold comparison, where, arithmetic, cat, indexing, argmax, item, count_nonzero and cast passed", flush=True)


if __name__ == "__main__":
    main()
