#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""`aten::unfold` and the boolean-mask form of `aten::index_put_`.

SGLang's attention-DP batch metadata all-gather reconciles the per-rank token
counts on the device: `tensor.repeat(ranks, 1, 1)` to build the gather buffer
(which is `unsqueeze` + `unfold` + `reshape` in ATen) and then
`rows[active == 0] = fallback`. Neither op had a PrivateUse1 kernel, so the
gather died before it could run. Both are views/cold writes with no kernel of
their own; this test compares them with the CPU implementation on the shapes the
gather uses, plus the fail-fast boundaries.

    HABANA_VISIBLE_MODULES=0 python tests/eager_view_mask_put_smoke.py
"""

import os
import sys

assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
assert "habana_frameworks" not in sys.modules

import torch

import gaudirt

DEVICE = "gaudirt:0"


def unfold_cases():
    """(shape, dim, size, step) in the CPU reference's own terms."""
    return [
        ((12,), 0, 3, 1),
        ((12,), 0, 3, 3),
        ((12,), 0, 12, 1),
        ((12,), 0, 0, 1),
        ((6, 7), 0, 4, 2),
        ((6, 7), 1, 2, 1),
        ((6, 7), -1, 2, 3),
        ((3, 5, 7), 1, 2, 2),
        ((2, 3, 4, 5), 2, 3, 1),
    ]


def check_unfold():
    for shape, dim, size, step in unfold_cases():
        base = torch.arange(
            int(torch.tensor(shape).prod()), dtype=torch.int32
        ).reshape(shape) - 7
        reference = base.unfold(dim, size, step)
        got = base.to(DEVICE).unfold(dim, size, step)
        assert tuple(got.shape) == tuple(reference.shape), (
            shape, dim, size, step, got.shape, reference.shape
        )
        assert torch.equal(got.cpu(), reference), (shape, dim, size, step, "values")
        assert got.device.type == "gaudirt"
        print(f"unfold {shape} dim={dim} size={size} step={step}: "
              f"{tuple(got.shape)} exact", flush=True)


def check_repeat():
    """`repeat` is the composite that needed `unfold`."""
    base = torch.arange(20, dtype=torch.int64).reshape(4, 5) - 3
    for repeats in ((2, 3), (1, 1), (3, 1), (2, 1, 2)):
        reference = base.repeat(*repeats)
        got = base.to(DEVICE).repeat(*repeats)
        assert torch.equal(got.cpu(), reference), (repeats, "values")
        print(f"repeat {repeats}: {tuple(got.shape)} exact", flush=True)
    # The gather's own shape: [width] -> [ranks, 1, width] of one metadata row.
    fallback = torch.arange(11, dtype=torch.int64) - 5
    for ranks in (1, 4, 8):
        reference = fallback.repeat(ranks, 1, 1)
        got = fallback.to(DEVICE).repeat(ranks, 1, 1)
        assert torch.equal(got.cpu(), reference), (ranks, "metadata")
    print("repeat metadata rows [1,4,8]: exact", flush=True)


def check_mask_put():
    generator = torch.Generator().manual_seed(7)
    for rows, width in ((4, 11), (1, 3), (16, 5)):
        for true_fraction in (0.0, 0.25, 0.5, 1.0):
            mask_cpu = torch.rand(rows, generator=generator) < true_fraction
            true_rows = int(mask_cpu.sum())
            base_cpu = torch.randint(-50, 50, (rows, width), generator=generator,
                                     dtype=torch.int32)
            # A broadcast row: every true position takes the same row.
            row_cpu = torch.arange(width, dtype=torch.int32) * 3 - 4
            expected = base_cpu.clone()
            expected[mask_cpu] = row_cpu
            got = base_cpu.to(DEVICE)
            got[mask_cpu.to(DEVICE)] = row_cpu.to(DEVICE)
            assert torch.equal(got.cpu(), expected), (rows, width, true_fraction, "row")
            # One value row per true position, in order.
            values_cpu = torch.arange(true_rows * width, dtype=torch.int32).reshape(
                true_rows, width
            )
            expected = base_cpu.clone()
            expected[mask_cpu] = values_cpu
            got = base_cpu.to(DEVICE)
            got[mask_cpu.to(DEVICE)] = values_cpu.to(DEVICE)
            assert torch.equal(got.cpu(), expected), (rows, width, true_fraction, "rows")
            # A scalar value broadcasts to every true position.
            expected = base_cpu.clone()
            expected[mask_cpu] = 5
            got = base_cpu.to(DEVICE)
            got[mask_cpu.to(DEVICE)] = 5
            assert torch.equal(got.cpu(), expected), (rows, width, true_fraction, "scalar")
            print(f"mask put {rows}x{width} true={true_rows}: exact", flush=True)

    # A strided mask and a strided target, as the gather's flat view can be.
    base_cpu = torch.arange(24, dtype=torch.int64).reshape(8, 3)
    storage = torch.empty(48, dtype=torch.int64, device=DEVICE)
    target = storage[:48:2].reshape(8, 3)
    target.copy_(base_cpu)
    mask_storage = torch.zeros(16, dtype=torch.bool)
    mask_storage[::2] = torch.tensor([True, False, True, False, False, True, True, False])
    mask_cpu = mask_storage[::2]
    mask_storage_dev = torch.zeros(16, dtype=torch.bool, device=DEVICE)
    mask_storage_dev[::2].copy_(mask_cpu)
    mask_dev = mask_storage_dev[::2]
    assert mask_cpu.stride(0) == 2 and mask_dev.stride(0) == 2
    expected = base_cpu.clone()
    expected[mask_cpu] = 2
    target[mask_dev] = 2
    assert torch.equal(storage[:48:2].reshape(8, 3).cpu(), expected), "strided target"

    # Overlapping source: the values come from the tensor being written.
    base_cpu = torch.arange(32, dtype=torch.int64)
    expected = base_cpu.clone()
    indices = torch.tensor([1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.int64)
    expected[indices] = base_cpu[:8]
    device_base = base_cpu.to(DEVICE)
    device_base[indices.to(DEVICE)] = device_base[:8]
    assert torch.equal(device_base.cpu(), expected), "overlapping source"
    print("mask put strided target and overlapping source: exact", flush=True)


def check_leading_axes_put():
    """`table[rows, cols] = values`: one 1-D index per leading axis."""
    generator = torch.Generator().manual_seed(11)
    for dtype in (torch.int32, torch.int64):
        for rows, width, count in ((4, 7, 3), (6, 5, 6), (2, 9, 0)):
            base = torch.randint(-50, 50, (rows, width), generator=generator, dtype=torch.int64)
            row_index = torch.randint(0, rows, (count,), generator=generator)
            col_index = torch.randint(0, width, (count,), generator=generator)
            values = torch.arange(count, dtype=torch.int64) * 7 - 3
            expected = base.clone()
            expected[row_index.long(), col_index.long()] = values
            target = base.to(dtype).to(DEVICE)
            target[row_index.to(dtype).to(DEVICE), col_index.to(dtype).to(DEVICE)] = \
                values.to(dtype).to(DEVICE)
            assert torch.equal(target.cpu(), expected.to(dtype)), (dtype, rows, width, count)
            print(f"leading-axes put 2-D {dtype} rows={rows} width={width} count={count}: exact",
                  flush=True)

    # Three leading axes, and a scalar value.
    base = torch.arange(2 * 3 * 4, dtype=torch.int32).reshape(2, 3, 4) - 5
    a = torch.tensor([0, 1, 1], dtype=torch.int32)
    b = torch.tensor([0, 2, 2], dtype=torch.int32)
    c = torch.tensor([1, 3, 0], dtype=torch.int32)
    expected = base.clone()
    expected[a.long(), b.long(), c.long()] = torch.tensor([100, 200, 300], dtype=torch.int32)
    target = base.to(DEVICE)
    target[a.to(DEVICE), b.to(DEVICE), c.to(DEVICE)] = \
        torch.tensor([100, 200, 300], dtype=torch.int32).to(DEVICE)
    assert torch.equal(target.cpu(), expected), "3-D leading axes"
    print("leading-axes put 3-D: exact", flush=True)

    # A CPU values tensor and a CPU index pair, as the request table passes them.
    base = torch.zeros((3, 4), dtype=torch.int32)
    expected = base.clone()
    expected[torch.tensor([1]), torch.tensor([2])] = torch.tensor([9], dtype=torch.int32)
    target = base.to(DEVICE)
    target[torch.tensor([1]), torch.tensor([2])] = torch.tensor([9], dtype=torch.int32)
    assert torch.equal(target.cpu(), expected), "CPU indices and values"
    print("leading-axes put with CPU indices and values: exact", flush=True)


def check_refusals():
    def refuses(name, call):
        try:
            call()
        except (RuntimeError, IndexError) as error:
            print(f"refused {name}: {str(error).splitlines()[0][:90]}", flush=True)
            return
        raise SystemExit(f"{name} was accepted")

    base = torch.zeros((4, 3), dtype=torch.int64, device=DEVICE)
    values = torch.ones((4, 3), dtype=torch.int64, device=DEVICE)
    def write_with_2d_mask():
        base[torch.ones((4, 3), dtype=torch.bool, device=DEVICE)] = values

    refuses("a 2-D mask", write_with_2d_mask)
    refuses("a short mask",
            lambda: base.index_put_((torch.ones(3, dtype=torch.bool, device=DEVICE),),
                                    values[:3]))
    refuses("unfold past the dimension",
            lambda: base.unfold(0, 5, 1))
    refuses("unfold with a zero step",
            lambda: base.unfold(0, 2, 0))


def main():
    gaudirt.initialize(hbm_bytes=512 * 1024 * 1024, pinned_bytes=8 * 1024 * 1024)
    check_unfold()
    check_repeat()
    check_mask_put()
    check_leading_axes_put()
    check_refusals()
    gaudirt.synchronize()
    print("eager_view_mask_put: PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
