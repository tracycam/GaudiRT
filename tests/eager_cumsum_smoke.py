#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""`aten::cumsum` on the device: the prefix sum SGLang's extend batches need.

`ForwardBatch.compute_position_torch` builds `extend_start_loc` with
`torch.cumsum(extend_seq_lens[:-1], dim=0)` on the device, so the first prefill
of every rank died on `aten::cumsum.out`. The implementation is a Hillis-Steele
doubling over the copy/add graphs: no host round trip, any dimension, int32 and
int64, the out variant included (the caller writes into a narrowed view).

    HABANA_VISIBLE_MODULES=0 python tests/eager_cumsum_smoke.py
"""

import os
import sys

assert os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0"
assert "habana_frameworks" not in sys.modules

import torch

import gaudirt

DEVICE = "gaudirt:0"


def make(shape, dtype, seed=3):
    generator = torch.Generator().manual_seed(seed)
    total = 1
    for size in shape:
        total *= size
    values = torch.randint(-20, 20, (total,), generator=generator, dtype=torch.int64)
    return values.reshape(shape).to(dtype)


def check_cases():
    cases = [
        ((1,), 0),
        ((2,), 0),
        ((5,), 0),
        ((17,), 0),
        ((128,), 0),
        ((0,), 0),
        ((3, 4), 0),
        ((3, 4), 1),
        ((3, 4), -1),
        ((2, 5, 3), 0),
        ((2, 5, 3), 1),
        ((2, 5, 3), 2),
        ((2, 5, 3), -2),
    ]
    for dtype in (torch.int32, torch.int64):
        for shape, dim in cases:
            reference = torch.cumsum(make(shape, dtype), dim)
            got = torch.cumsum(make(shape, dtype).to(DEVICE), dim)
            assert got.dtype == reference.dtype, (shape, dim, dtype, got.dtype)
            assert tuple(got.shape) == tuple(reference.shape), (shape, dim)
            assert torch.equal(got.cpu(), reference), (shape, dim, dtype, "values")
            print(f"cumsum {dtype} {shape} dim={dim}: exact", flush=True)


def check_dtype_argument():
    base = make((6,), torch.int32)
    for dtype in (torch.int32, torch.int64):
        reference = torch.cumsum(base, 0, dtype=dtype)
        got = torch.cumsum(base.to(DEVICE), 0, dtype=dtype)
        assert got.dtype == dtype and torch.equal(got.cpu(), reference), (dtype,)
        print(f"cumsum dtype={dtype}: exact", flush=True)


def check_out_variant():
    """The caller writes into a narrowed view of a larger buffer."""
    for dtype in (torch.int32, torch.int64):
        base = make((9,), dtype)
        reference = torch.cumsum(base[:-1], 0, dtype=dtype)
        storage = torch.empty(10, dtype=dtype, device=DEVICE)
        storage.fill_(-7)
        target = storage[1:9]
        torch.cumsum(base[:-1].to(DEVICE), 0, dtype=dtype, out=target)
        assert torch.equal(target.cpu(), reference), (dtype, "out values")
        assert int(storage[0].cpu()) == -7 and int(storage[9].cpu()) == -7, (
            "out wrote outside the view"
        )
        print(f"cumsum out into a narrowed view {dtype}: exact", flush=True)

    # 2-D out along the second dimension, as a batch of start locations.
    base = make((3, 5), torch.int32)
    reference = torch.cumsum(base, 1, dtype=torch.int32)
    target = torch.empty_like(base, device=DEVICE)
    torch.cumsum(base.to(DEVICE), 1, dtype=torch.int32, out=target)
    assert torch.equal(target.cpu(), reference), "2-D out"
    print("cumsum out 2-D dim=1: exact", flush=True)


def check_refusals():
    def refuses(name, call):
        try:
            call()
        except RuntimeError as error:
            print(f"refused {name}: {str(error).splitlines()[0][:90]}", flush=True)
            return
        raise SystemExit(f"{name} was accepted")

    refuses("a float accumulator",
            lambda: torch.cumsum(torch.ones(4, device=DEVICE), 0))
    refuses("a float dtype argument",
            lambda: torch.cumsum(torch.ones(4, dtype=torch.int32, device=DEVICE), 0,
                                 dtype=torch.float32))


def main():
    gaudirt.initialize(hbm_bytes=512 * 1024 * 1024, pinned_bytes=8 * 1024 * 1024)
    check_cases()
    check_dtype_argument()
    check_out_variant()
    check_refusals()
    gaudirt.synchronize()
    print("eager_cumsum: PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
