"""EP AllToAll collective verification: uniform, variable-split, [0, H] empty rows, odd bytes."""

import argparse
import os

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import socket


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _make_pattern(shape, dtype, seed: int):
    import torch

    gen = torch.Generator(device="cpu").manual_seed(seed)
    if dtype in (torch.bfloat16, torch.float32, torch.float16):
        return torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    if dtype == torch.float8_e4m3fn:
        vals = torch.randn(shape, generator=gen, dtype=torch.float32).clamp(-10.0, 10.0)
        return vals.to(torch.float8_e4m3fn)
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
    if dtype == torch.int32:
        return torch.randint(-10000, 10000, shape, generator=gen, dtype=torch.int32)
    raise ValueError(f"Unsupported dtype {dtype}")


def _assert_bit_equal(actual_cpu, expected_cpu, msg: str) -> None:
    import torch

    assert actual_cpu.shape == expected_cpu.shape, f"{msg}: shape {actual_cpu.shape} != {expected_cpu.shape}"
    assert actual_cpu.dtype == expected_cpu.dtype, f"{msg}: dtype {actual_cpu.dtype} != {expected_cpu.dtype}"
    assert torch.equal(actual_cpu.contiguous().view(torch.uint8), expected_cpu.contiguous().view(torch.uint8)), msg


def _run_checks(rank: int, world_size: int, gaudirt, torch, dist) -> None:
    pg = dist.group.WORLD
    dev = torch.device(f"gaudirt:{rank}")

    # 1. Uniform all_to_all_single across dtypes, including odd-per-rank uint8 byte count (H=3).
    for dtype, shape in (
        (torch.bfloat16, (world_size * 4, 64)),
        (torch.float32, (world_size * 3, 32)),
        (torch.uint8, (world_size * 2, 16)),
        (torch.uint8, (world_size, 2)),
        (torch.uint8, (world_size, 3)),
        (torch.float8_e4m3fn, (world_size * 2, 32)),
    ):
        all_inputs = [_make_pattern(shape, dtype, 1000 + r * 17 + shape[1]) for r in range(world_size)]
        per_rank_rows = shape[0] // world_size
        expected = torch.cat(
            [all_inputs[src][rank * per_rank_rows : (rank + 1) * per_rank_rows] for src in range(world_size)],
            dim=0,
        )
        inp = all_inputs[rank].to(dev)
        out = torch.empty_like(inp)
        dist.all_to_all_single(out, inp, group=pg)
        _assert_bit_equal(out.cpu(), expected, f"uniform all_to_all_single failed dtype={dtype} shape={shape}")

    # 2. Variable-split all_to_all_single including empty [0, H] send/recv buffers and odd byte rows.
    # Split matrix split[src][dst] = number of rows src sends to dst.
    matrices = [
        # Case A: rank 0 sends 0 rows to everyone ([0, H] input buffer), while receiving rows from others.
        [[0] * world_size if src == 0 else [src + dst + 1 for dst in range(world_size)] for src in range(world_size)],
        # Case B: rank 0 receives 0 rows from everyone ([0, H] output buffer), while sending rows to others.
        [[0 if dst == 0 else (src + dst + 1) for dst in range(world_size)] for src in range(world_size)],
        # Case C: sparse MoE uneven matrix with zeros scattered across ranks.
        [[((src * 3 + dst) % 2) * (src + dst + 1) for dst in range(world_size)] for src in range(world_size)],
    ]
    for case_idx, split_mat in enumerate(matrices):
        for dtype, hidden in (
            (torch.bfloat16, 128),
            (torch.float32, 64),
            (torch.int32, 3),
            (torch.uint8, 5),
            (torch.float8_e4m3fn, 7),
        ):
            rank_inputs = [
                _make_pattern((sum(split_mat[r]), hidden), dtype, 5000 + case_idx * 100 + r * 13 + hidden)
                for r in range(world_size)
            ]
            in_splits = split_mat[rank]
            out_splits = [split_mat[src][rank] for src in range(world_size)]

            expected_chunks = []
            for src in range(world_size):
                start = sum(split_mat[src][:rank])
                end = start + split_mat[src][rank]
                expected_chunks.append(rank_inputs[src][start:end])
            expected = torch.cat(expected_chunks, dim=0)

            inp = rank_inputs[rank].to(dev)
            out = torch.empty((sum(out_splits), hidden), dtype=dtype, device=dev)
            dist.all_to_all_single(out, inp, out_splits, in_splits, group=pg)
            _assert_bit_equal(
                out.cpu(),
                expected,
                f"variable all_to_all_single failed case={case_idx} dtype={dtype} H={hidden} rank={rank}",
            )

    # 3. dist.all_to_all list API with mixed zero-length and odd-byte tensors.
    in_mat = [
        [0 if (src + dst) % 2 == 0 else (src + 1) * (dst + 3) for dst in range(world_size)]
        for src in range(world_size)
    ]
    all_rank_lists = [
        [_make_pattern((in_mat[r][dst],), torch.uint8, 9000 + r * 31 + dst) for dst in range(world_size)]
        for r in range(world_size)
    ]
    in_list = [t.to(dev) for t in all_rank_lists[rank]]
    out_list = [torch.empty((in_mat[src][rank],), dtype=torch.uint8, device=dev) for src in range(world_size)]
    dist.all_to_all(out_list, in_list, group=pg)
    for src in range(world_size):
        _assert_bit_equal(
            out_list[src].cpu(),
            all_rank_lists[src][rank],
            f"all_to_all list failed src={src} dst={rank}",
        )

    gaudirt.synchronize()


def _worker(rank: int, world_size: int, port: int) -> None:
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    import gaudirt
    import torch
    import torch.distributed as dist

    assert "/phase6-moe-deltanet/" in os.path.realpath(gaudirt.__file__), (
        f"unexpected gaudirt module path: {gaudirt.__file__}"
    )

    assert gaudirt.device_count() >= world_size, (
        f"expected >= {world_size} visible devices, got {gaudirt.device_count()}"
    )
    gaudirt.configure_default_runtime(hbm_bytes=2 * 1024**3)
    gaudirt.set_device(rank)

    dist.init_process_group(
        backend="gaudirt",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    err = None
    try:
        _run_checks(rank, world_size, gaudirt, torch, dist)
    except BaseException as exc:
        err = exc
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    if err is not None:
        raise err
    gaudirt.shutdown()
    if rank == 0:
        print(f"ep_alltoall_smoke PASSED (world_size={world_size})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=2)
    args = parser.parse_args()
    import torch.multiprocessing as mp

    port = _free_port()
    mp.spawn(_worker, args=(args.world_size, port), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
