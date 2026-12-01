#!/usr/bin/env python3
"""The token step's cross-card handoff: gather the expert partial sums between
two graph launches, with no host wait.

Each rank repeats, `iterations` times:

  graph A   partial(:) += (rank + 1) * (iteration + 1)      FP32 [T, 5120]
  gather    all_gather(partial -> gathered)                 FP32 [W, T, 5120]
  graph B   total = rank_sum(gathered, W)                   FP32 [T, 5120], one node
  record    history[iteration] = total, partial := total

`partial` depends on the previous iteration's rank sum, so a gather that were
ordered wrongly would corrupt every later iteration, and each iteration's
history row is compared against the host recurrence afterwards. Values stay
integral, so FP32 sums in rank order are exact and the comparison is bitwise.

Arms, all measured in the same loop:
  no_gather     graph A and the record only (the step without a collective)
  my_gather     the production all_gather (tests/collective_step_module.cpp)
  my_gather_sum my_gather plus the rank-sum graph B (the real step pattern)
  eager_gather  torch.distributed.all_gather_into_tensor plus the rank-sum graph B

Two more shapes, proving the data-parallel step's own collectives, checked every
iteration against a host model and bitwise:
  packet_gather  the MoE packet: `rows` x 2608 raw bytes per rank, all-gathered
                 and compared byte for byte with the sending rank's pattern
  expert_all_to_all  the FP32 partials: W blocks of [T,5120] per rank, block q to
                 rank q, then the received blocks summed in source-rank order by
                 the step's own rank-sum node; a rank's own block carries the
                 previous iteration's sum, so an out-of-order all-to-all corrupts
                 every later iteration
Both also report the interposer's host-synchronisation counters around one
submission (`interposer=absent` when the preload library is not loaded).

Usage: collective_step_gather_smoke.py --world 4 --iterations 200 [--tokens 1,8,64]
"""
import argparse
import os
import socket
import statistics
import time

import numpy as np

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

TOKENS = (1, 8, 64)
WIDTH = 5120


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def median_us(samples):
    return statistics.median(samples) * 1e6


def p99_us(samples):
    return sorted(samples)[min(len(samples) - 1, int(0.99 * len(samples)))] * 1e6


def run_arm(rank, world, tokens, iterations, arm, torch, gaudirt, dist, ct, pg, filler=None,
            zero_rank=-1):
    dev = torch.device(f"gaudirt:{rank}")
    partial = torch.full((tokens, WIDTH), float(rank + 1), dtype=torch.float32, device=dev)
    gathered = torch.empty((world, tokens, WIDTH), dtype=torch.float32, device=dev)
    history = torch.empty((iterations, tokens, WIDTH), dtype=torch.float32, device=dev)
    stream = int(torch.accelerator.current_stream().native_handle)
    gathered_flat = gathered.view(world * tokens, WIDTH)
    host = torch.empty((iterations, tokens, WIDTH), dtype=torch.float32)

    def increment(which_rank, iteration):
        # Bounded but iteration-dependent, so a gather ordered against the wrong
        # iteration changes the result while every value stays an exactly
        # representable integer in FP32 (magnitudes stay below 2^24).
        return float((which_rank + 1) * ((iteration * 7) % 13 + 1))

    scale = 1.0 / world

    def one(iteration, timing=False):
        step = increment(rank, iteration)
        if timing:
            start = time.perf_counter()
        # Graph A depends on the previous rank sum but divides by the rank count,
        # so the recurrence stays linear instead of multiplying by W every step
        # (W is a power of two, so both operations are exact).
        partial.mul_(scale)
        partial.add_(step)
        if rank == zero_rank:
            partial.mul_(0.0)            # this card holds none of the chosen experts
        if arm == "no_gather":
            # The same slot in the loop as the collective: one launched elementwise
            # node producing a fresh tensor, so the baseline differs from the real
            # arm only by the all-gather itself.
            total = partial * 1.0
        else:
            if arm == "eager_gather":
                dist.all_gather_into_tensor(gathered_flat, partial, group=pg)
            else:
                ct.all_gather(partial.data_ptr(), gathered.data_ptr(), tokens * WIDTH, stream)
            total = torch.ops.gaudirt._rank_sum_validated(gathered_flat, world)
        if filler is not None:
            filler()                     # the rest of the step, so the loop is device bound
        # The source of this copy is a fresh tensor, never a buffer a later
        # submission rewrites: an async D2D copy of a source that is rewritten by
        # a following launch on the same stream is not ordered (measured, see the
        # report), so the pattern is avoided here.
        history[iteration].copy_(total)
        partial.copy_(total)
        return time.perf_counter() - start if timing else None

    start_state = torch.full((tokens, WIDTH), float(rank + 1), dtype=torch.float32, device=dev)
    for iteration in range(min(10, iterations)):  # warm-up, on its own state
        one(iteration)
    gaudirt.synchronize()
    partial.copy_(start_state)                   # the recurrence restarts with the measurement
    gaudirt.synchronize()
    samples = []
    for iteration in range(iterations):
        samples.append(one(iteration, timing=True))
    gaudirt.synchronize()
    host.copy_(history.cpu())

    # Exact comparison against a host model of the same arithmetic: FP32
    # elementwise multiply and add in the same order the device applies them, and
    # the ranks summed in rank order. Nothing here is rounded differently, so any
    # reordering, missing rank or stale buffer shows up as a difference.
    model = [np.full((tokens, WIDTH), float(r + 1), dtype=np.float32) for r in range(world)]
    scale32 = np.float32(1.0 / world)
    mismatch = 0
    worst = 0.0
    last_partial = model
    for iteration in range(iterations):
        for r in range(world):
            model[r] *= scale32
            model[r] += np.float32(increment(r, iteration))
            if r == zero_rank:
                model[r] *= np.float32(0.0)
        total = model[0].copy()
        for r in range(1, world):
            total += model[r]                     # rank order
        expected = model[rank] if arm == "no_gather" else total
        row = host[iteration].numpy()
        if not np.array_equal(row, expected):
            mismatch += 1
            worst = max(worst, float(np.abs(row - expected).max()))
        last_partial = [value.copy() for value in model]
        if arm != "no_gather":
            model = [total.copy() for _ in range(world)]
    # Rank ordering inside the gather buffer, on the last iteration's data.
    ordering = 0
    if arm != "no_gather":
        tail = gathered.cpu().numpy()
        for r in range(world):
            if not np.array_equal(tail[r], last_partial[r]):
                ordering += 1
    return {"samples": samples, "mismatch": mismatch, "worst": worst,
            "ordering_slices_wrong": ordering}


# The MoE packet's row: 2304 activation codes + 256 bytes of scales + 6 int32
# ids + 6 FP32 weights (step.cpp packs exactly this).
PACKET_ROW_BYTES = 2304 + 64 * 4 + 6 * 4 + 6 * 4


def sync_counters():
    """The interposer's host-synchronisation counters, or None when it is absent."""
    import ctypes
    names = ("stream_synchronize", "device_synchronize", "event_synchronize", "d2h_copies",
             "stream_queries", "event_queries", "blocking_copies")
    symbols = ("gaudirt_test_stream_synchronize_count", "gaudirt_test_device_synchronize_count",
               "gaudirt_test_event_synchronize_count", "gaudirt_test_d2h_copy_count",
               "gaudirt_test_stream_query_count", "gaudirt_test_event_query_count",
               "gaudirt_test_blocking_copy_count")
    library = ctypes.CDLL(None)
    counts = {}
    for name, symbol in zip(names, symbols):
        try:
            counts[name] = getattr(library, symbol)
        except AttributeError:
            return None
    return counts


def run_packet_arm(rank, world, rows, iterations, torch, gaudirt, ct):
    """The MoE packet all-gather: raw bytes, exact, every iteration."""
    dev = torch.device(f"gaudirt:{rank}")
    local = torch.empty((rows, PACKET_ROW_BYTES), dtype=torch.uint8, device=dev)
    gathered = torch.empty((world, rows, PACKET_ROW_BYTES), dtype=torch.uint8, device=dev)
    history = torch.empty((iterations, world, rows, PACKET_ROW_BYTES), dtype=torch.uint8,
                          device=dev)
    stream = int(torch.accelerator.current_stream().native_handle)
    # Row t carries (rank-dependent seed + t*13) in every byte: a row or rank
    # swap, a short copy or a stale buffer breaks equality immediately.
    row_offsets = (np.arange(rows, dtype=np.uint32) * 13)[:, None]
    host_send = np.empty((rows, PACKET_ROW_BYTES), dtype=np.uint8)
    host = np.empty((iterations, world, rows, PACKET_ROW_BYTES), dtype=np.uint8)
    expected = np.empty((world, rows, PACKET_ROW_BYTES), dtype=np.uint8)

    def pattern(which_rank, iteration):
        seed = (which_rank + 1) * 31 + (iteration * 7) % 251
        np.mod(row_offsets + np.uint32(seed), 256, out=host_send)
        return host_send

    def one(iteration, timing=False):
        local.copy_(torch.from_numpy(pattern(rank, iteration)))
        if timing:
            start = time.perf_counter()
        ct.all_gather_bytes(local.data_ptr(), gathered.data_ptr(),
                            rows * PACKET_ROW_BYTES, stream)
        if iteration < iterations:
            history[iteration].copy_(gathered)
        if timing:
            return time.perf_counter() - start
        return None

    for iteration in range(min(8, iterations)):
        one(iteration)
    gaudirt.synchronize()
    samples = [one(iteration, timing=True) for iteration in range(iterations)]
    gaudirt.synchronize()
    host[:] = history.cpu().numpy()
    mismatch = 0
    for iteration in range(iterations):
        for which_rank in range(world):
            expected[which_rank] = pattern(which_rank, iteration)
        if not np.array_equal(host[iteration], expected):
            mismatch += 1
    counters = sync_counters()
    sync_report = "interposer=absent"
    if counters is not None:
        # Only the collective's own submission: the host-side H2D of the pattern
        # above is the test harness's, not the step's (a step stages its inputs
        # asynchronously from a pinned pool).
        before = {name: function() for name, function in counters.items()}
        ct.all_gather_bytes(local.data_ptr(), gathered.data_ptr(),
                            rows * PACKET_ROW_BYTES, stream)
        after = {name: function() for name, function in counters.items()}
        gaudirt.synchronize()
        sync_report = " ".join(f"{name}={after[name] - before[name]}" for name in counters)
    return {"mismatch": mismatch, "samples": samples, "sync": sync_report}


def run_expert_all_to_all_arm(rank, world, tokens, iterations, torch, gaudirt, ct):
    """The step's expert exchange: all-to-all, then the source-rank-ordered sum.

    Rank r sends block d to rank d; every block is a constant (per source rank,
    destination rank and iteration), and this rank's own block carries the
    previous iteration's sum scaled by 1/W. A rank's received sum therefore
    depends on the whole ring's previous iteration, so a misordered or dropped
    block corrupts every later one. Values stay dyadic (the base is integral and
    the scale is 1/W with W a power of two), so each FP32 addition is exact and
    the comparison is bitwise.
    """
    dev = torch.device(f"gaudirt:{rank}")
    send = torch.empty((world, tokens, WIDTH), dtype=torch.float32, device=dev)
    recv = torch.empty((world, tokens, WIDTH), dtype=torch.float32, device=dev)
    carried = torch.empty(tokens * WIDTH, dtype=torch.float32, device=dev)
    history = torch.empty((iterations, tokens, WIDTH), dtype=torch.float32, device=dev)
    stream = int(torch.accelerator.current_stream().native_handle)
    scale = 1.0 / world

    def base(source_rank, destination_rank, iteration):
        # Integral, bounded, iteration- and both-ranks-dependent; below 2^24.
        return float((source_rank + 1) * 1000 + (destination_rank + 1) * 10 +
                     (iteration * 7) % 13 + 1)

    def one(iteration, timing=False):
        for destination in range(world):
            send[destination].fill_(base(rank, destination, iteration))
        send[rank].view(-1).add_(carried)
        if timing:
            start = time.perf_counter()
        ct.all_to_all_bytes(send.data_ptr(), recv.data_ptr(), tokens * WIDTH * 4, stream)
        # The first node of the step's next graph: W blocks, source-rank order.
        total = torch.ops.gaudirt._rank_sum_validated(recv.view(world * tokens, WIDTH), world)
        if iteration < iterations:
            history[iteration].copy_(total)
        # The next iteration's carried value is this rank's own block only.
        carried.copy_(total.view(-1).mul_(scale))
        return time.perf_counter() - start if timing else None

    carried.fill_(float(rank + 1))
    for iteration in range(min(8, iterations)):
        one(iteration)
    gaudirt.synchronize()
    # The measurement is its own recurrence: it starts where the model does.
    carried.fill_(float(rank + 1))
    gaudirt.synchronize()
    samples = [one(iteration, timing=True) for iteration in range(iterations)]
    gaudirt.synchronize()
    host = np.empty((iterations, tokens, WIDTH), dtype=np.float32)
    host[:] = history.cpu().numpy()
    mismatch = 0
    worst = 0.0
    scale32 = np.float32(scale)
    carried_model = [np.float32(r + 1) for r in range(world)]
    for iteration in range(iterations):
        totals = []
        for receiver in range(world):
            total = np.float32(0.0)
            for source in range(world):          # ascending source rank
                term = np.float32(base(source, receiver, iteration))
                if source == receiver:
                    term = np.float32(term + carried_model[source])
                total = np.float32(total + term)
            totals.append(total)
        expected = np.full((tokens, WIDTH), totals[rank], dtype=np.float32)
        if not np.array_equal(host[iteration], expected):
            mismatch += 1
            worst = max(worst, float(np.abs(host[iteration] - expected).max()))
        carried_model = [np.float32(value * scale32) for value in totals]
    counters = sync_counters()
    sync_report = "interposer=absent"
    if counters is not None:
        before = {name: function() for name, function in counters.items()}
        ct.all_to_all_bytes(send.data_ptr(), recv.data_ptr(), tokens * WIDTH * 4, stream)
        after = {name: function() for name, function in counters.items()}
        gaudirt.synchronize()
        sync_report = " ".join(f"{name}={after[name] - before[name]}" for name in counters)
    return {"mismatch": mismatch, "worst": worst, "samples": samples, "sync": sync_report}


def worker(rank, world, port, iterations, tokens_list, uid_path, fill_ops, passes, zero_rank):
    import gaudirt
    import torch
    import torch.distributed as dist

    import _gaudirt_collective_test as ct

    gaudirt.configure_default_runtime(hbm_bytes=4096 * 1024**2, pinned_bytes=16 * 1024**2)
    gaudirt.set_device(rank)
    # The extension acquires the card on the first tensor operation. HCCL only
    # initialises its device view after that acquire, so a communicator created
    # before it fails with hcclInternalError "'hccl_device().initialized' failed".
    warm = torch.zeros(8, device=f"gaudirt:{rank}")
    del warm
    dist.init_process_group(backend="gaudirt", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=world)
    pg = dist.group.WORLD
    uid_size = ct.unique_id_size()
    uid = None
    if rank == 0:
        uid = ct.unique_id()
        with open(uid_path, "wb") as handle:
            handle.write(uid)
    else:
        deadline = time.time() + 60
        while time.time() < deadline:
            if os.path.exists(uid_path) and os.path.getsize(uid_path) == uid_size:
                break
            time.sleep(0.05)
        with open(uid_path, "rb") as handle:
            uid = handle.read()
    if uid is None or len(uid) != uid_size:
        raise RuntimeError("unique id exchange failed")
    ct.init(uid, rank, world)
    failures = []
    filler = None
    if fill_ops:
        # A device-bound stand-in for the rest of the step: fill_ops nodes of
        # ~0.41 ms each, submitted in both arms so the collective's serialised
        # cost is not hidden by host submission time.
        big = torch.ones((2048, WIDTH), dtype=torch.bfloat16, device=f"gaudirt:{rank}")
        def filler_ops():
            for _ in range(fill_ops):
                big.add_(0.5)            # 20 MB read+write, in place, no allocation
        filler = filler_ops
    try:
        for tokens in tokens_list:
            # The floor: the cost of submitting and running one trivial node.
            dev = torch.device(f"gaudirt:{rank}")
            scratch = torch.zeros((tokens, WIDTH), dtype=torch.float32, device=dev)
            for _ in range(10):
                scratch.add_(0.0)
            gaudirt.synchronize()
            start = time.perf_counter()
            for _ in range(iterations):
                scratch.add_(0.0)
            gaudirt.synchronize()
            floor = (time.perf_counter() - start) / iterations

            # Several passes, each with the arms rotated by one, and every pass
            # reduced to its own median: the host is shared with a long CPU job,
            # so drift has to hit every arm equally instead of the last one only.
            order = ["no_gather", "my_gather", "my_gather_sum", "eager_gather"]
            per_pass = {arm: [] for arm in order}
            for step_index in range(passes):
                rotated = order[step_index % len(order):] + order[:step_index % len(order)]
                for arm in rotated:
                    outcome = run_arm(rank, world, tokens, iterations, arm, torch, gaudirt,
                                      dist, ct, pg, filler, zero_rank)
                    if outcome["mismatch"]:
                        failures.append(f"W={world} T={tokens} {arm}: {outcome['mismatch']} "
                                        f"iterations differ from the host model, worst "
                                        f"{outcome['worst']}")
                    if outcome["ordering_slices_wrong"]:
                        failures.append(f"W={world} T={tokens} {arm}: "
                                        f"{outcome['ordering_slices_wrong']} rank slices out of order")
                    per_pass[arm].append((statistics.median(outcome["samples"]),
                                          p99_us(outcome["samples"])))
            baseline = statistics.median([value for value, _ in per_pass["no_gather"]])
            for arm in order:
                values = sorted(value for value, _ in per_pass[arm])
                value = statistics.median(values)
                print(f"rank {rank} W={world} T={tokens:3d} {arm:14s} "
                      f"per_iteration_us={value * 1e6:8.2f} "
                      f"over_baseline_us={(value - baseline) * 1e6:8.2f} "
                      f"pass_spread_us={(values[-1] - values[0]) * 1e6:7.2f} "
                      f"p99={max(p for _, p in per_pass[arm]):8.2f} "
                      f"floor_us={floor * 1e6:6.2f}", flush=True)
        # Submission cost of one gather on its own, device queue kept busy.
        dev = torch.device(f"gaudirt:{rank}")
        partial = torch.zeros((1, WIDTH), dtype=torch.float32, device=dev)
        gathered = torch.empty((world, 1, WIDTH), dtype=torch.float32, device=dev)
        stream = int(torch.accelerator.current_stream().native_handle)
        for _ in range(10):
            ct.all_gather(partial.data_ptr(), gathered.data_ptr(), WIDTH, stream)
        gaudirt.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):
            ct.all_gather(partial.data_ptr(), gathered.data_ptr(), WIDTH, stream)
        gaudirt.synchronize()
        print(f"rank {rank} W={world} gather_call_submit_us="
              f"{(time.perf_counter() - start) / iterations * 1e6:6.2f}", flush=True)

        # The data-parallel step's two exchanges, checked every iteration.
        for tokens in tokens_list:
            outcome = run_packet_arm(rank, world, tokens, min(iterations, 64), torch, gaudirt, ct)
            print(f"rank {rank} W={world} T={tokens:3d} packet_gather "
                  f"per_iteration_us={statistics.median(outcome['samples']) * 1e6:8.2f} "
                  f"bytes={tokens * PACKET_ROW_BYTES * world} "
                  f"mismatched_iterations={outcome['mismatch']} sync[{outcome['sync']}]",
                  flush=True)
            if outcome["mismatch"]:
                failures.append(f"W={world} T={tokens} packet_gather: "
                                f"{outcome['mismatch']} iterations differ from the sent bytes")
            outcome = run_expert_all_to_all_arm(rank, world, tokens, iterations, torch, gaudirt, ct)
            print(f"rank {rank} W={world} T={tokens:3d} expert_all_to_all "
                  f"per_iteration_us={statistics.median(outcome['samples']) * 1e6:8.2f} "
                  f"mismatched_iterations={outcome['mismatch']} worst={outcome['worst']:.3f} "
                  f"sync[{outcome['sync']}]", flush=True)
            if outcome["mismatch"]:
                failures.append(f"W={world} T={tokens} expert_all_to_all: "
                                f"{outcome['mismatch']} iterations differ, worst "
                                f"{outcome['worst']}")
    finally:
        ct.destroy()
    if rank == 0:
        os.unlink(uid_path)
    gaudirt.synchronize()
    if dist.is_initialized():
        dist.destroy_process_group()
    if failures:
        raise RuntimeError("; ".join(failures))
    # shutdown() refuses to run while device tensors are alive.
    try:
        del scratch
    except NameError:
        pass
    try:
        del big, weight
    except NameError:
        pass
    try:
        del partial, gathered
    except NameError:
        pass
    gaudirt.shutdown()
    if rank == 0:
        print(f"collective_step_gather W={world} iterations={iterations} "
              f"tokens={list(tokens_list)} PASSED (exact per iteration, rank order checked)",
              flush=True)


def main():
    import torch.multiprocessing as mp

    parser = argparse.ArgumentParser()
    parser.add_argument("--world", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--tokens", default="1,8,64")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--zero-rank", type=int, default=-1,
                        help="this rank contributes an all-zero partial sum every iteration")
    parser.add_argument("--fill", type=int, default=0,
                        help="device-bound filler nodes per iteration (0.41 ms each)")
    args = parser.parse_args()
    tokens_list = [int(value) for value in args.tokens.split(",")]
    port = free_port()
    uid_path = f"/tmp/gaudirt_collective_uid_{port}"
    mp.spawn(worker, args=(args.world, port, args.iterations, tokens_list, uid_path,
                           args.fill, args.passes, args.zero_rank),
             nprocs=args.world, join=True)


if __name__ == "__main__":
    main()
