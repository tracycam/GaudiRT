import argparse
import os
import socket
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.multiprocessing as mp
import torch.nn.functional as F

import gaudirt
from gaudirt import compiler
from gaudi_kernels.fp8_codec import reencode_e4m3fn_half


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def quantize_block_fp8(w: torch.Tensor):
    *prefix, n, k = w.shape
    bn = (n + 127) // 128
    bk = (k + 127) // 128
    w_pad = F.pad(w.float(), (0, bk * 128 - k, 0, bn * 128 - n))
    blocks = w_pad.reshape(*prefix, bn, 128, bk, 128)
    amax = blocks.abs().amax(dim=(-3, -1))
    scales = torch.clamp(amax / 448.0, min=1e-12).to(torch.float32)
    scale_exp = scales.unsqueeze(-2).unsqueeze(-1).expand_as(blocks)
    scaled = torch.clamp(blocks / scale_exp, min=-448.0, max=448.0).reshape(*prefix, bn * 128, bk * 128)
    return scaled[..., :n, :k].to(torch.float8_e4m3fn).contiguous(), scales.contiguous()


E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def quantize_mxfp4(w: torch.Tensor):
    prefix = w.shape[:-1]
    k = w.shape[-1]
    groups = w.reshape(*prefix, k // 32, 32).float()
    amax = groups.abs().amax(dim=-1)
    needed = torch.clamp(amax / 6.0, min=2.0 ** -127)
    exp = torch.clamp(torch.ceil(torch.log2(needed)).to(torch.int32) + 127, min=0, max=254)
    scale_u8 = exp.to(torch.uint8)
    scale_f32 = torch.where(
        exp == 0,
        torch.full_like(exp, 2.0 ** -127, dtype=torch.float32),
        torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp - 127),
    ).unsqueeze(-1)
    norm = torch.clamp(groups / scale_f32, min=-6.0, max=6.0)
    pos_vals = E2M1_TABLE[:8].view(*([1] * norm.ndim), 8)
    mag_idx = torch.argmin((norm.abs().unsqueeze(-1) - pos_vals).abs(), dim=-1).to(torch.uint8)
    sign_bit = (norm < 0).to(torch.uint8) * 8
    nibble = (sign_bit | mag_idx).reshape(*prefix, k // 2, 2)
    packed = (nibble[..., 0] & 0x0F) | ((nibble[..., 1] & 0x0F) << 4)
    return packed.contiguous(), scale_u8.contiguous()


class CompiledAllToAllUniform(torch.nn.Module):
    def __init__(self, group_name: str):
        super().__init__()
        self.group_name = group_name

    def forward(self, x):
        return funcol.wait_tensor(funcol.all_to_all_single(x, None, None, self.group_name))


class CompiledEPFusedMoE(torch.nn.Module):
    def __init__(self, w13_w, w2_w, w13_s, w2_s, quant_mode: int,
                 ep_rank: int, ep_size: int, top_k: int, group_name: str):
        super().__init__()
        self.register_buffer("w13_w", w13_w)
        self.register_buffer("w2_w", w2_w)
        if w13_s is not None:
            self.register_buffer("w13_s", w13_s)
            self.register_buffer("w2_s", w2_s)
        else:
            self.w13_s = None
            self.w2_s = None
        self.quant_mode = quant_mode
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.top_k = top_k
        self.group_name = group_name

    def forward(self, hidden_states, router_logits):
        topk_w, topk_ids = torch.ops.gaudirt._moe_router_topk_validated(
            router_logits, None, self.top_k, 0, True, 1.0
        )
        local_out = torch.ops.gaudirt._fused_moe_validated(
            hidden_states, self.w13_w, self.w2_w, topk_w, topk_ids,
            self.w13_s, self.w2_s, self.quant_mode, 0, self.ep_rank, self.ep_size
        )
        return funcol.wait_tensor(funcol.all_reduce(local_out, "sum", self.group_name))


def _worker(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    gaudirt.set_device(rank)
    gaudirt.initialize(hbm_bytes=512 * 1024**2)
    dist.init_process_group(backend="gaudirt", rank=rank, world_size=world_size)
    pg = dist.group.WORLD
    dev = torch.device(f"gaudirt:{rank}")

    try:
        # 1. Eager variable-split dist.all_to_all_single (including 0-row split and odd row counts).
        dim = 64
        in_splits = [0 if (rank == 0 and dst == 1) else ((rank + 1) * 3 + dst * 5) for dst in range(world_size)]
        out_splits = [0 if (src == 0 and rank == 1) else ((src + 1) * 3 + rank * 5) for src in range(world_size)]

        send_chunks = []
        for dst in range(world_size):
            rows = in_splits[dst]
            val = float(rank * 100 + dst + 1)
            send_chunks.append(torch.full((rows, dim), val, dtype=torch.bfloat16))
        send_cpu = torch.cat(send_chunks, dim=0) if sum(in_splits) > 0 else torch.empty((0, dim), dtype=torch.bfloat16)

        exp_chunks = []
        for src in range(world_size):
            rows = out_splits[src]
            val = float(src * 100 + rank + 1)
            exp_chunks.append(torch.full((rows, dim), val, dtype=torch.bfloat16))
        exp_cpu = torch.cat(exp_chunks, dim=0)

        send_dev = send_cpu.to(dev)
        recv_dev = torch.empty((sum(out_splits), dim), dtype=torch.bfloat16, device=dev)
        dist.all_to_all_single(recv_dev, send_dev, output_split_sizes=out_splits,
                               input_split_sizes=in_splits, group=pg)
        gaudirt.synchronize()
        assert torch.equal(recv_dev.cpu(), exp_cpu), (
            f"rank {rank} eager variable all_to_all mismatch"
        )
        if rank == 0:
            print(f"[PASS] EP={world_size} eager variable-split all_to_all_single")

        # 2. Compiled uniform-split funcol.all_to_all_single.
        chunk_rows = 7
        send_u_cpu = torch.cat([
            torch.full((chunk_rows, dim), float(rank * 50 + dst + 0.5), dtype=torch.bfloat16)
            for dst in range(world_size)
        ], dim=0)
        exp_u_cpu = torch.cat([
            torch.full((chunk_rows, dim), float(src * 50 + rank + 0.5), dtype=torch.bfloat16)
            for src in range(world_size)
        ], dim=0)
        a2a_mod = compiler.compile(CompiledAllToAllUniform(pg.group_name), dynamic_arg_indices=(0,))
        recv_u = a2a_mod(send_u_cpu.to(dev))
        gaudirt.synchronize()
        assert torch.equal(recv_u.cpu(), exp_u_cpu), f"rank {rank} compiled all_to_all mismatch"
        if rank == 0:
            print(f"[PASS] EP={world_size} compiled funcol.all_to_all_single")

        # 3. Compiled FX EP MoE across BF16 (0), Block-FP8 (1), MXFP4 (2) vs global EP=1 on same device.
        global_e = 16
        local_e = global_e // world_size
        hidden = 256
        inter = 128
        top_k = 4
        gen = torch.Generator(device="cpu").manual_seed(4242)

        for qm, max_lim, cos_lim in ((0, 1.6e-2, 0.999), (1, 3.5e-2, 0.999), (2, 6.5e-2, 0.995)):
            w13_f32 = (torch.randn(global_e, 2 * inter, hidden, generator=gen) / (hidden ** 0.5) * 0.6).contiguous()
            w2_f32 = (torch.randn(global_e, hidden, inter, generator=gen) / (inter ** 0.5) * 0.6).contiguous()

            if qm == 0:
                w13_g = w13_f32.to(torch.bfloat16).transpose(1, 2).contiguous()
                w2_g = w2_f32.to(torch.bfloat16).transpose(1, 2).contiguous()
                s13_g, s2_g = None, None
            elif qm == 1:
                q13, s13 = quantize_block_fp8(w13_f32)
                q2, s2 = quantize_block_fp8(w2_f32)
                w13_g, s13_g, _ = reencode_e4m3fn_half(q13, s13)
                w2_g, s2_g, _ = reencode_e4m3fn_half(q2, s2)
                w13_g = w13_g.transpose(1, 2).contiguous()
                w2_g = w2_g.transpose(1, 2).contiguous()
                s13_g = s13_g.transpose(1, 2).contiguous()
                s2_g = s2_g.transpose(1, 2).contiguous()
            else:
                w13_g, s13_g = quantize_mxfp4(w13_f32)
                w2_g, s2_g = quantize_mxfp4(w2_f32)
                w13_g = w13_g.transpose(1, 2).contiguous()
                w2_g = w2_g.transpose(1, 2).contiguous()
                s13_g = s13_g.transpose(1, 2).contiguous()
                s2_g = s2_g.transpose(1, 2).contiguous()

            sl = slice(rank * local_e, (rank + 1) * local_e)
            w13_loc = w13_g[sl].contiguous().to(dev)
            w2_loc = w2_g[sl].contiguous().to(dev)
            s13_loc = s13_g[sl].contiguous().to(dev) if s13_g is not None else None
            s2_loc = s2_g[sl].contiguous().to(dev) if s2_g is not None else None

            ep_mod = compiler.compile(
                CompiledEPFusedMoE(w13_loc, w2_loc, s13_loc, s2_loc, qm, rank, world_size, top_k, pg.group_name).to(dev),
                dynamic_arg_indices=(0, 1),
            )

            # Warm bucket 16 (T=15).
            tw_x = (torch.randn(15, hidden, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
            tw_l = (torch.randn(15, global_e, generator=gen) * 1.5).to(torch.bfloat16).to(dev)
            _ = ep_mod(tw_x, tw_l)
            gaudirt.synchronize()
            ep_sched = [it[0] for it in ep_mod._gaudirt_last_execution.runner.schedule_summary()]
            assert "fused_moe" not in ep_sched and ep_sched[0] == "program", (
                f"Expected Router + FusedMoE fused into BucketProgram, got {ep_sched}"
            )

            miss0 = gaudirt.recipe_cache_stats()[1]
            for t in (9, 13):
                # Identical inputs on every rank (mirrors replicated hidden_states before all-reduce).
                g_t = torch.Generator(device="cpu").manual_seed(8000 + qm * 100 + t)
                x_cpu = (torch.randn(t, hidden, generator=g_t) * 0.5).to(torch.bfloat16)
                l_cpu = (torch.randn(t, global_e, generator=g_t) * 1.5).to(torch.bfloat16)

                ep_out = ep_mod(x_cpu.to(dev), l_cpu.to(dev))
                gaudirt.synchronize()

                # Rank 0 also compares against single-device global EP=1 hardware execution.
                if rank == 0:
                    w13_d = w13_g.to(dev)
                    w2_d = w2_g.to(dev)
                    s13_d = s13_g.to(dev) if s13_g is not None else None
                    s2_d = s2_g.to(dev) if s2_g is not None else None
                    tw_ref, tid_ref = torch.ops.gaudirt._moe_router_topk_validated(
                        l_cpu.to(dev), None, top_k, 0, True, 1.0
                    )
                    ep1_out = torch.ops.gaudirt._fused_moe_validated(
                        x_cpu.to(dev), w13_d, w2_d, tw_ref, tid_ref, s13_d, s2_d, qm, 0, 0, 1
                    )
                    gaudirt.synchronize()
                    diff = (ep_out.cpu().float() - ep1_out.cpu().float()).abs().max().item()
                    cos = F.cosine_similarity(
                        ep_out.cpu().float().reshape(1, -1),
                        ep1_out.cpu().float().reshape(1, -1),
                    ).item()
                    assert diff <= max_lim and cos >= cos_lim, (
                        f"EP={world_size} vs EP=1 qm={qm} T={t} parity fail: max_abs={diff} cos={cos}"
                    )
            miss1 = gaudirt.recipe_cache_stats()[1]
            assert miss1 == miss0, f"rank {rank} EP={world_size} qm={qm} warm recompile: {miss0}->{miss1}"
            if rank == 0:
                print(f"[PASS] EP={world_size} compiled MoE qm={qm} vs EP=1 + zero_warm_recompiles ({miss0}->{miss1})")

        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep", type=int, default=4, choices=(2, 4))
    args = parser.parse_args()
    port = find_free_port()
    mp.spawn(_worker, args=(args.ep, port), nprocs=args.ep, join=True)
    print(f"ALL moe_ep{args.ep}_alltoall_smoke checks PASSED")


if __name__ == "__main__":
    main()
