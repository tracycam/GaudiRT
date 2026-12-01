#!/usr/bin/env python3
"""Device smoke test: fused DSV4 key_source_select + sparse_attn in BucketProgram
and compiler fast-path activation on bound methods with default/keyword args."""

import torch
import gaudirt
from gaudirt.compiler import compile as gaudirt_compile


def test_dsv4_bucket_program_bit_exact():
    dev = torch.device("gaudirt:0")
    torch.manual_seed(42)

    h, q_lora, nh, d = 5120, 1536, 64, 512
    idx_h, idx_d, topk = 32, 128, 512
    seqs, cap, win, max_pos, ratio = 4, 512, 128, 1024, 2

    wkv = (torch.randn(d, h) * 0.02).to(dtype=torch.bfloat16, device=dev)
    wgate = (torch.randn(d, h) * 0.02).to(dtype=torch.bfloat16, device=dev)
    cnorm = torch.ones(d, dtype=torch.bfloat16, device=dev)
    idx_wk = (torch.randn(idx_d, d) * 0.02).to(dtype=torch.bfloat16, device=dev)
    idx_knorm = torch.ones(idx_d, dtype=torch.bfloat16, device=dev)
    idx_wq = (torch.randn(idx_h * idx_d, q_lora) * 0.02).to(dtype=torch.bfloat16, device=dev)
    idx_wproj = (torch.randn(idx_h, h) * 0.02).to(dtype=torch.bfloat16, device=dev)
    rtbl = torch.zeros(max_pos, 128, dtype=torch.float32)
    rtbl[:, 32:64] = 1.0
    rtbl = rtbl.to(device=dev)
    rpairs = torch.zeros(max_pos, 128, dtype=torch.float32)
    rpairs[:, 0:64] = 1.0
    rpairs = rpairs.to(device=dev)
    sink = torch.zeros(nh, dtype=torch.float32, device=dev)

    def make_caches():
        cc = torch.zeros(seqs * cap, d, dtype=torch.bfloat16, device=dev)
        ic = torch.zeros(seqs * cap, idx_d, dtype=torch.bfloat16, device=dev)
        ckv = torch.zeros(seqs, ratio, d, dtype=torch.float32, device=dev)
        csc = torch.full((seqs, ratio, d), float("-inf"), dtype=torch.float32, device=dev)
        wp0 = torch.zeros(seqs * win + int(gaudirt.MAX_BUCKET_ROWS), d, dtype=torch.bfloat16, device=dev)
        wp1 = torch.zeros(seqs * win + int(gaudirt.MAX_BUCKET_ROWS), d, dtype=torch.bfloat16, device=dev)
        return cc, ic, ckv, csc, wp0, wp1

    e_caches = make_caches()
    c_caches = make_caches()
    scale = 1.0 / (d ** 0.5)

    def run_block(x, ql, q0, kv0, q1, kv1, ss, pos, fpos, bmeta, cc, ic, ckv, csc, wp0, wp1):
        o0 = torch.ops.gaudirt.dsv4_sparse_attn(
            q0, kv0, ss, pos, fpos, sink, wp0, None, None, seqs, win, scale
        )
        sel = torch.ops.gaudirt.dsv4_key_source_select(
            x, ql, ss, pos, fpos, bmeta,
            wkv, wgate, cnorm, idx_wk, idx_knorm, idx_wq, idx_wproj,
            rtbl, rpairs, cc, ic, ckv, csc,
            ratio, topk, seqs, cap, 1e-6,
        )
        o1 = torch.ops.gaudirt.dsv4_sparse_attn(
            q1, kv1, ss, pos, fpos, sink, wp1, cc, sel, seqs, win, scale
        )
        sel2 = torch.ops.gaudirt.dsv4_key_source_select(
            x, ql, ss, pos, fpos, bmeta,
            None, None, None, None, None, idx_wq, idx_wproj,
            None, rpairs, None, ic, None, None,
            ratio, topk, seqs, cap, 1e-6,
        )
        return o0, o1, sel, sel2

    compiled = gaudirt_compile(run_block, dynamic_arg_indices=tuple(range(9)))

    for name, t_len, ss_l, pos_l, fpos_l, ib in [
        ("prefill_T13_i64", 13, [0] * 7 + [1] * 6, list(range(7)) + list(range(6)), [0] * 13, 128),
        ("decode_B2_i64", 2, [0, 1], [7, 6], [7, 6], 128),
        ("decode_B2_ib256", 2, [0, 1], [8, 7], [8, 7], 256),
        ("decode_B3_i64", 3, [0, 1, 2], [9, 8, 0], [9, 8, 0], 256),
    ]:
        x = (torch.randn(t_len, h) * 0.1).to(dtype=torch.bfloat16, device=dev)
        ql = (torch.randn(t_len, q_lora) * 0.1).to(dtype=torch.bfloat16, device=dev)
        q0 = (torch.randn(t_len, nh, d) * 0.1).to(dtype=torch.bfloat16, device=dev)
        kv0 = (torch.randn(t_len, d) * 0.1).to(dtype=torch.bfloat16, device=dev)
        q1 = (torch.randn(t_len, nh, d) * 0.1).to(dtype=torch.bfloat16, device=dev)
        kv1 = (torch.randn(t_len, d) * 0.1).to(dtype=torch.bfloat16, device=dev)
        ss = torch.tensor(ss_l, dtype=torch.int64, device=dev)
        pos = torch.tensor(pos_l, dtype=torch.int64, device=dev)
        fpos = torch.tensor(fpos_l, dtype=torch.int64, device=dev)
        bmeta = torch.tensor([ib], dtype=torch.int32, device="cpu")

        eo0, eo1, esel, esel2 = run_block(x, ql, q0, kv0, q1, kv1, ss, pos, fpos, bmeta, *e_caches)
        co0, co1, csel, csel2 = compiled(x, ql, q0, kv0, q1, kv1, ss, pos, fpos, bmeta, *c_caches)
        gaudirt.synchronize()

        assert (eo0.cpu().float() - co0.cpu().float()).abs().max().item() == 0.0, f"{name}: o0 mismatch"
        assert (eo1.cpu().float() - co1.cpu().float()).abs().max().item() == 0.0, f"{name}: o1 mismatch"
        assert (esel.cpu() - csel.cpu()).abs().max().item() == 0, f"{name}: sel mismatch"
        assert (esel2.cpu() - csel2.cpu()).abs().max().item() == 0, f"{name}: sel2 mismatch"
        assert (e_caches[0].cpu().float() - c_caches[0].cpu().float()).abs().max().item() == 0.0, f"{name}: cc mismatch"
        assert (e_caches[1].cpu().float() - c_caches[1].cpu().float()).abs().max().item() == 0.0, f"{name}: ic mismatch"
        print(f"[PASS] {name}: bit-exact (0 diff)", flush=True)


def test_bound_method_defaults_fast_path():
    dev = torch.device("gaudirt:0")

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16, device=dev))

        def forward(self, x, y, opt1=None, opt2=None):
            del opt1, opt2
            return torch.nn.functional.linear(x + y, self.w)

    m = M()
    c = gaudirt_compile(m.forward, dynamic_arg_indices=(0, 1))
    x = torch.randn(4, 128, dtype=torch.bfloat16, device=dev)
    y = torch.randn(4, 128, dtype=torch.bfloat16, device=dev)
    out = c(x, y, opt2=None)
    gaudirt.synchronize()
    ref = m.forward(x, y)
    gaudirt.synchronize()
    assert (out.cpu().float() - ref.cpu().float()).abs().max().item() <= 1e-2
    fast_paths = None
    for name, cell in zip(c.__code__.co_freevars, c.__closure__):
        if name == "fast_paths":
            fast_paths = cell.cell_contents
            break
    assert fast_paths is not None and len(fast_paths) == 1, f"expected 1 fast_path, got {fast_paths}"
    print("[PASS] bound_method_defaults_fast_path", flush=True)


if __name__ == "__main__":
    gaudirt.initialize()
    test_dsv4_bucket_program_bit_exact()
    test_bound_method_defaults_fast_path()
    print("ALL DSV4 BUCKET PROGRAM SMOKE TESTS PASSED", flush=True)
