"""Device parity, FX compilation, and performance smoke test for gaudirt block_sparse_sdpa."""

from __future__ import annotations

import math
import os
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import torch
import torch.nn.functional as F

import gaudirt
from gaudirt.compiler import compile as gaudirt_compile
from gaudirt.sparse_attn import (
    LearnedPredictorRouter,
    PooledKVTopKRouter,
    RadialBlockMask,
    block_sparse_sdpa,
    block_topk,
)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    return float(((af - bf).norm() / bf.norm().clamp_min(1e-8)).item())


def ref_block_sparse_sdpa_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact FP32 CPU reference for block-sparse SDPA."""
    qf = q.float().cpu()
    kf = k.float().cpu()
    vf = v.float().cpu()
    idx = block_indices.long().cpu()
    if idx.ndim == 2:
        idx = idx.unsqueeze(0).unsqueeze(0)
    elif idx.ndim == 3:
        idx = idx.unsqueeze(0)

    b, h_q, l_q, d_qk = qf.shape
    _, h_kv, l_kv, d_v = vf.shape
    group = h_q // h_kv
    idx = idx.expand(b, h_q, idx.shape[2], idx.shape[3])

    n_q = (l_q + block_size - 1) // block_size
    n_kv = (l_kv + block_size - 1) // block_size
    pad_kv = n_kv * block_size - l_kv
    if pad_kv > 0:
        kf = F.pad(kf, (0, 0, 0, pad_kv))
        vf = F.pad(vf, (0, 0, 0, pad_kv))
    s = (1.0 / math.sqrt(d_qk)) if scale is None else float(scale)

    out = torch.empty((b, h_q, l_q, d_v), dtype=torch.float32)
    for bi in range(b):
        for hi in range(h_q):
            hkv = hi // group
            for qb in range(n_q):
                q0 = qb * block_size
                q1 = min(l_q, q0 + block_size)
                q_blk = qf[bi, hi, q0:q1]  # [ql, D_qk]
                sel = idx[bi, hi, qb]  # [K_sel]
                k_parts = []
                v_parts = []
                m_parts = []
                for kb in sel.tolist():
                    k0 = kb * block_size
                    k1 = k0 + block_size
                    k_parts.append(kf[bi, hkv, k0:k1])
                    v_parts.append(vf[bi, hkv, k0:k1])
                    m = torch.zeros((block_size,), dtype=torch.float32)
                    if kb == n_kv - 1 and pad_kv > 0:
                        m[block_size - pad_kv :] = float("-inf")
                    m_parts.append(m)
                k_cat = torch.cat(k_parts, dim=0)
                v_cat = torch.cat(v_parts, dim=0)
                m_cat = torch.cat(m_parts, dim=0)
                logits = (q_blk @ k_cat.T) * s + m_cat.unsqueeze(0)
                probs = torch.softmax(logits, dim=-1)
                out[bi, hi, q0:q1] = probs @ v_cat
    return out


def make_unique_block_indices(b_idx: int, h_idx: int, n_q: int, n_kv: int, k_sel: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(b_idx * h_idx * n_q):
        perm = torch.randperm(n_kv, generator=g)[:k_sel].sort().values
        rows.append(perm)
    return torch.stack(rows, dim=0).to(torch.int32).view(b_idx, h_idx, n_q, k_sel)


def test_parity_cases(dev: torch.device) -> None:
    print("[1/5] Parity tests (aligned, unaligned tail mask, BS=256, GQA, B=2, BF16 & FP8)...")
    cases = [
        # (name, B, H_q, H_kv, L_q, L_kv, D_qk, D_v, BS, B_idx, H_idx, K_sel, use_fp8, min_cos)
        ("aligned_bf16", 1, 4, 4, 512, 512, 128, 128, 128, 1, 1, 2, False, 0.9999),
        ("aligned_fp8", 1, 4, 4, 512, 512, 128, 128, 128, 1, 1, 2, True, 0.9950),
        ("unaligned_tail_bf16", 1, 4, 4, 300, 300, 128, 128, 128, 1, 4, 2, False, 0.9999),
        ("unaligned_tail_fp8", 1, 4, 4, 300, 300, 128, 128, 128, 1, 4, 2, True, 0.9950),
        ("bs256_bf16", 1, 4, 4, 1024, 1024, 128, 128, 256, 1, 1, 2, False, 0.9999),
        ("bs256_fp8", 1, 4, 4, 1024, 1024, 128, 128, 256, 1, 1, 2, True, 0.9950),
        ("gqa_b2_perhead_fp8", 2, 8, 2, 310, 400, 128, 128, 128, 2, 8, 2, True, 0.9950),
        ("gqa_b2_bcast_bf16", 2, 8, 2, 310, 400, 128, 128, 128, 1, 1, 2, False, 0.9999),
        ("single_head_fp8", 1, 1, 1, 256, 256, 64, 64, 128, 1, 1, 1, True, 0.9950),
    ]
    for i, (name, b, hq, hkv, lq, lkv, dqk, dv, bs, bi, hi, ksel, use_fp8, min_cos) in enumerate(cases):
        torch.manual_seed(100 + i)
        q_cpu = torch.randn(b, hq, lq, dqk, dtype=torch.bfloat16) * 0.5
        k_cpu = torch.randn(b, hkv, lkv, dqk, dtype=torch.bfloat16) * 0.5
        v_cpu = torch.randn(b, hkv, lkv, dv, dtype=torch.bfloat16) * 0.5
        n_q = (lq + bs - 1) // bs
        n_kv = (lkv + bs - 1) // bs
        idx_cpu = make_unique_block_indices(bi, hi, n_q, n_kv, ksel, seed=200 + i)
        # Force last block inclusion on unaligned tests to guarantee tail-mask path is exercised!
        if lkv % bs != 0:
            idx_cpu[..., -1] = n_kv - 1

        ref = ref_block_sparse_sdpa_cpu(q_cpu, k_cpu, v_cpu, idx_cpu, bs)
        out = block_sparse_sdpa(
            q_cpu.to(dev), k_cpu.to(dev), v_cpu.to(dev), idx_cpu.to(dev),
            block_size=bs, use_fp8=use_fp8,
        ).cpu()
        assert torch.isfinite(out).all(), f"{name}: non-finite values detected!"
        cos = cosine_sim(out, ref)
        rl2 = rel_l2(out, ref)
        print(f"  {name:22s}: cos={cos:.6f} rel_l2={rl2:.4e} (threshold cos>={min_cos})")
        assert cos >= min_cos, f"{name}: cos={cos:.6f} < {min_cos}"


def test_block_topk(dev: torch.device) -> None:
    print("[2/5] Testing on-device block_topk...")
    torch.manual_seed(42)
    scores_cpu = torch.randn(14, 117, 117, dtype=torch.bfloat16)
    # Add distinct per-column ramp so ties are impossible in BF16.
    scores_cpu = scores_cpu + torch.linspace(-2.0, 2.0, 117, dtype=torch.bfloat16).view(1, 1, 117)
    k = 18
    got = block_topk(scores_cpu.to(dev), k).cpu()
    ref = torch.topk(scores_cpu.float(), k=k, dim=-1).indices.to(torch.int32)
    assert got.shape == ref.shape and got.dtype == torch.int32
    got_sorted = got.sort(dim=-1).values
    ref_sorted = ref.sort(dim=-1).values
    mismatch = int((got_sorted != ref_sorted).sum().item())
    # Allow tiny BF16 tie swaps if any, verify exact score-sum parity.
    got_sum = torch.gather(scores_cpu.float(), -1, got.long()).sum()
    ref_sum = torch.gather(scores_cpu.float(), -1, ref.long()).sum()
    diff = abs(float((got_sum - ref_sum).item()))
    print(f"  block_topk(14x117x117, k=18): index_mismatch={mismatch} score_sum_diff={diff:.4e}")
    assert diff < 1e-2, f"block_topk score sum mismatch: {diff}"


def test_routers_and_fx_compile(dev: torch.device) -> None:
    print("[3/5] Testing RadialBlockMask, PooledKVTopKRouter, LearnedPredictorRouter + FX compile...")
    b, h, l, d = 1, 4, 600, 128
    bs = 128
    torch.manual_seed(77)
    q_sf = torch.randn(b, l, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    k_sf = torch.randn(b, l, h, d, device=dev, dtype=torch.bfloat16) * 0.5
    v_sf = torch.randn(b, l, h, d, device=dev, dtype=torch.bfloat16) * 0.5

    # 3a. RadialBlockMask inside gaudirt.compile with seq-first transpose folding!
    radial = RadialBlockMask(
        seq_len=l, num_frames=4, frame_tokens=128, video_offset=0, block_size=bs, keep_ratio=0.4
    )
    rad_idx = radial.indices_for(dev)

    def radial_compiled_fn(q, k, v, idx):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        out = gaudirt.ops.block_sparse_sdpa(qt, kt, vt, idx, bs, None, True)
        return out.transpose(1, 2)

    c_radial = gaudirt_compile(radial_compiled_fn)
    out_rad = c_radial(q_sf, k_sf, v_sf, rad_idx)
    ref_rad = ref_block_sparse_sdpa_cpu(
        q_sf.transpose(1, 2), k_sf.transpose(1, 2), v_sf.transpose(1, 2), rad_idx, bs
    ).transpose(1, 2)
    cos_rad = cosine_sim(out_rad.cpu(), ref_rad)
    print(f"  RadialBlockMask FX compiled (seq-first fold): cos={cos_rad:.6f}, idx={tuple(rad_idx.shape)}")
    assert cos_rad >= 0.995

    # 3b. PooledKVTopKRouter compiled end-to-end on-device (zero host sync!)
    topk_router = PooledKVTopKRouter(
        block_size=bs, keep_ratio=0.4, local_window_blocks=1, sink_ranges=((512, 600),)
    )
    prior_bias = topk_router.build_prior_bias(l, l, torch.bfloat16, dev)

    def topk_compiled_fn(q, k, v, pb):
        qt = q.transpose(1, 2)
        kt = k.transpose(1, 2)
        vt = v.transpose(1, 2)
        idx = topk_router.select_blocks(qt, kt, prior_bias=pb)
        out = gaudirt.ops.block_sparse_sdpa(qt, kt, vt, idx, bs, None, True)
        return out.transpose(1, 2), idx

    c_topk = gaudirt_compile(topk_compiled_fn)
    out_tk, idx_tk = c_topk(q_sf, k_sf, v_sf, prior_bias)
    ref_tk = ref_block_sparse_sdpa_cpu(
        q_sf.transpose(1, 2), k_sf.transpose(1, 2), v_sf.transpose(1, 2), idx_tk, bs
    ).transpose(1, 2)
    cos_tk = cosine_sim(out_tk.cpu(), ref_tk)
    print(f"  PooledKVTopKRouter FX compiled: cos={cos_tk:.6f}, idx={tuple(idx_tk.shape)}")
    assert cos_tk >= 0.995
    # Verify sink block (last block = 4) is always selected!
    assert (idx_tk.cpu() == 4).any(dim=-1).all(), "Sink block missing from PooledKVTopKRouter output!"

    # 3c. LearnedPredictorRouter (both score-mode and direct index-mode)
    n_blk = (l + bs - 1) // bs
    dummy_scores = torch.randn(b, h, n_blk, n_blk, device=dev, dtype=torch.bfloat16)
    score_router = LearnedPredictorRouter(
        predictor=lambda q, k: dummy_scores, block_size=bs, keep_ratio=0.4, returns_indices=False
    )
    out_lp = score_router(q_sf.transpose(1, 2), k_sf.transpose(1, 2), v_sf.transpose(1, 2))
    assert out_lp.shape == (b, h, l, d) and torch.isfinite(out_lp.cpu()).all()

    idx_router = LearnedPredictorRouter(
        predictor=lambda q, k: rad_idx, block_size=bs, returns_indices=True
    )
    out_li = idx_router(q_sf.transpose(1, 2), k_sf.transpose(1, 2), v_sf.transpose(1, 2))
    assert out_li.shape == (b, h, l, d) and torch.isfinite(out_li.cpu()).all()
    print("  LearnedPredictorRouter (score-mode & index-mode): PASS")


def bench_h3_shapes(dev: torch.device) -> None:
    print("[4/5] Benchmarking H3 Video shapes on Card 4 (480p L=14,888 & 768p L=37,754, H=14, D=128)...")
    for label, l, n_f, f_tok in [
        ("480p_5s", 14888, 31, 456),
        ("768p_5s", 37754, 31, 1188),
    ]:
        h, d = 14, 128
        q = torch.randn(1, h, l, d, device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn(1, h, l, d, device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn(1, h, l, d, device=dev, dtype=torch.bfloat16) * 0.5
        dense_flops = 4.0 * h * l * l * d

        for bs in (128, 256):
            for ratio in (0.15, 0.25):
                radial = RadialBlockMask(
                    seq_len=l, num_frames=n_f, frame_tokens=f_tok, block_size=bs, keep_ratio=ratio
                )
                idx = radial.indices_for(dev)
                # Warmup
                for _ in range(2):
                    _ = block_sparse_sdpa(q, k, v, idx, block_size=bs, use_fp8=True)
                gaudirt.synchronize()
                t0 = time.perf_counter()
                iters = 5
                for _ in range(iters):
                    _ = block_sparse_sdpa(q, k, v, idx, block_size=bs, use_fp8=True)
                gaudirt.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / iters
                eff_tflops = dense_flops / (ms * 1e-3) / 1e12
                print(
                    f"  {label} Radial FP8 BS={bs:3d} {int(ratio*100):2d}% "
                    f"(K={radial.k_sel:2d}/{radial.n_blocks:3d}): {ms:6.2f} ms/layer "
                    f"(eff {eff_tflops:5.1f} TF/s)"
                )

        # Also benchmark compiled PooledKVTopKRouter overhead (router + sparse SDPA) at BS=128 20%
        bs = 128
        router = PooledKVTopKRouter(
            block_size=bs, keep_ratio=0.20, local_window_blocks=1, sink_ranges=((n_f * f_tok, l),)
        )
        pb = router.build_prior_bias(l, l, torch.bfloat16, dev)

        def step_topk(qt, kt, vt, bias):
            idx_t = router.select_blocks(qt, kt, prior_bias=bias)
            return gaudirt.ops.block_sparse_sdpa(qt, kt, vt, idx_t, bs, None, True)

        c_step = gaudirt_compile(step_topk)
        for _ in range(2):
            _ = c_step(q, k, v, pb)
        gaudirt.synchronize()
        t0 = time.perf_counter()
        iters = 5
        for _ in range(iters):
            _ = c_step(q, k, v, pb)
        gaudirt.synchronize()
        ms_tot = (time.perf_counter() - t0) * 1000.0 / iters
        eff_tflops = dense_flops / (ms_tot * 1e-3) / 1e12
        print(
            f"  {label} PooledKVTopK+SDPA FP8 BS=128 20%: {ms_tot:6.2f} ms/layer "
            f"(eff {eff_tflops:5.1f} TF/s)"
        )


def main() -> None:
    gaudirt.initialize_current_device(hbm_bytes=24 * 1024**3, pinned_bytes=256 * 1024**2)
    dev = torch.device("gaudirt:0")
    try:
        test_parity_cases(dev)
        test_block_topk(dev)
        test_routers_and_fx_compile(dev)
        bench_h3_shapes(dev)
        print("[5/5] ALL BLOCK_SPARSE_SDPA & ROUTER TESTS PASSED!")
    finally:
        torch._dynamo.reset()


if __name__ == "__main__":
    main()
