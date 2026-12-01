# SPDX-License-Identifier: Apache-2.0
"""Card-0 real-dimension accuracy + physical roofline smoke for S12.2 generic primitives
(sdpa_with_sink, swiglu_oai, GroupedMoE act_mode=4 BF16 & Block-FP8, 4-stream mHC,
generic Conv1d/ConvTranspose1d/Conv2d/Conv3d + depthwise Conv3d, on-device FP8 quant).
"""

import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import gaudirt
from gaudirt.quant import (
    quantize_weight_fp8_gaudi2,
    quantize_weight_fp8_gaudi2_device,
    quantize_block_fp8_gaudi2_device,
)


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().cpu().float().reshape(-1)
    bf = b.detach().cpu().float().reshape(-1)
    return float(((af - bf).norm() / bf.norm().clamp_min(1e-12)).item())


def bench_ms(fn, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    gaudirt.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    gaudirt.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def ref_sdpa_with_sink(q, k, v, sinks, scale=None, is_causal=False, is_seq_first=False):
    # q, k, v: [B, H, L, D] or [B, L, H, D]; sinks: [H] or [S_sink, H]
    qf, kf, vf = q.float(), k.float(), v.float()
    if is_seq_first:
        qf = qf.transpose(1, 2)
        kf = kf.transpose(1, 2)
        vf = vf.transpose(1, 2)
    B, H_q, L_q, D = qf.shape
    H_kv = kf.shape[1]
    if H_q != H_kv:
        kf = kf.repeat_interleave(H_q // H_kv, dim=1)
        vf = vf.repeat_interleave(H_q // H_kv, dim=1)
    sc = (1.0 / math.sqrt(D)) if scale is None else scale
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * sc  # [B, H_q, L_q, L_kv]
    if is_causal:
        mask = torch.triu(torch.ones(L_q, kf.shape[2], dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    sf = sinks.float()
    if sf.ndim == 1:
        sf = sf.unsqueeze(0)  # [1, H_q]
    S_sink = sf.shape[0]
    sink_logits = sf.transpose(0, 1).view(1, H_q, 1, S_sink).expand(B, H_q, L_q, S_sink)
    all_logits = torch.cat([scores, sink_logits], dim=-1)
    probs = torch.softmax(all_logits, dim=-1)[..., : kf.shape[2]]
    out = torch.matmul(probs, vf)
    if is_seq_first:
        out = out.transpose(1, 2)
    return out


def test_sdpa_with_sink(dev):
    print("\n=== [P1] sdpa_with_sink (BF16 / FP32 / FP8 / Q-sliced / multi-sink / GQA) ===")
    torch.manual_seed(11)
    for is_sf in (False, True):
        for s_num in (1, 3):
            B, H_q, H_kv, L, D = 2, 4, 2, 256, 128
            shape_q = (B, L, H_q, D) if is_sf else (B, H_q, L, D)
            shape_kv = (B, L, H_kv, D) if is_sf else (B, H_kv, L, D)
            q = torch.randn(shape_q, dtype=torch.bfloat16)
            k = torch.randn(shape_kv, dtype=torch.bfloat16)
            v = torch.randn(shape_kv, dtype=torch.bfloat16)
            sinks = (torch.randn(s_num, H_q) * 2.0 + 1.0).float()
            if s_num == 1:
                sinks_in = sinks.squeeze(0)
            else:
                sinks_in = sinks
            ref = ref_sdpa_with_sink(q, k, v, sinks, is_seq_first=is_sf)

            os.environ["GAUDIRT_SDPA_FP8"] = "0"
            out_bf16 = torch.ops.gaudirt.sdpa_with_sink(
                q.to(dev), k.to(dev), v.to(dev), sinks_in.to(dev),
                None, False, None, True, is_sf,
            )
            c_bf16, l2_bf16 = cos_sim(out_bf16, ref), rel_l2(out_bf16, ref)
            assert c_bf16 >= 0.9998, f"BF16 sink failed: cos={c_bf16}"

            os.environ["GAUDIRT_SDPA_FP8"] = "1"
            out_fp8 = torch.ops.gaudirt.sdpa_with_sink(
                q.to(dev), k.to(dev), v.to(dev), sinks_in.to(dev),
                None, False, None, True, is_sf,
            )
            c_fp8, l2_fp8 = cos_sim(out_fp8, ref), rel_l2(out_fp8, ref)
            assert c_fp8 >= 0.995, f"FP8 sink failed: cos={c_fp8}"
            print(
                f"  sf={int(is_sf)} S_sink={s_num}: "
                f"BF16 cos={c_bf16:.6f} l2={l2_bf16:.5f} | "
                f"FP8 cos={c_fp8:.6f} l2={l2_fp8:.5f}"
            )

    # Real Multimodal-DiT CP=8 scale (B=1, H=3 local heads after Ulysses AllToAll, L=14848, D=128)
    B, H, L, D = 1, 3, 14848, 128
    q_d = torch.randn(B, L, H, D, dtype=torch.bfloat16).to(dev)
    k_d = torch.randn(B, L, H, D, dtype=torch.bfloat16).to(dev)
    v_d = torch.randn(B, L, H, D, dtype=torch.bfloat16).to(dev)
    s_d = torch.randn(1, H, dtype=torch.float32).to(dev)
    flops = 4.0 * B * H * L * L * D
    for fp8_flag, label in (("0", "BF16"), ("1", "FP8 ")):
        os.environ["GAUDIRT_SDPA_FP8"] = fp8_flag
        ms = bench_ms(
            lambda: torch.ops.gaudirt.sdpa_with_sink(
                q_d, k_d, v_d, s_d, None, False, None, False, True
            ),
            warmup=2,
            iters=4,
        )
        tflops = flops / (ms * 1e-3) / 1e12
        print(f"  Multimodal-DiT CP=8 L={L} H={H} {label}+sink: {ms:.2f} ms ({tflops:.1f} TFLOP/s)")
    os.environ["GAUDIRT_SDPA_FP8"] = "0"

    # Variable-degree block_sparse_sdpa with -1 sentinels (BF16 & FP8, GQA + KV tail pad):
    L_bs, Hq_bs, Hkv_bs, D_bs, BS = 552, 8, 2, 128, 128
    N_q_bs = 4
    q_bs = torch.randn(1, Hq_bs, N_q_bs * BS, D_bs, dtype=torch.bfloat16)
    k_bs = torch.randn(1, Hkv_bs, L_bs, D_bs, dtype=torch.bfloat16)
    v_bs = torch.randn(1, Hkv_bs, L_bs, D_bs, dtype=torch.bfloat16)
    blk_idx = torch.tensor(
        [[[[0, 4, -1, -1], [0, 1, 4, -1], [1, 2, 3, 4], [2, 3, 4, -1]]]], dtype=torch.int32
    )
    mask_bs = torch.zeros(N_q_bs * BS, L_bs, dtype=torch.bool)
    for qb_i in range(N_q_bs):
        for kb_i in blk_idx[0, 0, qb_i].tolist():
            if kb_i >= 0:
                mask_bs[qb_i * BS : (qb_i + 1) * BS, kb_i * BS : min((kb_i + 1) * BS, L_bs)] = True
    kr_bs = k_bs.repeat_interleave(Hq_bs // Hkv_bs, dim=1)
    vr_bs = v_bs.repeat_interleave(Hq_bs // Hkv_bs, dim=1)
    sc_bs = torch.matmul(q_bs.float(), kr_bs.float().transpose(-1, -2)) * (D_bs ** -0.5)
    sc_bs = sc_bs.masked_fill(~mask_bs.view(1, 1, N_q_bs * BS, L_bs), float("-inf"))
    ref_bs = torch.matmul(torch.softmax(sc_bs, dim=-1), vr_bs.float()).to(torch.bfloat16)
    for fp8_flag in (False, True):
        out_bs = torch.ops.gaudirt.block_sparse_sdpa(
            q_bs.to(dev), k_bs.to(dev), v_bs.to(dev), blk_idx.to(dev), BS, D_bs ** -0.5, fp8_flag
        )
        c_bs, l2_bs = cos_sim(out_bs, ref_bs), rel_l2(out_bs, ref_bs)
        print(f"  block_sparse_sdpa (-1 sentinel, fp8={fp8_flag}): cos={c_bs:.6f} l2={l2_bs:.5f}")
        assert c_bs >= (0.996 if fp8_flag else 0.9998), f"block_sparse -1 sentinel failed: {c_bs}"


def ref_swiglu_oai(gate_up: torch.Tensor, alpha=1.702, limit=7.0, up_bias=1.0):
    x = gate_up.float()
    g, u = x.chunk(2, dim=-1)
    if limit > 0:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return (g * torch.sigmoid(alpha * g) * (u + up_bias)).to(torch.bfloat16)


def test_swiglu_oai_and_grouped_moe(dev):
    print("\n=== [P2] swiglu_oai + GroupedMoE (act_mode=4, BF16 & Block-FP8) ===")
    torch.manual_seed(22)
    for rows, width, name in (
        (4096, 1280, "MoE inter=1280"),
        (4096, 8192, "Dense inter=8192"),
        (2048, 10920, "Refiner inter=10920 (tail)"),
    ):
        x = (torch.randn(rows, 2 * width, dtype=torch.bfloat16) * 4.0)
        ref = ref_swiglu_oai(x)
        x_d = x.to(dev)
        out_d = torch.ops.gaudirt.swiglu_oai(x_d, 1.702, 7.0, 1.0)
        c, l2 = cos_sim(out_d, ref), rel_l2(out_d, ref)
        assert c >= 0.99995, f"swiglu_oai {name} failed: cos={c}"
        ms = bench_ms(lambda: torch.ops.gaudirt.swiglu_oai(x_d, 1.702, 7.0, 1.0))
        bw = (rows * 3 * width * 2) / (ms * 1e-3) / 1e9
        print(f"  swiglu_oai {name:28s}: cos={c:.7f} l2={l2:.6f} | {ms:.3f} ms ({bw:.0f} GB/s)")

    # GroupedMoE accuracy check: d_head=256, d_expert=1280, E=32, K=6, T=512
    T, H, I, E, K = 512, 256, 1280, 32, 6
    x = torch.randn(T, H, dtype=torch.bfloat16)
    w13 = (torch.randn(E, H, 2 * I, dtype=torch.bfloat16) * 0.05)
    w2 = (torch.randn(E, I, H, dtype=torch.bfloat16) * 0.05)
    logits = torch.randn(T, E)
    probs, ids = torch.topk(torch.sigmoid(logits), K, dim=-1)
    probs = (probs / probs.sum(dim=-1, keepdim=True)) * 4.9
    ids_i32 = ids.to(torch.int32)

    # CPU reference
    ref_out = torch.zeros(T, H, dtype=torch.float32)
    xf = x.float()
    w13f = w13.float()
    w2f = w2.float()
    for t in range(T):
        acc = torch.zeros(H, dtype=torch.float32)
        for kk in range(K):
            e = int(ids_i32[t, kk].item())
            gu = xf[t] @ w13f[e]
            g, u = gu[:I], gu[I:]
            g = g.clamp(max=7.0)
            u = u.clamp(min=-7.0, max=7.0)
            act = g * torch.sigmoid(1.702 * g) * (u + 1.0)
            acc += probs[t, kk] * (act @ w2f[e])
        ref_out[t] = acc

    x_d, w13_d, w2_d = x.to(dev), w13.to(dev), w2.to(dev)
    ids_d, w_d = ids_i32.to(dev), probs.to(dev)
    out_bf16 = torch.ops.gaudirt._fused_moe_validated(
        x_d, w13_d, w2_d, w_d, ids_d, None, None, 0, 4, 0, 1, 7.0
    )
    c_bf16, l2_bf16 = cos_sim(out_bf16, ref_out), rel_l2(out_bf16, ref_out)
    assert c_bf16 >= 0.9998, f"GroupedMoE BF16 failed: cos={c_bf16}"

    # Block-FP8 (on-device quantized!)
    w13_fp8, s13_fp8 = quantize_block_fp8_gaudi2_device(w13_d)
    w2_fp8, s2_fp8 = quantize_block_fp8_gaudi2_device(w2_d)
    out_fp8 = torch.ops.gaudirt._fused_moe_validated(
        x_d, w13_fp8, w2_fp8, w_d, ids_d, s13_fp8, s2_fp8, 1, 4, 0, 1, 7.0
    )
    c_fp8, l2_fp8 = cos_sim(out_fp8, ref_out), rel_l2(out_fp8, ref_out)
    assert c_fp8 >= 0.998, f"GroupedMoE Block-FP8 failed: cos={c_fp8}"
    print(
        f"  GroupedMoE T={T} E={E} K={K} H={H} I={I}: "
        f"BF16 cos={c_bf16:.6f} l2={l2_bf16:.5f} | "
        f"Block-FP8 cos={c_fp8:.6f} l2={l2_fp8:.5f}"
    )

    # Real Multimodal-DiT single-head roofline benchmark: E=256, K=6, H=256, I=1280, T=16384 & T=57600
    E_real = 256
    w13_r = (torch.randn(E_real, H, 2 * I, dtype=torch.bfloat16) * 0.02).to(dev)
    w2_r = (torch.randn(E_real, I, H, dtype=torch.bfloat16) * 0.02).to(dev)
    w13_r_fp8, s13_r_fp8 = quantize_block_fp8_gaudi2_device(w13_r)
    w2_r_fp8, s2_r_fp8 = quantize_block_fp8_gaudi2_device(w2_r)
    for T_real in (16384, 57600):
        xr = torch.randn(T_real, H, dtype=torch.bfloat16).to(dev)
        # Balanced random routing (6 distinct experts per token)
        idr = torch.randint(0, E_real, (T_real, K), dtype=torch.int32).to(dev)
        pr = torch.full((T_real, K), 4.9 / K, dtype=torch.float32).to(dev)
        flops = T_real * K * (2 * H * (2 * I) + 2 * I * H)
        ms_bf16 = bench_ms(
            lambda: torch.ops.gaudirt._fused_moe_validated(
                xr, w13_r, w2_r, pr, idr, None, None, 0, 4, 0, 1, 7.0
            ),
            warmup=2,
            iters=4,
        )
        ms_fp8 = bench_ms(
            lambda: torch.ops.gaudirt._fused_moe_validated(
                xr, w13_r_fp8, w2_r_fp8, pr, idr, s13_r_fp8, s2_r_fp8, 1, 4, 0, 1, 7.0
            ),
            warmup=2,
            iters=4,
        )
        print(
            f"  GroupedMoE REAL 1-head T={T_real:5d} E={E_real} K={K}: "
            f"BF16={ms_bf16:.2f}ms ({flops/(ms_bf16*1e-3)/1e12:.1f} TFLOP/s) | "
            f"Block-FP8={ms_fp8:.2f}ms ({flops/(ms_fp8*1e-3)/1e12:.1f} TFLOP/s)"
        )


def test_mhc(dev):
    print("\n=== [P3] 4-stream mHC (n=4, H=3072, Multimodal-DiT exact equivalence) ===")
    torch.manual_seed(33)
    T, N, H = 4096, 4, 3072
    total = N * H
    s = torch.randn(T, N, H, dtype=torch.bfloat16)
    attn_out = torch.randn(T, H, dtype=torch.bfloat16)
    norm_w = torch.randn(total, dtype=torch.float32) * 0.1
    phi_fused = torch.randn(total, 24, dtype=torch.float32) * 0.05
    alpha_pre = torch.tensor([0.15], dtype=torch.float32)
    alpha_post = torch.tensor([0.20], dtype=torch.float32)
    alpha_res = torch.tensor([0.25], dtype=torch.float32)
    bias_pre = torch.randn(N, dtype=torch.float32) * 0.2
    bias_post = torch.randn(N, dtype=torch.float32) * 0.2
    bias_res = torch.randn(N, N, dtype=torch.float32) * 0.2

    # Reference Multimodal-DiT MHCHandler (exact formula from reference MHCHandler)
    sf = s.reshape(T, total).float()
    rms_inv = torch.rsqrt(sf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    x_norm = sf * rms_inv * (norm_w + 1.0)
    h_fused = x_norm @ phi_fused
    h_pre_, h_post_, h_res_ = h_fused.split([4, 4, 16], dim=-1)
    ms_scale = 1.0 / math.sqrt(float(total))
    h_pre = torch.sigmoid(alpha_pre * ms_scale * h_pre_ + bias_pre)
    h_post = 2.0 * torch.sigmoid(alpha_post * ms_scale * h_post_ + bias_post)
    h_r = alpha_res * ms_scale * h_res_.view(T, 4, 4) + bias_res.unsqueeze(0)
    m = torch.exp(h_r - h_r.amax(dim=(-2, -1), keepdim=True))
    for _ in range(20):
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
    h_res = m
    ref_y = torch.einsum("tn,tnc->tc", h_pre, s.float()).to(torch.bfloat16)
    ref_out = (
        torch.einsum("tij,tjc->tic", h_res, s.float())
        + torch.einsum("tn,tc->tnc", h_post, attn_out.float())
    ).to(torch.bfloat16)

    # GaudiRT mhc_pre + mhc_post:
    # 1. Fold (norm_w + 1) into phi_fused and ms_scale into scale.
    # 2. mhc_post_bf16.c computes sum_j comb[j, s] * res[j], whereas Multimodal-DiT computes
    #    sum_j h_res[s, j] * res[j]. Transposing the 4x4 h_res columns/bias once at load
    #    makes BOTH Sinkhorn (Row->Col on M^T == Col->Row on M) and mhc_post bit-exact!
    phi_folded = phi_fused * (norm_w + 1.0).unsqueeze(1)  # [12288, 24]
    phi_pre_post = phi_folded[:, :8]
    phi_res_t = phi_folded[:, 8:24].view(total, 4, 4).transpose(1, 2).reshape(total, 16)
    phi_t = torch.cat([phi_pre_post, phi_res_t], dim=1).transpose(0, 1).contiguous()  # [24, 12288]
    scale_vec = torch.tensor(
        [alpha_pre.item() * ms_scale, alpha_post.item() * ms_scale, alpha_res.item() * ms_scale],
        dtype=torch.float32,
    )
    base_vec = torch.cat(
        [bias_pre, bias_post, bias_res.transpose(0, 1).contiguous().reshape(16)], dim=0
    ).contiguous()

    s_flat_d = s.reshape(T, total).contiguous().to(dev)
    y_d, hres_d, hpost_d = torch.ops.gaudirt.mhc_pre(
        s_flat_d, phi_t.to(dev), scale_vec.to(dev), base_vec.to(dev),
        1e-6, 0.0, 1e-12, 2.0, 20,
    )
    out_d = torch.ops.gaudirt.mhc_post(attn_out.to(dev), s_flat_d, hpost_d, hres_d)
    cy, l2y = cos_sim(y_d, ref_y), rel_l2(y_d, ref_y)
    co, l2o = cos_sim(out_d.view(T, N, H), ref_out), rel_l2(out_d.view(T, N, H), ref_out)
    hres_t_diff = (hres_d.cpu().view(T, 4, 4).transpose(-1, -2) - h_res).abs().max().item()
    print(
        f"  mHC T={T} H={H}: pre cos={cy:.7f} l2={l2y:.6f} | "
        f"post cos={co:.7f} l2={l2o:.6f} | "
        f"h_res^T max_abs={hres_t_diff:.2e}"
    )
    assert cy >= 0.9999 and co >= 0.9999 and l2o < 0.005, f"mHC mismatch: pre={cy}, post={co}, l2o={l2o}"

    # Wide-dynamic-range regression (trained Multimodal-DiT L10+ h_res spans [-30, +18]):
    # must NOT inflate suppressed exp(-48) entries via an additive +eps entry floor.
    bias_wide = torch.tensor(
        [
            [-9.9451, -7.1094, 8.1704, -2.3934],
            [18.2924, 8.6634, -1.6150, -5.1552],
            [-18.8825, -22.0034, -7.3752, 0.7081],
            [-18.1795, -29.8089, -15.4799, -0.6326],
        ],
        dtype=torch.float32,
    )
    h_r_w = alpha_res * ms_scale * h_res_.view(T, 4, 4) + bias_wide.unsqueeze(0)
    mw = torch.exp(h_r_w - h_r_w.amax(dim=(-2, -1), keepdim=True))
    for _ in range(20):
        mw = mw / (mw.sum(dim=-2, keepdim=True) + 1e-12)
        mw = mw / (mw.sum(dim=-1, keepdim=True) + 1e-12)
    base_wide = torch.cat(
        [bias_pre, bias_post, bias_wide.transpose(0, 1).contiguous().reshape(16)], dim=0
    ).contiguous()
    _, hres_wd, _ = torch.ops.gaudirt.mhc_pre(
        s_flat_d, phi_t.to(dev), scale_vec.to(dev), base_wide.to(dev),
        1e-6, 0.0, 1e-12, 2.0, 20,
    )
    wide_diff = (hres_wd.cpu().view(T, 4, 4).transpose(-1, -2) - mw).abs().max().item()
    print(f"  mHC wide-range [-30,+18] h_res^T max_abs={wide_diff:.2e}")
    assert wide_diff < 5e-4, f"Wide-range Sinkhorn regression failed: max_abs={wide_diff}"

    # PerRowSoftmax convention (hc_pre_eps > 0): per-row softmax + additive hc_pre_eps entry floor.
    ds_eps = 1e-6
    h_ds = alpha_res * ms_scale * h_res_.view(T, 4, 4).transpose(-1, -2) + bias_res.transpose(0, 1).unsqueeze(0)
    comb_ds = h_ds.softmax(dim=-1) + ds_eps
    comb_ds = comb_ds / (comb_ds.sum(dim=-2, keepdim=True) + ds_eps)
    for _ in range(19):
        comb_ds = comb_ds / (comb_ds.sum(dim=-1, keepdim=True) + ds_eps)
        comb_ds = comb_ds / (comb_ds.sum(dim=-2, keepdim=True) + ds_eps)
    _, hres_dsd, _ = torch.ops.gaudirt.mhc_pre(
        s_flat_d, phi_t.to(dev), scale_vec.to(dev), base_vec.to(dev),
        1e-6, ds_eps, ds_eps, 2.0, 20,
    )
    ds_diff = (hres_dsd.cpu().view(T, 4, 4) - comb_ds).abs().max().item()
    print(f"  mHC PerRowSoftmax (hc_pre_eps=1e-6) comb max_abs={ds_diff:.2e}")
    assert ds_diff < 5e-4, f"PerRowSoftmax Sinkhorn regression failed: max_abs={ds_diff}"


def test_convolutions(dev):
    print("\n=== [P4] Generic aten.convolution (1D / ConvT1d / 2D / 3D / Depthwise 3D) ===")
    torch.manual_seed(44)
    cases = [
        ("Conv1d FP32 (Oobleck)", nn.Conv1d(32, 64, 7, stride=1, padding=3), (2, 32, 256), torch.float32),
        ("ConvT1d FP32 (Oobleck)", nn.ConvTranspose1d(64, 32, 8, stride=4, padding=2), (2, 64, 64), torch.float32),
        ("Conv2d BF16 (TurboVAE)", nn.Conv2d(64, 128, 3, stride=1, padding=1), (2, 64, 32, 32), torch.bfloat16),
        ("Conv3d BF16 (TurboVAE)", nn.Conv3d(64, 128, 3, stride=1, padding=1), (1, 64, 8, 16, 16), torch.bfloat16),
        ("DW-Conv3d BF16 (TurboVAE)", nn.Conv3d(128, 128, 3, stride=1, padding=1, groups=128), (1, 128, 8, 16, 16), torch.bfloat16),
        ("PW-Conv3d BF16 (TurboVAE)", nn.Conv3d(128, 256, 1, stride=1, padding=0), (1, 128, 8, 16, 16), torch.bfloat16),
    ]
    for name, mod, shape, dt in cases:
        mod = mod.to(dt)
        x = torch.randn(shape, dtype=dt)
        with torch.no_grad():
            ref = mod(x)
            mod_d = mod.to(dev)
            out_d = mod_d(x.to(dev))
        c, l2 = cos_sim(out_d, ref), rel_l2(out_d, ref)
        thr = 0.9999 if dt == torch.float32 else 0.9995
        assert c >= thr, f"{name} failed: cos={c}"
        print(f"  {name:28s}: cos={c:.7f} l2={l2:.6f} shape={tuple(out_d.shape)}")


def test_device_fp8_quant(dev):
    print("\n=== [P5] On-device BF16 -> FP8 per-channel & 128x128 Block-FP8 quant ===")
    torch.manual_seed(55)
    w = torch.randn(3072, 3072, dtype=torch.bfloat16)
    q_cpu, s_cpu = quantize_weight_fp8_gaudi2(w)
    w_d = w.to(dev)
    q_d, s_d = quantize_weight_fp8_gaudi2_device(w_d)
    dq_cpu = q_cpu.float() * s_cpu.unsqueeze(1)
    dq_dev = q_d.cpu().float() * s_d.cpu().unsqueeze(1)
    c = cos_sim(dq_dev, dq_cpu)
    assert c >= 0.99999, f"device per-channel fp8 quant mismatch: cos={c}"
    ms = bench_ms(lambda: quantize_weight_fp8_gaudi2_device(w_d))
    print(f"  Per-channel [3072,3072]: cos={c:.7f} | {ms:.3f} ms")

    w3 = torch.randn(128, 256, 2560, dtype=torch.bfloat16).to(dev)
    ms_b = bench_ms(lambda: quantize_block_fp8_gaudi2_device(w3), warmup=2, iters=5)
    bytes_in = w3.numel() * 2
    print(f"  Block-FP8 [128,256,2560] ({bytes_in/1e6:.1f} MB): {ms_b:.3f} ms ({bytes_in/(ms_b*1e-3)/1e9:.0f} GB/s)")


def main():
    import gc
    gaudirt.initialize(0, hbm_bytes=32 << 30)
    try:
        dev = torch.device("gaudirt:0")
        test_sdpa_with_sink(dev)
        test_swiglu_oai_and_grouped_moe(dev)
        test_mhc(dev)
        test_convolutions(dev)
        test_device_fp8_quant(dev)
        print("\nALL S12.2 PRIMITIVES PASSED!")
    finally:
        gc.collect()
        gaudirt.shutdown()


if __name__ == "__main__":
    main()
