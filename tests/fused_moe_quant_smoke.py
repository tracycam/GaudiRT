import math
import torch
import torch.nn.functional as F

import gaudirt
from gaudirt import compiler
from gaudi_kernels.fp8_codec import reencode_e4m3fn_half

E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def e8m0_to_float(u: torch.Tensor) -> torch.Tensor:
    u_i = u.to(torch.int32)
    return torch.where(u_i == 0, torch.full_like(u_i, 2.0 ** -127, dtype=torch.float32),
                       torch.ldexp(torch.ones_like(u_i, dtype=torch.float32), u_i - 127))


def quantize_mxfp4(w: torch.Tensor):
    """Quantize [..., K] FP32 tensor (K % 32 == 0) into packed uint8 [..., K//2] and E8M0 uint8 [..., K//32]."""
    assert w.shape[-1] % 32 == 0
    prefix = w.shape[:-1]
    k = w.shape[-1]
    groups = w.reshape(*prefix, k // 32, 32).float()
    amax = groups.abs().amax(dim=-1)
    # Choose smallest E8M0 power of two >= amax / 6.0
    needed = torch.clamp(amax / 6.0, min=2.0 ** -127)
    exp = torch.ceil(torch.log2(needed)).to(torch.int32)
    exp = torch.clamp(exp + 127, min=0, max=254)
    scale_u8 = exp.to(torch.uint8)
    scale_f32 = e8m0_to_float(scale_u8).unsqueeze(-1)
    norm = torch.clamp(groups / scale_f32, min=-6.0, max=6.0)

    pos_vals = E2M1_TABLE[:8].view(*([1] * norm.ndim), 8)
    abs_n = norm.abs().unsqueeze(-1)
    mag_idx = torch.argmin((abs_n - pos_vals).abs(), dim=-1).to(torch.uint8)
    sign_bit = (norm < 0).to(torch.uint8) * 8
    nibble = (sign_bit | mag_idx).reshape(*prefix, k // 2, 2)
    packed = (nibble[..., 0] & 0x0F) | ((nibble[..., 1] & 0x0F) << 4)
    return packed.contiguous(), scale_u8.contiguous()


def dequantize_mxfp4(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    prefix = packed.shape[:-1]
    k_half = packed.shape[-1]
    lo = (packed & 0x0F).to(torch.long)
    hi = ((packed >> 4) & 0x0F).to(torch.long)
    vals = torch.stack((E2M1_TABLE[lo], E2M1_TABLE[hi]), dim=-1).reshape(*prefix, k_half * 2 // 32, 32)
    sc = e8m0_to_float(scale_u8).unsqueeze(-1)
    return (vals * sc).reshape(*prefix, k_half * 2)


def quantize_block_fp8(w: torch.Tensor):
    """Quantize [..., N, K] FP32 into OCP e4m3fn + [..., ceil(N/128), ceil(K/128)] FP32 block scales."""
    *prefix, n, k = w.shape
    bn = (n + 127) // 128
    bk = (k + 127) // 128
    w_pad = F.pad(w.float(), (0, bk * 128 - k, 0, bn * 128 - n))
    blocks = w_pad.reshape(*prefix, bn, 128, bk, 128)
    amax = blocks.abs().amax(dim=(-3, -1))
    scales = torch.clamp(amax / 448.0, min=1e-12).to(torch.float32)
    scale_exp = scales.unsqueeze(-2).unsqueeze(-1).expand_as(blocks)
    scaled = torch.clamp(blocks / scale_exp, min=-448.0, max=448.0).reshape(*prefix, bn * 128, bk * 128)
    q = scaled[..., :n, :k].to(torch.float8_e4m3fn).contiguous()
    return q, scales.contiguous()


def cpu_rms_norm_gated_ref(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor,
                           eps: float, gate_mode: int, norm_before_gate: int) -> torch.Tensor:
    xf = x.float()
    gf = gate.float()
    wf = weight.float()
    act_g = F.silu(gf) if gate_mode == 0 else torch.sigmoid(gf)
    if norm_before_gate == 1:
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + eps) * wf
        return normed * act_g
    xg = xf * act_g
    var = xg.pow(2).mean(dim=-1, keepdim=True)
    return xg * torch.rsqrt(var + eps) * wf


def cpu_fused_moe_ref(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor,
                      topk_weights: torch.Tensor, topk_ids: torch.Tensor,
                      activation_mode: int) -> torch.Tensor:
    xf = x.float()
    w13f = w13.float()
    w2f = w2.float()
    tw = topk_weights.float()
    out = torch.zeros_like(xf)
    inter = w2f.shape[-1]
    for tok in range(xf.shape[0]):
        xt = xf[tok]
        for k_idx in range(topk_ids.shape[1]):
            eid = int(topk_ids[tok, k_idx].item())
            if eid < 0:
                continue
            h13 = torch.matmul(xt, w13f[eid].t())
            g, u = h13[:inter], h13[inter:]
            if activation_mode == 0:
                act = F.silu(g) * u
            elif activation_mode == 1:
                act = F.gelu(g, approximate="none") * u
            else:
                act = F.gelu(g, approximate="tanh") * u
            out[tok] += tw[tok, k_idx] * torch.matmul(act, w2f[eid].t())
    return out


def check_metrics(got: torch.Tensor, ref: torch.Tensor, max_abs_lim: float, cos_lim: float, tag: str):
    gf = got.cpu().float().reshape(-1)
    rf = ref.cpu().float().reshape(-1)
    max_abs = (gf - rf).abs().max().item()
    cos = F.cosine_similarity(gf.unsqueeze(0), rf.unsqueeze(0)).item()
    assert max_abs <= max_abs_lim, f"{tag}: max_abs={max_abs:.6e} > {max_abs_lim}"
    assert cos >= cos_lim, f"{tag}: cosine={cos:.6f} < {cos_lim}"
    return max_abs, cos


class RmsNormGatedMod(torch.nn.Module):
    def __init__(self, weight, eps, gate_mode, norm_before_gate):
        super().__init__()
        self.register_buffer("weight", weight)
        self.eps = eps
        self.gate_mode = gate_mode
        self.norm_before_gate = norm_before_gate

    def forward(self, x, gate):
        return torch.ops.gaudirt.rms_norm_gated(
            x, gate, self.weight, self.eps, self.gate_mode, self.norm_before_gate
        )


class Mxfp4LinearMod(torch.nn.Module):
    def __init__(self, w_u8, s_u8, bias):
        super().__init__()
        self.register_buffer("w", w_u8)
        self.register_buffer("s", s_u8)
        if bias is not None:
            self.register_buffer("b", bias)
        else:
            self.b = None

    def forward(self, x):
        return torch.ops.gaudirt.mxfp4_linear(x, self.w, self.s, self.b)


class FusedMoEMod(torch.nn.Module):
    def __init__(self, w13_w, w2_w, w13_s, w2_s, quant_mode, activation_mode):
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
        self.activation_mode = activation_mode

    def forward(self, x, topk_w, topk_ids):
        return torch.ops.gaudirt._fused_moe_validated(
            x, self.w13_w, self.w2_w, topk_w, topk_ids,
            self.w13_s, self.w2_s, self.quant_mode, self.activation_mode, 0, 1
        )


def test_rms_norm_gated(dev):
    gen = torch.Generator().manual_seed(11)
    for shape in ((32, 128), (24, 4, 64)):
        d = shape[-1]
        for w_dtype in (torch.bfloat16, torch.float32):
            for gate_mode in (0, 1):
                for nbg in (1, 0):
                    x_cpu = (torch.randn(shape, generator=gen) * 0.4).to(torch.bfloat16)
                    g_cpu = (torch.randn(shape, generator=gen) * (0.4 if nbg == 1 else 0.1) + (0.0 if nbg == 1 else 1.0)).to(torch.bfloat16)
                    w_cpu = (torch.randn(d, generator=gen) * 0.1 + 1.0).to(w_dtype)
                    out = torch.ops.gaudirt.rms_norm_gated(
                        x_cpu.to(dev), g_cpu.to(dev), w_cpu.to(dev), 1e-6, gate_mode, nbg
                    )
                    gaudirt.synchronize()
                    ref = cpu_rms_norm_gated_ref(x_cpu, g_cpu, w_cpu, 1e-6, gate_mode, nbg)
                    check_metrics(out, ref, 1.6e-2, 0.999,
                                  f"rms_norm_gated eager({shape},{w_dtype},gm={gate_mode},nbg={nbg})")

    # Compiled + 0 warm recompiles across T=9..15 inside bucket 16.
    w_dev = (torch.randn(128, generator=gen) * 0.1 + 1.0).to(torch.float32).to(dev)
    mod = compiler.compile(RmsNormGatedMod(w_dev, 1e-6, 0, 1).to(dev), dynamic_arg_indices=(0, 1))
    _ = mod(torch.randn(15, 128, dtype=torch.bfloat16).to(dev),
            torch.randn(15, 128, dtype=torch.bfloat16).to(dev))
    gaudirt.synchronize()
    miss0 = gaudirt.recipe_cache_stats()[1]
    for t in (9, 13, 15):
        xc = (torch.randn(t, 128, generator=gen) * 0.4).to(torch.bfloat16)
        gc = (torch.randn(t, 128, generator=gen) * 0.4).to(torch.bfloat16)
        out = mod(xc.to(dev), gc.to(dev))
        gaudirt.synchronize()
        check_metrics(out, cpu_rms_norm_gated_ref(xc, gc, w_dev.cpu(), 1e-6, 0, 1),
                      1.6e-2, 0.999, f"rms_norm_gated compiled(T={t})")
    miss1 = gaudirt.recipe_cache_stats()[1]
    assert miss1 == miss0, f"rms_norm_gated warm recompile: {miss0}->{miss1}"
    print("[PASS] rms_norm_gated eager + compiled (zero warm recompiles)")


def test_mxfp4_linear(dev):
    gen = torch.Generator().manual_seed(22)
    n, k = 128, 256
    w_raw = torch.randn(n, k, generator=gen) / math.sqrt(k)
    w_u8, s_u8 = quantize_mxfp4(w_raw)
    w_dq = dequantize_mxfp4(w_u8, s_u8)
    for has_bias, b_dtype in ((False, None), (True, torch.bfloat16), (True, torch.float32)):
        b_cpu = (torch.randn(n, generator=gen) * 0.1).to(b_dtype) if has_bias else None
        b_dev = b_cpu.to(dev) if has_bias else None
        x_cpu = (torch.randn(19, k, generator=gen) * 0.5).to(torch.bfloat16)
        out = torch.ops.gaudirt.mxfp4_linear(x_cpu.to(dev), w_u8.to(dev), s_u8.to(dev), b_dev)
        gaudirt.synchronize()
        ref_dq = torch.matmul(x_cpu.float(), w_dq.t()) + (b_cpu.float() if has_bias else 0.0)
        check_metrics(out, ref_dq, 6.5e-2, 0.995, f"mxfp4_linear dq({b_dtype})")

    b_dev = (torch.randn(n, generator=gen) * 0.1).to(torch.bfloat16).to(dev)
    mod = compiler.compile(Mxfp4LinearMod(w_u8.to(dev), s_u8.to(dev), b_dev).to(dev), dynamic_arg_indices=(0,))
    _ = mod(torch.randn(15, k, dtype=torch.bfloat16).to(dev))
    gaudirt.synchronize()
    miss0 = gaudirt.recipe_cache_stats()[1]
    for t in (9, 12, 15):
        xc = (torch.randn(t, k, generator=gen) * 0.5).to(torch.bfloat16)
        out = mod(xc.to(dev))
        gaudirt.synchronize()
        ref = torch.matmul(xc.float(), w_dq.t()) + b_dev.cpu().float()
        check_metrics(out, ref, 2.0e-2, 0.999, f"mxfp4_linear compiled(T={t})")
    miss1 = gaudirt.recipe_cache_stats()[1]
    assert miss1 == miss0, f"mxfp4_linear warm recompile: {miss0}->{miss1}"
    print("[PASS] mxfp4_linear eager + compiled (zero warm recompiles)")


def dequantize_block_fp8(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    *prefix, n, k = q.shape
    qf = F.pad(q.float(), (0, scales.shape[-1] * 128 - k, 0, scales.shape[-2] * 128 - n))
    blocks = qf.reshape(*prefix, scales.shape[-2], 128, scales.shape[-1], 128)
    deq = (blocks * scales.unsqueeze(-2).unsqueeze(-1)).reshape(*prefix, scales.shape[-2] * 128, scales.shape[-1] * 128)
    return deq[..., :n, :k].contiguous()


def prepare_moe_weights(e: int, hidden: int, inter: int, quant_mode: int, gen: torch.Generator, dev):
    w13_f32 = (torch.randn(e, 2 * inter, hidden, generator=gen) / math.sqrt(hidden) * 0.6).contiguous()
    w2_f32 = (torch.randn(e, hidden, inter, generator=gen) / math.sqrt(inter) * 0.6).contiguous()
    if quant_mode == 0:
        w13_ref = w13_f32.to(torch.bfloat16).float()
        w2_ref = w2_f32.to(torch.bfloat16).float()
        w13_kn = w13_f32.to(torch.bfloat16).transpose(1, 2).contiguous().to(dev)
        w2_kn = w2_f32.to(torch.bfloat16).transpose(1, 2).contiguous().to(dev)
        return (w13_kn, w2_kn, None, None, w13_ref, w2_ref)
    if quant_mode == 1:
        w13_q, s13 = quantize_block_fp8(w13_f32)
        w2_q, s2 = quantize_block_fp8(w2_f32)
        w13_ref = dequantize_block_fp8(w13_q, s13)
        w2_ref = dequantize_block_fp8(w2_q, s2)
        w13_enc, s13_adj, _ = reencode_e4m3fn_half(w13_q, s13)
        w2_enc, s2_adj, _ = reencode_e4m3fn_half(w2_q, s2)
        return (
            w13_enc.transpose(1, 2).contiguous().to(dev),
            w2_enc.transpose(1, 2).contiguous().to(dev),
            s13_adj.transpose(1, 2).contiguous().to(dev),
            s2_adj.transpose(1, 2).contiguous().to(dev),
            w13_ref,
            w2_ref,
        )
    w13_u8, s13_u8 = quantize_mxfp4(w13_f32)
    w2_u8, s2_u8 = quantize_mxfp4(w2_f32)
    return (
        w13_u8.transpose(1, 2).contiguous().to(dev),
        w2_u8.transpose(1, 2).contiguous().to(dev),
        s13_u8.transpose(1, 2).contiguous().to(dev),
        s2_u8.transpose(1, 2).contiguous().to(dev),
        dequantize_mxfp4(w13_u8, s13_u8),
        dequantize_mxfp4(w2_u8, s2_u8),
    )


def test_fused_moe(dev):
    gen = torch.Generator().manual_seed(33)
    cases = [
        # (quant_mode, activation_mode, max_abs_lim, cos_lim)
        (0, 0, 1.6e-2, 0.999),
        (1, 0, 3.5e-2, 0.999),
        (2, 0, 6.5e-2, 0.995),
        (0, 1, 1.6e-2, 0.999),
    ]
    e, hidden, inter, top_k = 8, 256, 128, 2

    for qm, am, max_lim, cos_lim in cases:
        w13_w, w2_w, w13_s, w2_s, w13_ref, w2_ref = prepare_moe_weights(e, hidden, inter, qm, gen, dev)
        for pattern in ("uniform", "all_expert0", "multi_chunk", "skew_ovf"):
            if pattern == "multi_chunk":
                tokens, tk = 140, 8
                # k = 8 unique experts per token
                ids_cpu = torch.arange(e, dtype=torch.int32).unsqueeze(0).expand(tokens, e).contiguous()
                w_cpu = torch.full((tokens, tk), 1.0 / tk, dtype=torch.float32)
            elif pattern == "skew_ovf":
                # t_bucket=256, e=8, tk=2 -> p_cap=192 < 200: 8 tokens overflow p_cap into N-128 tail!
                tokens, tk = 200, 2
                ids_cpu = torch.tensor([[0, 3]] * tokens, dtype=torch.int32)
                w_cpu = torch.tensor([[0.7, 0.3]] * tokens, dtype=torch.float32)
            elif pattern == "all_expert0":
                tokens, tk = 16, 2
                ids_cpu = torch.tensor([[0, 3]] * tokens, dtype=torch.int32)
                w_cpu = torch.tensor([[0.7, 0.3]] * tokens, dtype=torch.float32)
            else:
                tokens, tk = 16, top_k
                ids_cpu = torch.stack([
                    torch.randperm(e, generator=gen)[:tk].to(torch.int32) for _ in range(tokens)
                ])
                raw_w = torch.rand(tokens, tk, generator=gen) + 0.1
                w_cpu = raw_w / raw_w.sum(dim=-1, keepdim=True)

            x_cpu = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16)
            out = torch.ops.gaudirt._fused_moe_validated(
                x_cpu.to(dev), w13_w, w2_w, w_cpu.to(dev), ids_cpu.to(dev),
                w13_s, w2_s, qm, am, 0, 1
            )
            gaudirt.synchronize()
            ref = cpu_fused_moe_ref(x_cpu, w13_ref, w2_ref, w_cpu, ids_cpu, am)
            max_abs, cos = check_metrics(out, ref, max_lim, cos_lim,
                                         f"fused_moe eager(qm={qm},am={am},{pattern})")
            print(f"[PASS] fused_moe eager qm={qm} am={am} {pattern}: max_abs={max_abs:.2e} cos={cos:.6f}")

    # Compiled FX + 0 warm recompiles after bucket warmup (T=15->9,13 and T=100->65,80).
    for qm, max_lim, cos_lim in ((0, 1.6e-2, 0.999), (1, 3.5e-2, 0.999), (2, 6.5e-2, 0.995)):
        w13_w, w2_w, w13_s, w2_s, w13_ref, w2_ref = prepare_moe_weights(e, hidden, inter, qm, gen, dev)
        mod = compiler.compile(
            FusedMoEMod(w13_w, w2_w, w13_s, w2_s, qm, 0).to(dev),
            dynamic_arg_indices=(0, 1, 2),
        )
        for t_warm in (15, 100):
            xw = torch.randn(t_warm, hidden, generator=gen, dtype=torch.bfloat16)
            iw = torch.stack([torch.randperm(e, generator=gen)[:top_k].to(torch.int32) for _ in range(t_warm)])
            ww = torch.full((t_warm, top_k), 1.0 / top_k, dtype=torch.float32)
            _ = mod(xw.to(dev), ww.to(dev), iw.to(dev))
            gaudirt.synchronize()

        miss0 = gaudirt.recipe_cache_stats()[1]
        for t_test in (9, 13, 65, 80):
            xc = (torch.randn(t_test, hidden, generator=gen) * 0.5).to(torch.bfloat16)
            ic = torch.stack([torch.randperm(e, generator=gen)[:top_k].to(torch.int32) for _ in range(t_test)])
            wc = torch.full((t_test, top_k), 1.0 / top_k, dtype=torch.float32)
            out = mod(xc.to(dev), wc.to(dev), ic.to(dev))
            gaudirt.synchronize()
            ref = cpu_fused_moe_ref(xc, w13_ref, w2_ref, wc, ic, 0)
            check_metrics(out, ref, max_lim, cos_lim, f"fused_moe compiled(qm={qm},T={t_test})")
        miss1 = gaudirt.recipe_cache_stats()[1]
        assert miss1 == miss0, f"fused_moe qm={qm} warm recompile: {miss0}->{miss1}"
        print(f"[PASS] fused_moe compiled qm={qm} zero_warm_recompiles ({miss0}->{miss1})")


class RouterPlusFusedMoEMod(torch.nn.Module):
    def __init__(self, router_w, bias, w13_w, w2_w, top_k):
        super().__init__()
        self.register_buffer("router_w", router_w)
        self.register_buffer("bias", bias)
        self.register_buffer("w13_w", w13_w)
        self.register_buffer("w2_w", w2_w)
        self.top_k = top_k

    def forward(self, x):
        logits = F.linear(x, self.router_w)
        topk_w, topk_ids = torch.ops.gaudirt._moe_router_topk_validated(
            logits, self.bias, self.top_k, 1, True, 1.0
        )
        return torch.ops.gaudirt._fused_moe_validated(
            x, self.w13_w, self.w2_w, topk_w, topk_ids, None, None, 0, 0, 0, 1
        )


def _cpu_router_ref(logits: torch.Tensor, bias: torch.Tensor, top_k: int):
    scores = torch.sigmoid(logits.float())
    vals = scores + bias.float().unsqueeze(0)
    _, ids = torch.topk(vals, k=top_k, dim=-1, largest=True, sorted=True)
    w = scores.gather(-1, ids)
    w = w / torch.clamp(w.sum(dim=-1, keepdim=True), min=1e-20)
    return w, ids


def test_fused_moe_multichunk_and_fused_router(dev):
    gen = torch.Generator().manual_seed(77)
    e_local, hidden, inter, top_k = 12, 256, 128, 4

    # 1. Multi-chunk (12 local experts -> chunks 8 + 4) + ep_rank=1/ep_size=2 across all 3 quant modes.
    for qm, max_lim, cos_lim in ((0, 1.6e-2, 0.999), (1, 3.5e-2, 0.999), (2, 6.5e-2, 0.995)):
        w13_w, w2_w, w13_s, w2_s, w13_ref, w2_ref = prepare_moe_weights(
            e_local, hidden, inter, qm, gen, dev
        )
        for tokens, ep_rank, ep_size in ((5, 0, 1), (40, 0, 1), (5, 1, 2), (40, 1, 2)):
            e_global = e_local * ep_size
            local_begin = ep_rank * e_local
            ids_cpu = torch.stack([
                torch.randperm(e_global, generator=gen)[:top_k].to(torch.int32)
                for _ in range(tokens)
            ])
            raw_w = torch.rand(tokens, top_k, generator=gen) + 0.1
            w_cpu = raw_w / raw_w.sum(dim=-1, keepdim=True)
            x_cpu = (torch.randn(tokens, hidden, generator=gen) * 0.5).to(torch.bfloat16)

            out = torch.ops.gaudirt._fused_moe_validated(
                x_cpu.to(dev), w13_w, w2_w, w_cpu.to(dev), ids_cpu.to(dev),
                w13_s, w2_s, qm, 0, ep_rank, ep_size
            )
            gaudirt.synchronize()
            local_ids = torch.where(
                (ids_cpu >= local_begin) & (ids_cpu < local_begin + e_local),
                ids_cpu - local_begin,
                torch.full_like(ids_cpu, -1),
            )
            ref = cpu_fused_moe_ref(x_cpu, w13_ref, w2_ref, w_cpu, local_ids, 0)
            max_abs, cos = check_metrics(
                out, ref, max_lim, cos_lim,
                f"multichunk_moe(qm={qm},T={tokens},ep={ep_rank}/{ep_size})",
            )
            print(
                f"[PASS] multichunk qm={qm} T={tokens} ep={ep_rank}/{ep_size}: "
                f"max_abs={max_abs:.2e} cos={cos:.6f}"
            )

    # 2. Combined compiled Router + FusedMoE: router must stay fused in BucketProgram (absent from schedule_summary).
    w13_w, w2_w, _, _, w13_ref, w2_ref = prepare_moe_weights(e_local, hidden, inter, 0, gen, dev)
    router_w_cpu = (torch.randn(e_local, hidden, generator=gen) / math.sqrt(hidden) * 2.0).to(torch.bfloat16)
    # Use well-spaced bias margins so top-k boundaries avoid ties.
    bias_cpu = torch.linspace(-0.2, 0.2, e_local, dtype=torch.float32)

    mod = compiler.compile(
        RouterPlusFusedMoEMod(
            router_w_cpu.to(dev), bias_cpu.to(dev), w13_w, w2_w, top_k
        ).to(dev),
        dynamic_arg_indices=(0,),
    )

    for t_warm in (1, 15, 64):
        xw = (torch.randn(t_warm, hidden, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        _ = mod(xw)
        gaudirt.synchronize()

    assert mod._gaudirt_last_execution is None and getattr(mod, "_gaudirt_last_program", None) is not None, (
        f"Router + FusedMoE must fuse into a single unsegmented BucketProgram, got {mod._gaudirt_last_execution}"
    )
    sched_kinds = ["program"]

    miss0 = gaudirt.recipe_cache_stats()[1]
    for t_test in (9, 40):
        # Pick inputs whose sigmoid+bias top-k scores have a clean margin to exclude FP tie sensitivity.
        for _ in range(16):
            xc = (torch.randn(t_test, hidden, generator=gen) * 0.5).to(torch.bfloat16)
            logits_cpu = F.linear(xc.float(), router_w_cpu.float())
            vals = torch.sigmoid(logits_cpu) + bias_cpu.unsqueeze(0)
            s_vals, _ = torch.sort(vals, dim=-1, descending=True)
            if float((s_vals[:, top_k - 1] - s_vals[:, top_k]).min().item()) > 2e-2:
                break
        out = mod(xc.to(dev))
        gaudirt.synchronize()
        w_ref, ids_ref = _cpu_router_ref(F.linear(xc.float(), router_w_cpu.float()), bias_cpu, top_k)
        ref = cpu_fused_moe_ref(xc, w13_ref, w2_ref, w_ref, ids_ref, 0)
        max_abs, cos = check_metrics(out, ref, 1.6e-2, 0.999, f"fused_router_moe(T={t_test})")
        print(f"[PASS] fused_router_moe compiled T={t_test}: max_abs={max_abs:.2e} cos={cos:.6f}")

    miss1 = gaudirt.recipe_cache_stats()[1]
    assert miss1 == miss0, f"fused_router_moe warm recompile: {miss0}->{miss1}"
    print(f"[PASS] fused_router_moe schedule={sched_kinds} zero_warm_recompiles ({miss0}->{miss1})")


def main():
    gaudirt.initialize(hbm_bytes=512 * 1024**2)
    dev = torch.device("gaudirt:0")
    test_rms_norm_gated(dev)
    test_mxfp4_linear(dev)
    test_fused_moe(dev)
    test_fused_moe_multichunk_and_fused_router(dev)
    print("ALL fused_moe_quant_smoke checks PASSED")


if __name__ == "__main__":
    main()
