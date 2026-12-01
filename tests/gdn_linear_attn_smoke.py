import math
import torch
import torch.nn.functional as F

import gaudirt
from gaudirt import compiler


def cpu_causal_conv1d_fn_ref(x: torch.Tensor, conv_state: torch.Tensor, weight_t: torch.Tensor,
                              bias, query_start_loc: torch.Tensor, cache_indices: torch.Tensor,
                              has_initial_state: torch.Tensor, apply_silu: bool, pad_slot_id: int):
    xf = x.float()
    state = conv_state.float().clone()
    wt = weight_t.float()  # [W, D]
    bf = bias.float() if bias is not None else None
    w, d = wt.shape
    state_len = state.shape[2]
    hist_len = w - 1
    hist_off = state_len - hist_len
    out = torch.empty_like(xf)
    bsz = int(cache_indices.shape[0])

    for b in range(bsz):
        s = int(query_start_loc[b].item())
        e = int(query_start_loc[b + 1].item())
        slot = int(cache_indices[b].item())
        valid_slot = (0 <= slot < state.shape[0] and slot != pad_slot_id)
        if not valid_slot:
            out[s:e] = 0.0
            continue
        use_init = bool(int(has_initial_state[b].item()) != 0)
        hist = state[slot, :, hist_off:].clone() if use_init else torch.zeros(d, hist_len, dtype=torch.float32)

        seq_len = max(0, e - s)
        for t in range(s, e):
            cur = xf[t]
            win = torch.cat([hist, cur.unsqueeze(-1)], dim=-1) if hist_len > 0 else cur.unsqueeze(-1)  # [D, W]
            acc = (win * wt.t()).sum(dim=-1)
            if bf is not None:
                acc = acc + bf
            if apply_silu:
                acc = F.silu(acc)
            out[t] = acc
            if hist_len > 0:
                hist = torch.cat([hist[:, 1:], cur.unsqueeze(-1)], dim=-1)

        if valid_slot and state_len > 0 and seq_len > 0:
            if seq_len >= state_len:
                state[slot] = xf[e - state_len:e].t()
            else:
                keep = state_len - seq_len
                old = state[slot, :, seq_len:].clone() if use_init else torch.zeros(d, keep, dtype=torch.float32)
                state[slot, :, :keep] = old
                state[slot, :, keep:] = xf[s:e].t()

    return out, state


def cpu_causal_conv1d_update_ref(x: torch.Tensor, conv_state: torch.Tensor, weight_t: torch.Tensor,
                                  bias, state_indices: torch.Tensor, apply_silu: bool, pad_slot_id: int):
    xf = x.float()
    state = conv_state.float().clone()
    wt = weight_t.float()
    bf = bias.float() if bias is not None else None
    w, d = wt.shape
    state_len = state.shape[2]
    hist_len = w - 1
    hist_off = state_len - hist_len
    out = torch.empty_like(xf)

    for b in range(xf.shape[0]):
        slot = int(state_indices[b].item())
        valid_slot = (0 <= slot < state.shape[0] and slot != pad_slot_id)
        if not valid_slot:
            out[b] = 0.0
            continue
        hist = state[slot, :, hist_off:].clone() if hist_len > 0 else torch.zeros(d, hist_len, dtype=torch.float32)
        cur = xf[b]
        win = torch.cat([hist, cur.unsqueeze(-1)], dim=-1) if hist_len > 0 else cur.unsqueeze(-1)
        acc = (win * wt.t()).sum(dim=-1)
        if bf is not None:
            acc = acc + bf
        if apply_silu:
            acc = F.silu(acc)
        out[b] = acc
        if valid_slot and state_len > 0:
            if state_len > 1:
                state[slot, :, :-1] = state[slot, :, 1:].clone()
            state[slot, :, -1] = cur

    return out, state


def cpu_gdn_recurrent_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                          a_or_g: torch.Tensor, b_or_beta: torch.Tensor,
                          A_log, dt_bias, query_start_loc: torch.Tensor,
                          cache_indices: torch.Tensor, has_initial_state: torch.Tensor,
                          ssm_state: torch.Tensor, q_scale: float):
    qf = q.float()
    kf = k.float()
    vf = v.float()
    agf = a_or_g.float()
    bbf = b_or_beta.float()
    state = ssm_state.float().clone()
    _, h, k_dim = qf.shape
    _, hv, v_dim = vf.shape
    group = hv // h
    fuse_gating = A_log is not None
    if fuse_gating:
        a_exp = torch.exp(A_log.float())
        dtb = dt_bias.float()

    out = torch.empty(qf.shape[0], hv, v_dim, dtype=torch.float32)
    bsz = int(cache_indices.shape[0])

    for b in range(bsz):
        s = int(query_start_loc[b].item())
        e = int(query_start_loc[b + 1].item())
        slot = int(cache_indices[b].item())
        if slot < 0 or slot >= ssm_state.shape[0]:
            out[s:e] = 0.0
            continue
        use_init = bool(int(has_initial_state[b].item()) != 0)
        h_mat = state[slot].clone() if use_init else torch.zeros(hv, v_dim, k_dim, dtype=torch.float32)
        for t in range(s, e):
            for hv_idx in range(hv):
                hqk = hv_idx // group
                qt = qf[t, hqk]
                kt = kf[t, hqk]
                vt = vf[t, hv_idx]
                qt = qt * torch.rsqrt((qt * qt).sum() + 1e-6) * q_scale
                kt = kt * torch.rsqrt((kt * kt).sum() + 1e-6)
                if fuse_gating:
                    g = -a_exp[hv_idx] * F.softplus(agf[t, hv_idx] + dtb[hv_idx], beta=1.0, threshold=20.0)
                    beta = torch.sigmoid(bbf[t, hv_idx])
                else:
                    g = agf[t, hv_idx]
                    beta = bbf[t, hv_idx]
                decay = torch.exp(g)
                h_hv = h_mat[hv_idx] * decay
                kv_mem = torch.matmul(h_hv, kt)
                delta = (vt - kv_mem) * beta
                h_hv = h_hv + torch.outer(delta, kt)
                h_mat[hv_idx] = h_hv
                out[t, hv_idx] = torch.matmul(h_hv, qt)
        state[slot] = h_mat

    return out, state


def check_metrics(got: torch.Tensor, ref: torch.Tensor, max_abs_lim: float, cos_lim: float, tag: str):
    gf = got.cpu().float().reshape(-1)
    rf = ref.cpu().float().reshape(-1)
    max_abs = (gf - rf).abs().max().item()
    cos = F.cosine_similarity(gf.unsqueeze(0), rf.unsqueeze(0)).item()
    assert max_abs <= max_abs_lim, f"{tag}: max_abs={max_abs:.6e} > {max_abs_lim}"
    assert cos >= cos_lim, f"{tag}: cosine={cos:.6f} < {cos_lim}"
    return max_abs, cos


def assert_untouched_zero_diff(pool_dev: torch.Tensor, pool_init_cpu: torch.Tensor, active_slots, tag: str):
    pool_cpu = pool_dev.cpu()
    mask = torch.ones(pool_cpu.shape[0], dtype=torch.bool)
    for sl in active_slots:
        if 0 <= sl < pool_cpu.shape[0]:
            mask[sl] = False
    diff = (pool_cpu[mask].float() - pool_init_cpu[mask].float()).abs().max().item()
    assert diff == 0.0, f"{tag}: untouched slot modified! max_abs={diff}"


class CompiledConvFn(torch.nn.Module):
    def __init__(self, weight_t, bias, conv_state, apply_silu: bool, pad_slot_id: int):
        super().__init__()
        self.register_buffer("weight_t", weight_t)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None
        self.register_buffer("conv_state", conv_state)
        self.apply_silu = apply_silu
        self.pad_slot_id = pad_slot_id

    def forward(self, x, query_start_loc, cache_indices, has_initial_state):
        return torch.ops.gaudirt._causal_conv1d_fn_validated(
            x, self.conv_state, self.weight_t, self.bias,
            query_start_loc, cache_indices, has_initial_state,
            self.apply_silu, self.pad_slot_id
        )


class CompiledGDNPrefillAndDecodeStep(torch.nn.Module):
    def __init__(self, A_log, dt_bias, ssm_state, q_scale: float):
        super().__init__()
        if A_log is not None:
            self.register_buffer("A_log", A_log)
            self.register_buffer("dt_bias", dt_bias)
        else:
            self.A_log = None
            self.dt_bias = None
        self.register_buffer("ssm_state", ssm_state)
        self.q_scale = q_scale

    def forward(self, q, k, v, a, b, query_start_loc, cache_indices, has_initial_state):
        return torch.ops.gaudirt._gdn_recurrent_validated(
            q, k, v, a, b, self.A_log, self.dt_bias,
            query_start_loc, cache_indices, has_initial_state,
            self.ssm_state, self.q_scale
        )


class CompiledDecodeBlock(torch.nn.Module):
    def __init__(self, weight_t, bias, conv_state, A_log, dt_bias, ssm_state, q_scale: float, pad_slot_id: int):
        super().__init__()
        self.register_buffer("weight_t", weight_t)
        self.register_buffer("bias", bias)
        self.register_buffer("conv_state", conv_state)
        self.register_buffer("A_log", A_log)
        self.register_buffer("dt_bias", dt_bias)
        self.register_buffer("ssm_state", ssm_state)
        self.q_scale = q_scale
        self.pad_slot_id = pad_slot_id

    def forward(self, conv_x, state_indices, q, k, v, a, b, query_start_loc, has_initial_state):
        conv_out = torch.ops.gaudirt._causal_conv1d_update_validated(
            conv_x, self.conv_state, self.weight_t, self.bias, state_indices, True, self.pad_slot_id
        )
        gdn_out = torch.ops.gaudirt._gdn_recurrent_validated(
            q, k, v, a, b, self.A_log, self.dt_bias,
            query_start_loc, state_indices, has_initial_state, self.ssm_state, self.q_scale
        )
        return conv_out, gdn_out


def test_eager_ops(dev):
    gen = torch.Generator().manual_seed(101)
    num_slots, d, w, s_len, pad_slot = 16, 128, 4, 4, 15
    wt_cpu = (torch.randn(w, d, generator=gen) * 0.3).to(torch.bfloat16)
    b_cpu = (torch.randn(d, generator=gen) * 0.1).to(torch.float32)
    init_state_cpu = (torch.randn(num_slots, d, s_len, generator=gen) * 0.2).to(torch.bfloat16)

    # Eager varlen conv1d_fn including mixed seq_lens (3, 1, 5, 2) + pad_slot.
    qsl_cpu = torch.tensor([0, 3, 4, 9, 11], dtype=torch.int32)
    cidx_cpu = torch.tensor([2, pad_slot, 7, -1], dtype=torch.int32)
    has_init_cpu = torch.tensor([1, 1, 0, 1], dtype=torch.int32)
    x_cpu = (torch.randn(11, d, generator=gen) * 0.5).to(torch.bfloat16)

    for apply_silu in (True, False):
        st_dev = init_state_cpu.clone().to(dev)
        out = torch.ops.gaudirt._causal_conv1d_fn_validated(
            x_cpu.to(dev), st_dev, wt_cpu.to(dev), b_cpu.to(dev),
            qsl_cpu.to(dev), cidx_cpu.to(dev), has_init_cpu.to(dev), apply_silu, pad_slot
        )
        gaudirt.synchronize()
        ref_out, ref_st = cpu_causal_conv1d_fn_ref(
            x_cpu, init_state_cpu, wt_cpu, b_cpu, qsl_cpu, cidx_cpu, has_init_cpu, apply_silu, pad_slot
        )
        check_metrics(out, ref_out, 1.6e-2, 0.999, f"eager conv1d_fn(silu={apply_silu})")
        assert_untouched_zero_diff(st_dev, init_state_cpu, [2, 7], f"conv1d_fn untouched(silu={apply_silu})")
        check_metrics(st_dev.cpu()[[2, 7]], ref_st[[2, 7]], 1.6e-2, 0.999, "conv1d_fn active state")

    # Eager gdn_recurrent: fused gating vs unfused gating, f32 vs bf16 state.
    # gdn_recurrent has no separate pad_slot_id arg (SGLang PAD_SLOT_ID == -1);
    # verify both negative (-1) and >= num_slots entries leave all other slots untouched.
    cidx_gdn_cpu = torch.tensor([2, -1, 7, num_slots + 3], dtype=torch.int32)
    h, hv, k_dim, v_dim = 4, 8, 32, 64
    q_scale = k_dim ** -0.5
    for fuse_gating in (True, False):
        for st_dtype in (torch.float32, torch.bfloat16):
            ssm_init = (torch.randn(num_slots, hv, v_dim, k_dim, generator=gen) * 0.1).to(st_dtype)
            ssm_dev = ssm_init.clone().to(dev)
            qc = (torch.randn(11, h, k_dim, generator=gen) * 0.5).to(torch.bfloat16)
            kc = (torch.randn(11, h, k_dim, generator=gen) * 0.5).to(torch.bfloat16)
            vc = (torch.randn(11, hv, v_dim, generator=gen) * 0.5).to(torch.bfloat16)
            if fuse_gating:
                ac = (torch.randn(11, hv, generator=gen) * 0.5).to(torch.bfloat16)
                bc = (torch.randn(11, hv, generator=gen) * 0.5).to(torch.bfloat16)
                alog = torch.randn(hv, generator=gen, dtype=torch.float32) * 0.3 - 1.0
                dtb = torch.randn(hv, generator=gen, dtype=torch.float32) * 0.2
                alog_d, dtb_d = alog.to(dev), dtb.to(dev)
            else:
                ac = (-torch.rand(11, hv, generator=gen) * 0.5).to(torch.float32)
                bc = torch.sigmoid(torch.randn(11, hv, generator=gen)).to(torch.float32)
                alog, dtb, alog_d, dtb_d = None, None, None, None

            out = torch.ops.gaudirt._gdn_recurrent_validated(
                qc.to(dev), kc.to(dev), vc.to(dev), ac.to(dev), bc.to(dev), alog_d, dtb_d,
                qsl_cpu.to(dev), cidx_gdn_cpu.to(dev), has_init_cpu.to(dev), ssm_dev, q_scale
            )
            gaudirt.synchronize()
            ref_out, ref_ssm = cpu_gdn_recurrent_ref(
                qc, kc, vc, ac, bc, alog, dtb, qsl_cpu, cidx_gdn_cpu, has_init_cpu, ssm_init, q_scale
            )
            check_metrics(out, ref_out, 1.6e-2, 0.999, f"eager gdn(fuse={fuse_gating},st={st_dtype})")
            assert_untouched_zero_diff(ssm_dev, ssm_init, [2, 7], f"gdn untouched(fuse={fuse_gating},st={st_dtype})")
            check_metrics(ssm_dev.cpu()[[2, 7]], ref_ssm[[2, 7]], 1.6e-2, 0.999, "gdn active state")

    print("[PASS] eager causal_conv1d_fn + gdn_recurrent (states & untouched slots)")


def test_compiled_b_alloc_zero_recompiles(dev):
    """Verify gdn_ops.cpp b_alloc fix: warming B=16 lets B=12 run with 0 warm recompiles."""
    gen = torch.Generator().manual_seed(202)
    num_slots, d, w, s_len = 32, 128, 4, 3
    h, hv, k_dim, v_dim = 4, 8, 32, 64
    q_scale = k_dim ** -0.5

    wt_d = (torch.randn(w, d, generator=gen) * 0.3).to(torch.bfloat16).to(dev)
    b_d = (torch.randn(d, generator=gen) * 0.1).to(torch.float32).to(dev)
    conv_state = torch.zeros(num_slots, d, s_len, dtype=torch.bfloat16, device=dev)
    conv_mod = compiler.compile(
        CompiledConvFn(wt_d, b_d, conv_state, True, -1).to(dev),
        dynamic_arg_indices=(0, 1, 2, 3),
    )

    alog_d = (torch.randn(hv, generator=gen, dtype=torch.float32) * 0.3 - 1.0).to(dev)
    dtb_d = (torch.randn(hv, generator=gen, dtype=torch.float32) * 0.2).to(dev)
    ssm_state = torch.zeros(num_slots, hv, v_dim, k_dim, dtype=torch.float32, device=dev)
    gdn_mod = compiler.compile(
        CompiledGDNPrefillAndDecodeStep(alog_d, dtb_d, ssm_state, q_scale).to(dev),
        dynamic_arg_indices=(0, 1, 2, 3, 4, 5, 6, 7),
    )

    def make_batch(bsz: int, total_t: int):
        # Uniform split >= 1 token per seq.
        base = total_t // bsz
        rem = total_t % bsz
        lens = [base + (1 if i < rem else 0) for i in range(bsz)]
        qsl = [0]
        for l in lens:
            qsl.append(qsl[-1] + l)
        return (
            torch.tensor(qsl, dtype=torch.int32, device=dev),
            torch.arange(bsz, dtype=torch.int32, device=dev),
            torch.zeros(bsz, dtype=torch.int32, device=dev),
        )

    # Prewarm bucket T=32, B=16.
    qsl16, cidx16, init16 = make_batch(16, 32)
    _ = conv_mod(torch.randn(32, d, dtype=torch.bfloat16).to(dev), qsl16, cidx16, init16)
    _ = gdn_mod(
        torch.randn(32, h, k_dim, dtype=torch.bfloat16).to(dev),
        torch.randn(32, h, k_dim, dtype=torch.bfloat16).to(dev),
        torch.randn(32, hv, v_dim, dtype=torch.bfloat16).to(dev),
        torch.randn(32, hv, dtype=torch.bfloat16).to(dev),
        torch.randn(32, hv, dtype=torch.bfloat16).to(dev),
        qsl16, cidx16, init16,
    )
    gaudirt.synchronize()

    # Now run B=12 (same B bucket 16, T=24 inside T bucket 32). Must trigger 0 warm recompiles!
    miss_before = gaudirt.recipe_cache_stats()[1]
    qsl12, cidx12, init12 = make_batch(12, 24)
    _ = conv_mod(torch.randn(24, d, dtype=torch.bfloat16).to(dev), qsl12, cidx12, init12)
    _ = gdn_mod(
        torch.randn(24, h, k_dim, dtype=torch.bfloat16).to(dev),
        torch.randn(24, h, k_dim, dtype=torch.bfloat16).to(dev),
        torch.randn(24, hv, v_dim, dtype=torch.bfloat16).to(dev),
        torch.randn(24, hv, dtype=torch.bfloat16).to(dev),
        torch.randn(24, hv, dtype=torch.bfloat16).to(dev),
        qsl12, cidx12, init12,
    )
    gaudirt.synchronize()
    miss_after = gaudirt.recipe_cache_stats()[1]
    assert miss_after == miss_before, f"b_alloc warm recompile detected: {miss_before}->{miss_after}"
    print(f"[PASS] compiled conv1d_fn + gdn_recurrent B=16->B=12 zero_warm_recompiles ({miss_before}->{miss_after})")


def test_long_horizon_128_decode(dev):
    """Run varlen prefill + 128-step compiled decode for B=1, 8, 16 with exact sentinel isolation."""
    gen = torch.Generator().manual_seed(303)
    num_slots, d, w, s_len, pad_slot = 64, 128, 4, 3, -1
    h, hv, k_dim, v_dim = 4, 8, 32, 64
    q_scale = k_dim ** -0.5

    for bsz in (1, 8, 16):
        wt_cpu = (torch.randn(w, d, generator=gen) * 0.25).to(torch.bfloat16)
        b_cpu = (torch.randn(d, generator=gen) * 0.05).to(torch.float32)
        alog_cpu = torch.randn(hv, generator=gen, dtype=torch.float32) * 0.2 - 1.5
        dtb_cpu = torch.randn(hv, generator=gen, dtype=torch.float32) * 0.1

        # Distinct sentinel noise in every slot; active slots will be updated, inactive must stay exact!
        conv_init = (torch.randn(num_slots, d, s_len, generator=gen) * 0.3).to(torch.bfloat16)
        ssm_init = (torch.randn(num_slots, hv, v_dim, k_dim, generator=gen) * 0.1).to(torch.float32)
        conv_dev = conv_init.clone().to(dev)
        ssm_dev = ssm_init.clone().to(dev)

        active_slots = [(i * 3 + 1) % 60 for i in range(bsz)]
        state_idx_cpu = torch.tensor(active_slots, dtype=torch.int32)
        has_init_cpu = torch.ones(bsz, dtype=torch.int32)

        # Prefill 2 tokens per request first (eager) so states start meaningfully populated.
        prefill_t = bsz * 2
        qsl_pf = torch.arange(0, prefill_t + 1, 2, dtype=torch.int32)
        x_pf = (torch.randn(prefill_t, d, generator=gen) * 0.3).to(torch.bfloat16)
        c_pf = torch.ops.gaudirt._causal_conv1d_fn_validated(
            x_pf.to(dev), conv_dev, wt_cpu.to(dev), b_cpu.to(dev),
            qsl_pf.to(dev), state_idx_cpu.to(dev), torch.zeros(bsz, dtype=torch.int32, device=dev),
            True, pad_slot,
        )
        _, conv_ref = cpu_causal_conv1d_fn_ref(
            x_pf, conv_init, wt_cpu, b_cpu, qsl_pf, state_idx_cpu, torch.zeros(bsz, dtype=torch.int32), True, pad_slot
        )

        q_pf = (torch.randn(prefill_t, h, k_dim, generator=gen) * 0.3).to(torch.bfloat16)
        k_pf = (torch.randn(prefill_t, h, k_dim, generator=gen) * 0.3).to(torch.bfloat16)
        v_pf = (torch.randn(prefill_t, hv, v_dim, generator=gen) * 0.3).to(torch.bfloat16)
        a_pf = (torch.randn(prefill_t, hv, generator=gen) * 0.2).to(torch.bfloat16)
        b_pf = (torch.randn(prefill_t, hv, generator=gen) * 0.2).to(torch.bfloat16)
        _ = torch.ops.gaudirt._gdn_recurrent_validated(
            q_pf.to(dev), k_pf.to(dev), v_pf.to(dev), a_pf.to(dev), b_pf.to(dev),
            alog_cpu.to(dev), dtb_cpu.to(dev),
            qsl_pf.to(dev), state_idx_cpu.to(dev), torch.zeros(bsz, dtype=torch.int32, device=dev),
            ssm_dev, q_scale,
        )
        _, ssm_ref = cpu_gdn_recurrent_ref(
            q_pf, k_pf, v_pf, a_pf, b_pf, alog_cpu, dtb_cpu,
            qsl_pf, state_idx_cpu, torch.zeros(bsz, dtype=torch.int32), ssm_init, q_scale,
        )
        gaudirt.synchronize()

        decode_mod = compiler.compile(
            CompiledDecodeBlock(
                wt_cpu.to(dev), b_cpu.to(dev), conv_dev,
                alog_cpu.to(dev), dtb_cpu.to(dev), ssm_dev,
                q_scale, pad_slot,
            ).to(dev),
            dynamic_arg_indices=(0, 1, 2, 3, 4, 5, 6, 7, 8),
        )

        qsl_dec = torch.arange(0, bsz + 1, dtype=torch.int32).to(dev)
        sidx_d = state_idx_cpu.to(dev)
        hinit_d = has_init_cpu.to(dev)

        miss0 = None
        last_gdn_out, last_gdn_ref = None, None
        for step in range(128):
            cx = (torch.randn(bsz, d, generator=gen) * 0.3).to(torch.bfloat16)
            qd = (torch.randn(bsz, h, k_dim, generator=gen) * 0.3).to(torch.bfloat16)
            kd = (torch.randn(bsz, h, k_dim, generator=gen) * 0.3).to(torch.bfloat16)
            vd = (torch.randn(bsz, hv, v_dim, generator=gen) * 0.3).to(torch.bfloat16)
            ad = (torch.randn(bsz, hv, generator=gen) * 0.2).to(torch.bfloat16)
            bd = (torch.randn(bsz, hv, generator=gen) * 0.2).to(torch.bfloat16)

            c_out, g_out = decode_mod(
                cx.to(dev), sidx_d, qd.to(dev), kd.to(dev), vd.to(dev), ad.to(dev), bd.to(dev),
                qsl_dec, hinit_d,
            )
            gaudirt.synchronize()
            if step == 0:
                miss0 = gaudirt.recipe_cache_stats()[1]

            c_ref, conv_ref = cpu_causal_conv1d_update_ref(
                cx, conv_ref, wt_cpu, b_cpu, state_idx_cpu, True, pad_slot
            )
            g_ref, ssm_ref = cpu_gdn_recurrent_ref(
                qd, kd, vd, ad, bd, alog_cpu, dtb_cpu,
                qsl_dec.cpu(), state_idx_cpu, has_init_cpu, ssm_ref, q_scale,
            )
            last_gdn_out, last_gdn_ref = g_out, g_ref

        miss1 = gaudirt.recipe_cache_stats()[1]
        assert miss1 == miss0, f"B={bsz} 128-step decode warm recompile: {miss0}->{miss1}"
        max_abs, cos = check_metrics(last_gdn_out, last_gdn_ref, 1.6e-2, 0.999,
                                     f"128-step decode out(B={bsz})")
        assert_untouched_zero_diff(conv_dev, conv_init, active_slots, f"128-step conv untouched(B={bsz})")
        assert_untouched_zero_diff(ssm_dev, ssm_init, active_slots, f"128-step ssm untouched(B={bsz})")
        check_metrics(ssm_dev.cpu()[active_slots], ssm_ref[active_slots], 1.6e-2, 0.999,
                      f"128-step ssm active(B={bsz})")
        print(f"[PASS] 128-step GDN decode B={bsz}: max_abs={max_abs:.2e} cos={cos:.6f} untouched_diff=0.0 recompiles={miss0}->{miss1}")


def test_mamba_slot_ops(dev):
    """Verify vectorized _mamba_slot_clear_ and _mamba_slot_copy_ (overlap, -1 ignore, aligned/unaligned, 0 recompiles)."""
    gen = torch.Generator().manual_seed(404)

    configs = [
        # (name, shape, dtype) — aligned parallel_layers=1 vs unaligned parallel_layers=0
        ("aligned_bf16", (4, 128, 32, 3), torch.bfloat16),
        ("aligned_f32", (4, 128, 8, 16, 8), torch.float32),
        ("unaligned_bf16", (3, 30, 48), torch.bfloat16),
        ("unaligned_f32", (3, 30, 12, 4), torch.float32),
    ]

    for tag, shape, dtype in configs:
        num_slots = shape[1]
        init = (torch.randn(*shape, generator=gen) * 0.5).to(dtype)
        state = init.clone().to(dev)

        clear_ids = torch.tensor([-1, 3, 17, -1, 5], dtype=torch.int32)
        torch.ops.gaudirt._mamba_slot_clear_(state, clear_ids.to(dev))
        gaudirt.synchronize()

        expected = init.clone()
        expected[:, [3, 5, 17]] = 0
        got = state.cpu()
        max_diff = (got - expected).abs().max().item()
        assert max_diff == 0.0, f"{tag} clear_slots diff={max_diff}"

        # Overlapping shift [1,2,3,4]->[2,3,4,5] then swap [10,12]->[12,10].
        src_shift = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        dst_shift = torch.tensor([2, 3, 4, 5], dtype=torch.int32)
        torch.ops.gaudirt._mamba_slot_copy_(state, src_shift.to(dev), dst_shift.to(dev))
        gaudirt.synchronize()

        expected_shift = expected.clone()
        expected_shift[:, dst_shift.long()] = expected[:, src_shift.long()]
        got_shift = state.cpu()
        max_diff_shift = (got_shift - expected_shift).abs().max().item()
        assert max_diff_shift == 0.0, f"{tag} copy overlap shift diff={max_diff_shift}"

        src_swap = torch.tensor([10, 12], dtype=torch.int64)
        dst_swap = torch.tensor([12, 10], dtype=torch.int64)
        torch.ops.gaudirt._mamba_slot_copy_(state, src_swap.to(dev), dst_swap.to(dev))
        gaudirt.synchronize()

        expected_swap = expected_shift.clone()
        expected_swap[:, dst_swap] = expected_shift[:, src_swap]
        got_swap = state.cpu()
        max_diff_swap = (got_swap - expected_swap).abs().max().item()
        assert max_diff_swap == 0.0, f"{tag} copy swap diff={max_diff_swap}"

        # Verify empty/padding robustness on remaining untouched slots [0, 6..9, 13..num_slots-1].
        untouched = [s for s in range(num_slots) if s not in {1, 2, 3, 4, 5, 10, 12, 17}]
        assert (got_swap[:, untouched] - init[:, untouched]).abs().max().item() == 0.0

    # Zero warm recompiles within index bucket 16 across BF16 & FP32 pools.
    state_bf16 = (torch.randn(4, 128, 32, 3, generator=gen)).to(torch.bfloat16).to(dev)
    state_f32 = (torch.randn(4, 128, 8, 16, 8, generator=gen)).to(torch.float32).to(dev)
    for st in (state_bf16, state_f32):
        torch.ops.gaudirt._mamba_slot_clear_(st, torch.arange(12, dtype=torch.int32).to(dev))
        torch.ops.gaudirt._mamba_slot_copy_(
            st, torch.arange(12, dtype=torch.int32).to(dev),
            torch.arange(1, 13, dtype=torch.int32).to(dev),
        )
    gaudirt.synchronize()

    miss0 = gaudirt.recipe_cache_stats()[1]
    for cnt in (3, 7):
        idx_clr = torch.arange(cnt, dtype=torch.int32).to(dev)
        idx_dst = torch.arange(20, 20 + cnt, dtype=torch.int32).to(dev)
        for st in (state_bf16, state_f32):
            torch.ops.gaudirt._mamba_slot_clear_(st, idx_clr)
            torch.ops.gaudirt._mamba_slot_copy_(st, idx_clr, idx_dst)
    gaudirt.synchronize()
    miss1 = gaudirt.recipe_cache_stats()[1]
    assert miss1 == miss0, f"mamba_slot warm recompile: {miss0}->{miss1}"
    print(f"[PASS] mamba_slot_ops (clear/overlap/swap/aligned+unaligned) zero_warm_recompiles ({miss0}->{miss1})")


def test_tp4_singleton_group_cross_segment_reshape(dev):
    """Regression check for TP=4 (num_k_heads // tp == 1) cross-segment split->reshape contiguity."""
    gen = torch.Generator().manual_seed(505)
    num_slots, k_dim, v_dim = 16, 128, 128
    h_qk, h_v = 1, 2  # TP=4 singleton group: z_grp FakeTensor has strides (768, 768, 1) -> non-contiguous reshape
    conv_d = (2 * h_qk * k_dim) + (h_v * v_dim)  # 512
    q_scale = k_dim ** -0.5

    wt_cpu = (torch.randn(4, conv_d, generator=gen) * 0.25).to(torch.bfloat16)
    b_cpu = (torch.randn(conv_d, generator=gen) * 0.05).to(torch.float32)
    alog_cpu = torch.randn(h_v, generator=gen, dtype=torch.float32) * 0.2 - 1.2
    dtb_cpu = torch.randn(h_v, generator=gen, dtype=torch.float32) * 0.1
    conv_init = torch.zeros(num_slots, conv_d, 3, dtype=torch.bfloat16)
    ssm_init = torch.zeros(num_slots, h_v, v_dim, k_dim, dtype=torch.float32)

    wt_d, b_d = wt_cpu.to(dev), b_cpu.to(dev)
    alog_d, dtb_d = alog_cpu.to(dev), dtb_cpu.to(dev)
    conv_dev = conv_init.clone().to(dev)
    ssm_dev = ssm_init.clone().to(dev)

    class TP4GDNBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.h_qk = h_qk
            self.h_v = h_v
            self.k_dim = k_dim
            self.v_dim = v_dim
            self.q_scale = q_scale
            self.register_buffer("wt_d", wt_d)
            self.register_buffer("b_d", b_d)
            self.register_buffer("alog_d", alog_d)
            self.register_buffer("dtb_d", dtb_d)
            self.register_buffer("conv_dev", conv_dev)
            self.register_buffer("ssm_dev", ssm_dev)

        def forward(self, mixed_qkvz, mixed_ba, qsl, cidx, has_init):
            t = mixed_qkvz.shape[0]
            v_per_qk = self.h_v // self.h_qk
            qkvz = mixed_qkvz.reshape(t, self.h_qk, 2 * self.k_dim + 2 * v_per_qk * self.v_dim)
            q_g, k_g, v_g, z_g = torch.split(
                qkvz, [self.k_dim, self.k_dim, v_per_qk * self.v_dim, v_per_qk * self.v_dim], dim=-1
            )
            ba = mixed_ba.reshape(t, self.h_qk, 2 * v_per_qk)
            b_g, a_g = torch.split(ba, [v_per_qk, v_per_qk], dim=-1)
            mixed = torch.cat(
                [q_g.reshape(t, self.h_qk * self.k_dim), k_g.reshape(t, self.h_qk * self.k_dim), v_g.reshape(t, self.h_v * self.v_dim)],
                dim=-1,
            )
            mixed_out = torch.ops.gaudirt._causal_conv1d_fn_validated(
                mixed, self.conv_dev, self.wt_d, self.b_d, qsl, cidx, has_init, True, -1
            )
            q_c, k_c, v_c = torch.split(
                mixed_out, [self.h_qk * self.k_dim, self.h_qk * self.k_dim, self.h_v * self.v_dim], dim=-1
            )
            gdn_out = torch.ops.gaudirt._gdn_recurrent_validated(
                q_c.reshape(t, self.h_qk, self.k_dim),
                k_c.reshape(t, self.h_qk, self.k_dim),
                v_c.reshape(t, self.h_v, self.v_dim),
                a_g.reshape(t, self.h_v),
                b_g.reshape(t, self.h_v),
                self.alog_d, self.dtb_d, qsl, cidx, has_init, self.ssm_dev, self.q_scale,
            )
            z = z_g.reshape(t, self.h_v, self.v_dim)
            return (gdn_out * F.silu(z)).reshape(t, -1)

    compiled_tp4 = compiler.compile(TP4GDNBlock().to(dev), dynamic_arg_indices=(0, 1, 2, 3, 4))
    qkvz_cpu = (torch.randn(5, h_qk * 768, generator=gen) * 0.3).to(torch.bfloat16)
    ba_cpu = (torch.randn(5, h_qk * 4, generator=gen) * 0.2).to(torch.bfloat16)
    qsl_cpu = torch.tensor([0, 2, 5], dtype=torch.int32)
    cidx_cpu = torch.tensor([1, 4], dtype=torch.int32)
    hinit_cpu = torch.zeros(2, dtype=torch.int32)

    got = compiled_tp4(qkvz_cpu.to(dev), ba_cpu.to(dev), qsl_cpu.to(dev), cidx_cpu.to(dev), hinit_cpu.to(dev))
    gaudirt.synchronize()

    q_g, k_g, v_g, z_g = qkvz_cpu.reshape(5, h_qk, 768).split([k_dim, k_dim, 2 * v_dim, 2 * v_dim], dim=-1)
    b_g, a_g = ba_cpu.reshape(5, h_qk, 4).split([h_v, h_v], dim=-1)
    mixed_cpu = torch.cat([q_g.reshape(5, -1), k_g.reshape(5, -1), v_g.reshape(5, -1)], dim=-1)
    mixed_ref, _ = cpu_causal_conv1d_fn_ref(
        mixed_cpu, conv_init, wt_cpu, b_cpu, qsl_cpu, cidx_cpu, hinit_cpu, True, -1
    )
    q_r, k_r, v_r = mixed_ref.to(torch.bfloat16).split([h_qk * k_dim, h_qk * k_dim, h_v * v_dim], dim=-1)
    gdn_ref, _ = cpu_gdn_recurrent_ref(
        q_r.reshape(5, h_qk, k_dim), k_r.reshape(5, h_qk, k_dim), v_r.reshape(5, h_v, v_dim),
        a_g.reshape(5, h_v), b_g.reshape(5, h_v),
        alog_cpu, dtb_cpu, qsl_cpu, cidx_cpu, hinit_cpu, ssm_init, q_scale,
    )
    ref = (gdn_ref.to(torch.bfloat16).float() * F.silu(z_g.reshape(5, h_v, v_dim).float())).to(torch.bfloat16).reshape(5, -1)
    check_metrics(got, ref, 1.6e-2, 0.999, "tp4 singleton-group cross-segment z_grp reshape")

    # Also verify genuinely strided 2D SegmentViewKind::feature slice crossing boundary into reshape.
    conv2_dev = torch.zeros(num_slots, conv_d, 3, dtype=torch.bfloat16, device=dev)

    class Strided2DCrossSegmentBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_d = conv_d
            self.h_v = h_v
            self.register_buffer("wt_d", wt_d)
            self.register_buffer("b_d", b_d)
            self.register_buffer("conv2_dev", conv2_dev)

        def forward(self, x2d, qsl, cidx, has_init):
            t = x2d.shape[0]
            s0, s1 = torch.split(x2d, [self.conv_d, self.conv_d], dim=-1)
            c0 = torch.ops.gaudirt._causal_conv1d_fn_validated(
                s0.contiguous(), self.conv2_dev, self.wt_d, self.b_d, qsl, cidx, has_init, True, -1
            )
            return c0.reshape(t, self.h_v, 256) + s1.reshape(t, self.h_v, 256)

    compiled_2d = compiler.compile(Strided2DCrossSegmentBlock().to(dev), dynamic_arg_indices=(0, 1, 2, 3))
    x2d_cpu = (torch.randn(5, 2 * conv_d, generator=gen) * 0.3).to(torch.bfloat16)
    got_2d = compiled_2d(x2d_cpu.to(dev), qsl_cpu.to(dev), cidx_cpu.to(dev), hinit_cpu.to(dev))
    gaudirt.synchronize()
    s0_c, s1_c = x2d_cpu.split([conv_d, conv_d], dim=-1)
    c0_ref, _ = cpu_causal_conv1d_fn_ref(s0_c, conv_init, wt_cpu, b_cpu, qsl_cpu, cidx_cpu, hinit_cpu, True, -1)
    ref_2d = c0_ref.to(torch.bfloat16).reshape(5, h_v, 256) + s1_c.reshape(5, h_v, 256)
    check_metrics(got_2d, ref_2d, 1.6e-2, 0.999, "strided 2D feature-view cross-segment reshape")
    print("[PASS] tp4 singleton-group + strided 2D cross-segment reshape")


def test_chunkwise_wy_and_fused_gdn_attn(dev):
    """Verify Chunkwise WY MME (t_bucket >= 64) multi-seq isolation, pad_slot_id, BF16/FP32 states, and _gdn_attn_validated."""
    gen = torch.Generator().manual_seed(707)

    # 1. Multi-sequence unaligned Chunkwise WY (T=192 -> t_bucket=256, 4 chunks) across K=32,V=64 and K=128,V=128.
    for (h, hv, k_dim, v_dim) in ((4, 8, 32, 64), (4, 8, 128, 128)):
        num_slots, pad_slot = 16, 0
        q_scale = k_dim ** -0.5
        d_total = 2 * h * k_dim + hv * v_dim
        w, s_len = 4, 3

        wt_cpu = (torch.randn(w, d_total, generator=gen) * 0.25).to(torch.float32)
        b_cpu = (torch.randn(d_total, generator=gen) * 0.05).to(torch.float32)
        alog_cpu = torch.randn(hv, generator=gen, dtype=torch.float32) * 0.2 - 1.5
        dtb_cpu = torch.randn(hv, generator=gen, dtype=torch.float32) * 0.1

        # Unaligned boundaries crossing 64-token chunks + pad_slot (0) + negative (-1) + has_init mix:
        # seq 0: [0, 37) slot 2 (init=1)
        # seq 1: [37, 50) slot 0 == pad_slot (must zero out and NOT touch slot 0!)
        # seq 2: [50, 150) slot 5 (init=0, spans chunks 0, 1, 2!)
        # seq 3: [150, 192) slot 9 (init=1)
        qsl_cpu = torch.tensor([0, 37, 50, 150, 192], dtype=torch.int32)
        cidx_cpu = torch.tensor([2, pad_slot, 5, 9], dtype=torch.int32)
        hinit_cpu = torch.tensor([1, 1, 0, 1], dtype=torch.int32)

        x_cpu = (torch.randn(192, d_total, generator=gen) * 0.3).to(torch.bfloat16)
        a_cpu = (torch.randn(192, hv, generator=gen) * 0.3).to(torch.bfloat16)
        b_gate_cpu = (torch.randn(192, hv, generator=gen) * 0.3).to(torch.bfloat16)

        for st_dtype in (torch.float32, torch.bfloat16):
            conv_init = (torch.randn(num_slots, d_total, s_len, generator=gen) * 0.1).to(torch.bfloat16)
            ssm_init = (torch.randn(num_slots, hv, v_dim, k_dim, generator=gen) * 0.1).to(st_dtype)
            conv_dev = gaudirt.mark_static(conv_init.clone().to(dev))
            ssm_dev = gaudirt.mark_static(ssm_init.clone().to(dev))

            got = torch.ops.gaudirt._gdn_attn_validated(
                x_cpu.to(dev), conv_dev, wt_cpu.to(dev), b_cpu.to(dev),
                a_cpu.to(dev), b_gate_cpu.to(dev), alog_cpu.to(dev), dtb_cpu.to(dev),
                qsl_cpu.to(dev), cidx_cpu.to(dev), hinit_cpu.to(dev), ssm_dev,
                h, hv, k_dim, v_dim, True, pad_slot, False, q_scale,
            )
            gaudirt.synchronize()

            c_ref, c_st_ref = cpu_causal_conv1d_fn_ref(
                x_cpu, conv_init, wt_cpu, b_cpu, qsl_cpu, cidx_cpu, hinit_cpu, True, pad_slot
            )
            qr, kr, vr = c_ref.to(torch.bfloat16).split([h * k_dim, h * k_dim, hv * v_dim], dim=-1)
            # In cpu_gdn_recurrent_ref, negative slots are skipped; map pad_slot -> -1 for ref comparison
            cidx_ref = torch.tensor([2, -1, 5, 9], dtype=torch.int32)
            g_ref, s_st_ref = cpu_gdn_recurrent_ref(
                qr.reshape(192, h, k_dim), kr.reshape(192, h, k_dim), vr.reshape(192, hv, v_dim),
                a_cpu, b_gate_cpu, alog_cpu, dtb_cpu, qsl_cpu, cidx_ref, hinit_cpu, ssm_init, q_scale,
            )
            st_tol = 2.0e-2 if st_dtype == torch.float32 else 3.2e-2
            max_abs, cos = check_metrics(got, g_ref, 2.0e-2, 0.9995,
                                         f"WY gdn_attn T=192(K={k_dim},st={st_dtype})")
            check_metrics(conv_dev.cpu()[[2, 5, 9]], c_st_ref[[2, 5, 9]], 1.6e-2, 0.999, "WY conv state")
            check_metrics(ssm_dev.cpu()[[2, 5, 9]], s_st_ref[[2, 5, 9]], st_tol, 0.9995, "WY ssm state")
            assert_untouched_zero_diff(conv_dev, conv_init, [2, 5, 9], "WY conv untouched (incl pad_slot)")
            assert_untouched_zero_diff(ssm_dev, ssm_init, [2, 5, 9], "WY ssm untouched (incl pad_slot)")
            print(f"[PASS] Chunkwise WY T=192 K={k_dim} V={v_dim} st={st_dtype}: max_abs={max_abs:.2e} cos={cos:.6f}")

    # 2. Compiled _gdn_attn_validated (prefill WY T=192->160 zero warm recompiles + decode B=2).
    h, hv, k_dim, v_dim = 4, 8, 128, 128
    d_total = 2 * h * k_dim + hv * v_dim
    num_slots, w, s_len, pad_slot = 16, 4, 3, 0
    q_scale = k_dim ** -0.5
    wt_d = gaudirt.mark_static((torch.randn(w, d_total, generator=gen) * 0.25).to(torch.float32).to(dev))
    b_d = gaudirt.mark_static((torch.randn(d_total, generator=gen) * 0.05).to(torch.float32).to(dev))
    alog_d = gaudirt.mark_static((torch.randn(hv, generator=gen, dtype=torch.float32) * 0.2 - 1.5).to(dev))
    dtb_d = gaudirt.mark_static((torch.randn(hv, generator=gen, dtype=torch.float32) * 0.1).to(dev))
    conv_dev = gaudirt.mark_static(torch.zeros(num_slots, d_total, s_len, dtype=torch.bfloat16, device=dev))
    ssm_dev = gaudirt.mark_static(torch.zeros(num_slots, hv, v_dim, k_dim, dtype=torch.float32, device=dev))

    class FusedGDNAttnMod(torch.nn.Module):
        def __init__(self, is_decode: bool):
            super().__init__()
            self.register_buffer("conv_dev", conv_dev)
            self.register_buffer("wt_d", wt_d)
            self.register_buffer("b_d", b_d)
            self.register_buffer("alog_d", alog_d)
            self.register_buffer("dtb_d", dtb_d)
            self.register_buffer("ssm_dev", ssm_dev)
            self.h = int(h)
            self.hv = int(hv)
            self.k_dim = int(k_dim)
            self.v_dim = int(v_dim)
            self.pad_slot = int(pad_slot)
            self.is_decode = bool(is_decode)
            self.q_scale = float(q_scale)

        def forward(self, mixed_qkv, a, b, qsl, cidx, has_init):
            return torch.ops.gaudirt._gdn_attn_validated(
                mixed_qkv, self.conv_dev, self.wt_d, self.b_d, a, b, self.alog_d, self.dtb_d,
                qsl, cidx, has_init, self.ssm_dev,
                self.h, self.hv, self.k_dim, self.v_dim, True,
                self.pad_slot, self.is_decode, self.q_scale,
            )

    ext_mod = compiler.compile(FusedGDNAttnMod(False).to(dev), dynamic_arg_indices=(0, 1, 2, 3, 4, 5))
    dec_mod = compiler.compile(FusedGDNAttnMod(True).to(dev), dynamic_arg_indices=(0, 1, 2, 3, 4, 5))

    _ = ext_mod(
        torch.randn(200, d_total, dtype=torch.bfloat16).to(dev),
        torch.randn(200, hv, dtype=torch.bfloat16).to(dev),
        torch.randn(200, hv, dtype=torch.bfloat16).to(dev),
        torch.tensor([0, 100, 200], dtype=torch.int32, device=dev),
        torch.tensor([2, 5], dtype=torch.int32, device=dev),
        torch.zeros(2, dtype=torch.int32, device=dev),
    )
    gaudirt.synchronize()
    miss0 = gaudirt.recipe_cache_stats()[1]
    _ = ext_mod(
        torch.randn(160, d_total, dtype=torch.bfloat16).to(dev),
        torch.randn(160, hv, dtype=torch.bfloat16).to(dev),
        torch.randn(160, hv, dtype=torch.bfloat16).to(dev),
        torch.tensor([0, 100, 160], dtype=torch.int32, device=dev),
        torch.tensor([2, 0], dtype=torch.int32, device=dev),
        torch.zeros(2, dtype=torch.int32, device=dev),
    )
    gaudirt.synchronize()
    assert gaudirt.recipe_cache_stats()[1] == miss0, "compiled WY gdn_attn warm recompile"

    _ = dec_mod(
        torch.randn(2, d_total, dtype=torch.bfloat16).to(dev),
        torch.randn(2, hv, dtype=torch.bfloat16).to(dev),
        torch.randn(2, hv, dtype=torch.bfloat16).to(dev),
        torch.tensor([0, 1, 2], dtype=torch.int32, device=dev),
        torch.tensor([2, 5], dtype=torch.int32, device=dev),
        torch.ones(2, dtype=torch.int32, device=dev),
    )
    gaudirt.synchronize()
    print("[PASS] compiled _gdn_attn_validated WY prefill + decode + zero warm recompiles")

    # 3. Super-graph BucketProgram fusion (static-capacity metadata + rms_norm_gated epilogue -> 1 BucketProgram).
    cap_ext, cap_dec = 128, 128
    ext_qsl_buf = gaudirt.mark_static(torch.full((cap_ext + 1,), -1, dtype=torch.int32, device=dev))
    ext_cidx_buf = gaudirt.mark_static(torch.full((cap_ext,), pad_slot, dtype=torch.int32, device=dev))
    ext_hinit_buf = gaudirt.mark_static(torch.zeros((cap_ext,), dtype=torch.int32, device=dev))
    dec_qsl_buf = gaudirt.mark_static(torch.arange(0, cap_dec + 1, dtype=torch.int32, device="cpu").to(dev))
    dec_cidx_buf = gaudirt.mark_static(torch.full((cap_dec,), pad_slot, dtype=torch.int32, device=dev))
    dec_hinit_buf = gaudirt.mark_static(torch.ones((cap_dec,), dtype=torch.int32, device="cpu").to(dev))
    norm_w = gaudirt.mark_static(torch.ones((hv * v_dim,), dtype=torch.float32, device="cpu").to(dev))

    conv_sg_init = (torch.randn(num_slots, d_total, s_len, generator=gen) * 0.1).to(torch.bfloat16)
    ssm_sg_init = (torch.randn(num_slots, hv, v_dim, k_dim, generator=gen) * 0.1).to(torch.float32)
    conv_sg = gaudirt.mark_static(conv_sg_init.clone().to(dev))
    ssm_sg = gaudirt.mark_static(ssm_sg_init.clone().to(dev))

    class SuperGraphGDNAttnMod(torch.nn.Module):
        def __init__(self, is_decode: bool):
            super().__init__()
            self.register_buffer("conv_sg", conv_sg)
            self.register_buffer("wt_d", wt_d)
            self.register_buffer("b_d", b_d)
            self.register_buffer("alog_d", alog_d)
            self.register_buffer("dtb_d", dtb_d)
            self.register_buffer("ssm_sg", ssm_sg)
            self.register_buffer("norm_w", norm_w)
            self.register_buffer("qsl_buf", dec_qsl_buf if is_decode else ext_qsl_buf)
            self.register_buffer("cidx_buf", dec_cidx_buf if is_decode else ext_cidx_buf)
            self.register_buffer("hinit_buf", dec_hinit_buf if is_decode else ext_hinit_buf)
            self.h = int(h)
            self.hv = int(hv)
            self.k_dim = int(k_dim)
            self.v_dim = int(v_dim)
            self.pad_slot = int(pad_slot)
            self.is_decode = bool(is_decode)
            self.q_scale = float(q_scale)

        def forward(self, mixed_qkv, a, b, z):
            y = torch.ops.gaudirt._gdn_attn_validated(
                mixed_qkv, self.conv_sg, self.wt_d, self.b_d, a, b, self.alog_d, self.dtb_d,
                self.qsl_buf, self.cidx_buf, self.hinit_buf, self.ssm_sg,
                self.h, self.hv, self.k_dim, self.v_dim, True,
                self.pad_slot, self.is_decode, self.q_scale,
            )
            y_flat = y.reshape(mixed_qkv.shape[0], self.hv * self.v_dim)
            return torch.ops.gaudirt.rms_norm_gated(y_flat, z, self.norm_w, 1e-6, 0, 1)

    sg_ext = compiler.compile(SuperGraphGDNAttnMod(False).to(dev), dynamic_arg_indices=(0, 1, 2, 3))
    sg_dec = compiler.compile(SuperGraphGDNAttnMod(True).to(dev), dynamic_arg_indices=(0, 1, 2, 3))

    # Prefill T=192 inside t_bucket=256 (Chunkwise WY in BucketProgram with -1 sentinel qsl).
    qsl_sg_cpu = torch.full((cap_ext + 1,), -1, dtype=torch.int32)
    qsl_sg_cpu[:4] = torch.tensor([0, 70, 130, 192], dtype=torch.int32)
    cidx_sg_cpu = torch.full((cap_ext,), pad_slot, dtype=torch.int32)
    cidx_sg_cpu[:3] = torch.tensor([2, 5, 9], dtype=torch.int32)
    hinit_sg_cpu = torch.zeros((cap_ext,), dtype=torch.int32)
    hinit_sg_cpu[:3] = torch.tensor([1, 0, 1], dtype=torch.int32)
    ext_qsl_buf.copy_(qsl_sg_cpu)
    ext_cidx_buf.copy_(cidx_sg_cpu)
    ext_hinit_buf.copy_(hinit_sg_cpu)

    x_sg = (torch.randn(192, d_total, generator=gen) * 0.3).to(torch.bfloat16)
    a_sg = (torch.randn(192, hv, generator=gen) * 0.3).to(torch.bfloat16)
    b_sg = (torch.randn(192, hv, generator=gen) * 0.3).to(torch.bfloat16)
    z_sg = (torch.randn(192, hv * v_dim, generator=gen) * 0.3).to(torch.bfloat16)
    out_sg = sg_ext(x_sg.to(dev), a_sg.to(dev), b_sg.to(dev), z_sg.to(dev))
    gaudirt.synchronize()
    assert sg_ext._gaudirt_last_execution is None and sg_ext._gaudirt_last_program is not None, (
        "Static-metadata GDN prefill must fuse into a single BucketProgram"
    )
    assert_untouched_zero_diff(conv_sg, conv_sg_init, [2, 5, 9], "SG WY conv untouched")
    assert_untouched_zero_diff(ssm_sg, ssm_sg_init, [2, 5, 9], "SG WY ssm untouched")

    # Decode B=3 inside t_bucket=4 with deliberately dirty slot 7 at dec_cidx_buf[3] to verify row_count masking!
    conv_after_pf = conv_sg.cpu().clone()
    ssm_after_pf = ssm_sg.cpu().clone()
    dec_cidx_cpu = torch.full((cap_dec,), pad_slot, dtype=torch.int32)
    dec_cidx_cpu[:4] = torch.tensor([2, 5, 9, 7], dtype=torch.int32)  # index 3 (slot 7) MUST be masked by row_count=3!
    dec_cidx_buf.copy_(dec_cidx_cpu)
    xd = (torch.randn(3, d_total, generator=gen) * 0.3).to(torch.bfloat16)
    ad = (torch.randn(3, hv, generator=gen) * 0.3).to(torch.bfloat16)
    bd = (torch.randn(3, hv, generator=gen) * 0.3).to(torch.bfloat16)
    zd = (torch.randn(3, hv * v_dim, generator=gen) * 0.3).to(torch.bfloat16)
    _ = sg_dec(xd.to(dev), ad.to(dev), bd.to(dev), zd.to(dev))
    gaudirt.synchronize()
    assert sg_dec._gaudirt_last_execution is None and sg_dec._gaudirt_last_program is not None, (
        "Static-metadata GDN decode must fuse into a single BucketProgram"
    )
    assert_untouched_zero_diff(conv_sg, conv_after_pf, [2, 5, 9], "SG decode row_count conv mask (slot 7 untouched)")
    assert_untouched_zero_diff(ssm_sg, ssm_after_pf, [2, 5, 9], "SG decode row_count ssm mask (slot 7 untouched)")

    # Also verify B=1 (t_bucket=1) decode super-graph keeps row_count live without Synapse tensor pruning!
    _ = sg_dec(xd[:1].to(dev), ad[:1].to(dev), bd[:1].to(dev), zd[:1].to(dev))
    gaudirt.synchronize()
    print("[PASS] SuperGraph BucketProgram _gdn_attn_validated (WY prefill + B=1/B=3 row_count-masked decode)")


def main():
    gaudirt.initialize(hbm_bytes=1024 * 1024**2)
    dev = torch.device("gaudirt:0")
    test_eager_ops(dev)
    test_compiled_b_alloc_zero_recompiles(dev)
    test_long_horizon_128_decode(dev)
    test_mamba_slot_ops(dev)
    test_tp4_singleton_group_cross_segment_reshape(dev)
    test_chunkwise_wy_and_fused_gdn_attn(dev)
    print("ALL gdn_linear_attn_smoke checks PASSED")


if __name__ == "__main__":
    main()
