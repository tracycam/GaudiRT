"""Device smoke tests for generic aten.rms_norm, unflatten/flatten/unbind, in-graph
small-table index_select, and static-shape gaudirt.compile (dynamic_arg_indices=())."""

import gc
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import gaudirt
from gaudirt.compiler import compile as gaudirt_compile


def check_parity(name: str, got: torch.Tensor, ref: torch.Tensor, min_cos: float, max_rel_l2: float):
    g = got.to("cpu").float().reshape(-1)
    r = ref.to("cpu").float().reshape(-1)
    cos = F.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item()
    rel_l2 = (g - r).norm().item() / max(r.norm().item(), 1e-12)
    max_abs = (g - r).abs().max().item()
    print(f"  [PASS {name}] cos={cos:.7f} rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}")
    assert math.isfinite(cos) and cos >= min_cos, f"{name}: cos={cos} < {min_cos}"
    assert math.isfinite(rel_l2) and rel_l2 <= max_rel_l2, f"{name}: rel_l2={rel_l2} > {max_rel_l2}"


def run_eager_rms_norm_tests(dev: torch.device):
    print("=== 1. Eager aten.rms_norm (nn.RMSNorm / F.rms_norm) ===")
    torch.manual_seed(7)
    cases = [
        ("bf16_w_D5376", (1, 128, 5376), torch.bfloat16, True, 1e-5, 0.9999, 1e-2),
        ("bf16_w_D128_4d", (1, 128, 14, 128), torch.bfloat16, True, 1e-5, 0.9999, 1e-2),
        ("bf16_w_D64_narrow", (1, 128, 8, 64), torch.bfloat16, True, 1e-5, 0.9999, 1e-2),
        ("bf16_now_D64", (1, 128, 8, 64), torch.bfloat16, False, 1e-5, 0.9999, 1e-2),
        ("f32_w_D2048", (1, 64, 2048), torch.float32, True, 1e-6, 0.999999, 1e-4),
        ("f32_now_D64_default_eps", (1, 64, 8, 64), torch.float32, False, None, 0.999999, 1e-4),
    ]
    for name, shape, dtype, affine, eps, min_cos, max_rel in cases:
        x = torch.randn(shape, dtype=dtype)
        mod_cpu = nn.RMSNorm(shape[-1], eps=eps, elementwise_affine=affine).to(dtype)
        if affine:
            with torch.no_grad():
                mod_cpu.weight.copy_(torch.randn(shape[-1], dtype=dtype) * 0.2 + 1.0)
        mod_dev = nn.RMSNorm(shape[-1], eps=eps, elementwise_affine=affine).to(dtype)
        if affine:
            mod_dev.load_state_dict(mod_cpu.state_dict())
        mod_dev = mod_dev.to(dev)
        with torch.no_grad():
            ref = F.rms_norm(
                x.float(),
                (shape[-1],),
                mod_cpu.weight.float() if affine else None,
                eps if eps is not None else torch.finfo(dtype).eps,
            )
            got = mod_dev(x.to(dev))
        check_parity(name, got, ref, min_cos, max_rel)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    r = cos.shape[-1]
    x_rot = x[..., :r]
    x_pass = x[..., r:]
    c = cos.to(x.dtype)[None, :, None, :]
    s = sin.to(x.dtype)[None, :, None, :]
    x1, x2 = x_rot.chunk(2, dim=-1)
    x_rot = x_rot * c + torch.cat((-x2, x1), dim=-1) * s
    return torch.cat((x_rot, x_pass), dim=-1).contiguous()


class GenericAdaLnDiTBlock(nn.Module):
    """Standard PyTorch AdaLN-DiT block using vanilla PyTorch ops only."""

    def __init__(self, hidden=512, heads=8, head_dim=128, ffn=1024, time_dim=256, modalities=3):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        self.hidden = hidden
        inner = heads * head_dim
        self.norm1 = nn.RMSNorm(hidden, eps=1e-5)
        self.to_q = nn.Linear(hidden, inner, bias=False)
        self.to_k = nn.Linear(hidden, inner, bias=False)
        self.to_v = nn.Linear(hidden, inner, bias=False)
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-5)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-5)
        self.to_out = nn.Linear(inner, hidden, bias=False)
        self.norm2 = nn.RMSNorm(hidden, eps=1e-5)
        self.ff_in = nn.Linear(hidden, 2 * ffn, bias=False)
        self.ff_out = nn.Linear(ffn, hidden, bias=False)
        self.adaln = nn.Linear(time_dim, 6 * hidden * modalities, bias=True)

    def forward(self, x, temb, adaln_idx, cos, sin):
        mod = self.adaln(F.silu(temb).to(x.dtype)).view(-1, 6 * self.hidden)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        h = self.norm1(x)
        h = h * (1.0 + scale_msa.index_select(0, adaln_idx)) + shift_msa.index_select(0, adaln_idx)
        q = self.norm_q(self.to_q(h).unflatten(-1, (-1, self.head_dim)))
        k = self.norm_k(self.to_k(h).unflatten(-1, (-1, self.head_dim)))
        v = self.to_v(h).unflatten(-1, (-1, self.head_dim))
        q = _apply_partial_rope(q, cos, sin).transpose(1, 2)
        k = _apply_partial_rope(k, cos, sin).transpose(1, 2)
        v = v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).flatten(2, 3).type_as(q)
        x = x + gate_msa.index_select(0, adaln_idx) * self.to_out(attn)

        h2 = self.norm2(x)
        h2 = h2 * (1.0 + scale_mlp.index_select(0, adaln_idx)) + shift_mlp.index_select(0, adaln_idx)
        up, gate = self.ff_in(h2).chunk(2, dim=-1)
        x = x + gate_mlp.index_select(0, adaln_idx) * self.ff_out(up * F.silu(gate))
        return x


class GenericViTF32Block(nn.Module):
    """Standard FP32 ViT block with weightless QK-norm (head_dim=64) and unbind test."""

    def __init__(self, hidden=256, heads=4, head_dim=64, ffn=512):
        super().__init__()
        self.head_dim = head_dim
        self.norm1 = nn.RMSNorm(hidden, eps=1e-6)
        self.qkv = nn.Linear(hidden, 3 * heads * head_dim, bias=False)
        self.norm_q = nn.RMSNorm(head_dim, eps=1e-6, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(head_dim, eps=1e-6, elementwise_affine=False)
        self.out = nn.Linear(heads * head_dim, hidden, bias=False)
        self.norm2 = nn.RMSNorm(hidden, eps=1e-6)
        self.ff_in = nn.Linear(hidden, 2 * ffn, bias=False)
        self.ff_out = nn.Linear(ffn, hidden, bias=False)

    def forward(self, x, coords):
        # Exercise unbind canonicalization too
        c0, c1 = coords.unbind(dim=1)
        h = self.norm1(x) + (c0 + c1).unsqueeze(0).unsqueeze(-1) * 0.01
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = self.norm_q(q.unflatten(-1, (-1, self.head_dim))).transpose(1, 2)
        k = self.norm_k(k.unflatten(-1, (-1, self.head_dim))).transpose(1, 2)
        v = v.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).flatten(2, 3)
        x = x + self.out(y)
        up, gate = self.ff_in(self.norm2(x)).chunk(2, dim=-1)
        return x + self.ff_out(up * F.silu(gate))


def run_compiled_block_tests(dev: torch.device):
    print("=== 2. Compiled static-shape AdaLN-DiT block (vanilla PyTorch) ===")
    torch.manual_seed(99)
    L = 256
    block_cpu = GenericAdaLnDiTBlock().eval().bfloat16()
    block_dev = GenericAdaLnDiTBlock().eval().bfloat16()
    block_dev.load_state_dict(block_cpu.state_dict())
    block_dev = block_dev.to(dev)

    x = torch.randn(1, L, 512, dtype=torch.bfloat16)
    temb = torch.randn(3, 256, dtype=torch.float32)
    adaln_idx = torch.randint(0, 9, (L,), dtype=torch.int64)
    angles = torch.randn(L, 96, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()

    compiled = gaudirt_compile(block_dev, dynamic_arg_indices=())
    with torch.no_grad():
        ref = block_cpu(x, temb, adaln_idx, cos, sin).float()
        got1 = compiled(x.to(dev), temb.to(dev), adaln_idx.to(dev), cos.to(dev), sin.to(dev))
        got2 = compiled(x.to(dev), temb.to(dev), adaln_idx.to(dev), cos.to(dev), sin.to(dev))
    check_parity("compiled_adaln_dit_call1", got1, ref, 0.9999, 1.5e-2)
    check_parity("compiled_adaln_dit_call2_bound", got2, ref, 0.9999, 1.5e-2)

    sched = compiled._gaudirt_last_execution.runner.schedule_summary()
    print("  AdaLN-DiT schedule:", sched)
    assert all(k in ("program", "sdpa") for k, _, _ in sched), (
        f"Expected only program/sdpa segments (no gather_rows break), got {sched}"
    )
    assert sum(1 for k, _, _ in sched if k == "sdpa") == 1

    print("=== 3. Compiled static-shape FP32 ViT block (weightless D=64 QK-norm + unbind) ===")
    vit_cpu = GenericViTF32Block().eval().float()
    vit_dev = GenericViTF32Block().eval().float()
    vit_dev.load_state_dict(vit_cpu.state_dict())
    vit_dev = vit_dev.to(dev)

    xv = torch.randn(1, 128, 256, dtype=torch.float32)
    coords = torch.randn(128, 2, dtype=torch.float32)
    compiled_vit = gaudirt_compile(vit_dev, dynamic_arg_indices=())
    with torch.no_grad():
        ref_v = vit_cpu(xv, coords)
        got_v = compiled_vit(xv.to(dev), coords.to(dev))
    check_parity("compiled_vit_f32_d64", got_v, ref_v, 0.999999, 1e-4)
    sched_v = compiled_vit._gaudirt_last_execution.runner.schedule_summary()
    print("  ViT-F32 schedule:", sched_v)
    assert sched_v == [("program", 0, False), ("sdpa", 0, False), ("program", 0, False)]


def main():
    gaudirt.initialize(hbm_bytes=2 << 30)
    try:
        dev = torch.device("gaudirt:0")
        run_eager_rms_norm_tests(dev)
        run_compiled_block_tests(dev)
        print("ALL DIT PRIMITIVES DEVICE TESTS PASSED!")
    finally:
        gc.collect()
        gaudirt.shutdown()


if __name__ == "__main__":
    main()
