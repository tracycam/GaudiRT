"""Device smoke tests for generic gaudirt.ops.{adaln_modulate, gated_residual_add}
and automatic FX pattern fusion for AdaLN modulate, gated residual add, and SwiGLU."""

import gc
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import gaudirt
from gaudirt.compiler import compile as gaudirt_compile
from gaudirt.fx_passes import _normalize_fx_graph


def check_parity(name: str, got: torch.Tensor, ref: torch.Tensor, min_cos: float, max_rel_l2: float):
    g = got.to("cpu").double().reshape(-1)
    r = ref.to("cpu").double().reshape(-1)
    cos = F.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item()
    rel_l2 = (g - r).norm().item() / max(r.norm().item(), 1e-12)
    max_abs = (g - r).abs().max().item()
    print(f"  [PASS {name}] cos={cos:.7f} rel_l2={rel_l2:.3e} max_abs={max_abs:.3e}")
    assert math.isfinite(cos) and cos >= min_cos, f"{name}: cos={cos} < {min_cos}"
    assert math.isfinite(rel_l2) and rel_l2 <= max_rel_l2, f"{name}: rel_l2={rel_l2} > {max_rel_l2}"


def run_eager_tests(dev: torch.device):
    print("=== 1. Eager gaudirt.ops.{adaln_modulate, gated_residual_add} parity (D=5376, M=9, L=1280) ===")
    torch.manual_seed(42)
    L, D, M = 1280, 5376, 9
    x = torch.randn(L, D, dtype=torch.bfloat16)
    sub = torch.randn(L, D, dtype=torch.bfloat16)
    mod = torch.randn(M, 6 * D, dtype=torch.bfloat16) * 0.2
    idx = torch.randint(0, M, (L,), dtype=torch.int32)
    gamma = torch.randn(D, dtype=torch.bfloat16) * 0.2 + 1.0
    chunks = mod.float().chunk(6, dim=-1)

    # 1a. adaln_modulate with gamma
    normed_w = F.rms_norm(x.float(), (D,), gamma.float(), 1e-5)
    ref_w = normed_w * (1.0 + chunks[1][idx.long()]) + chunks[0][idx.long()]
    got_w = torch.ops.gaudirt.adaln_modulate(x.to(dev), mod.to(dev), idx.to(dev), gamma.to(dev), 1e-5, 0, 1)
    check_parity("eager_adaln_modulate_with_gamma", got_w, ref_w, 0.99999, 2.5e-3)

    # 1b. adaln_modulate without gamma (None)
    normed_nw = F.rms_norm(x.float(), (D,), None, 1e-5)
    ref_nw = normed_nw * (1.0 + chunks[4][idx.long()]) + chunks[3][idx.long()]
    got_nw = torch.ops.gaudirt.adaln_modulate(x.to(dev), mod.to(dev), idx.to(dev), None, 1e-5, 3, 4)
    check_parity("eager_adaln_modulate_no_gamma", got_nw, ref_nw, 0.99999, 2.5e-3)

    # 1c. gated_residual_add
    ref_gr = x.float() + chunks[2][idx.long()] * sub.float()
    got_gr = torch.ops.gaudirt.gated_residual_add(x.to(dev), sub.to(dev), mod.to(dev), idx.to(dev), 2)
    check_parity("eager_gated_residual_add", got_gr, ref_gr, 0.99999, 2.5e-3)


class VanillaDiTSwiGLUBlock(nn.Module):
    """Vanilla PyTorch DiT block with [gate; up] SwiGLU and int32 adaln_idx."""

    def __init__(self, hidden=512, heads=4, head_dim=128, ffn=1024, time_dim=256, modalities=3):
        super().__init__()
        self.hidden = hidden
        self.head_dim = head_dim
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

    def forward(self, x, adaln_idx, temb):
        mod = self.adaln(F.silu(temb).to(x.dtype)).view(-1, 6 * self.hidden)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        h = self.norm1(x)
        h = h * (1.0 + scale_msa.index_select(0, adaln_idx)) + shift_msa.index_select(0, adaln_idx)
        q = self.norm_q(self.to_q(h).unflatten(-1, (-1, self.head_dim))).transpose(0, 1)
        k = self.norm_k(self.to_k(h).unflatten(-1, (-1, self.head_dim))).transpose(0, 1)
        v = self.to_v(h).unflatten(-1, (-1, self.head_dim)).transpose(0, 1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(0, 1).flatten(1, 2)
        x = x + gate_msa.index_select(0, adaln_idx) * self.to_out(attn)

        h2 = self.norm2(x)
        h2 = h2 * (1.0 + scale_mlp.index_select(0, adaln_idx)) + shift_mlp.index_select(0, adaln_idx)
        gate, up = self.ff_in(h2).chunk(2, dim=-1)
        x = x + gate_mlp.index_select(0, adaln_idx) * self.ff_out(F.silu(gate) * up)
        return x


def run_fx_fusion_tests(dev: torch.device):
    print("=== 2. Automatic FX pattern fusion (AdaLN x2 + GatedRes x2 + SwiGLU x1) ===")
    torch.manual_seed(123)
    blk_cpu = VanillaDiTSwiGLUBlock().bfloat16().eval()
    blk_dev = VanillaDiTSwiGLUBlock().bfloat16().eval()
    blk_dev.load_state_dict(blk_cpu.state_dict())
    blk_dev = blk_dev.to(dev)

    # First verify FX normalization produces the expected fused ops!
    seen_ops = []

    def inspect_backend(gm, example_inputs):
        _normalize_fx_graph(gm, example_inputs)
        for n in gm.graph.nodes:
            if n.op == "call_function":
                seen_ops.append(str(n.target))
        return lambda *a, **kw: (x_probe,)

    x_probe = torch.randn(128, 512, dtype=torch.bfloat16)
    idx_probe = torch.randint(0, 9, (128,), dtype=torch.int32)
    temb_probe = torch.randn(3, 256, dtype=torch.float32)
    with torch.no_grad():
        torch.compile(blk_cpu, backend=inspect_backend, fullgraph=True)(x_probe, idx_probe, temb_probe)
    n_adaln = sum("adaln_modulate" in s for s in seen_ops)
    n_gres = sum("gated_residual_add" in s for s in seen_ops)
    n_swiglu = sum("silu_and_mul" in s for s in seen_ops)
    print(f"  Auto-fused ops in FX graph: adaln_modulate={n_adaln}, gated_residual_add={n_gres}, silu_and_mul={n_swiglu}")
    assert n_adaln == 2, f"Expected 2 fused adaln_modulate, got {n_adaln}"
    assert n_gres == 2, f"Expected 2 fused gated_residual_add, got {n_gres}"
    assert n_swiglu == 1, f"Expected 1 fused silu_and_mul, got {n_swiglu}"

    # Now compile & run on real Gaudi2 silicon across L=1280 and L=5000 (chunked!)
    compiled = gaudirt_compile(
        blk_dev,
        dynamic_arg_indices=(0, 1),
        row_chunk_size=2560,
        bucket_step=256,
    )
    temb_dev = temb_probe.to(dev)
    for L in (1280, 5000):
        x = torch.randn(L, 512, dtype=torch.bfloat16)
        idx = torch.randint(0, 9, (L,), dtype=torch.int32)
        with torch.no_grad():
            ref = blk_cpu(x, idx, temb_probe).float()
            got = compiled(x.to(dev), idx.to(dev), temb_dev)
        check_parity(f"auto_fused_dit_L{L}", got, ref, 0.9999, 1.5e-2)


def main():
    gaudirt.initialize(hbm_bytes=4 << 30)
    try:
        dev = torch.device("gaudirt:0")
        run_eager_tests(dev)
        run_fx_fusion_tests(dev)
        print("ALL ADALN & SWIGLU FUSION DEVICE TESTS PASSED!")
    finally:
        gc.collect()
        gaudirt.shutdown()


if __name__ == "__main__":
    main()
