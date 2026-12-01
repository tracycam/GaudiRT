"""Device smoke tests for BucketProgram fine-grained buckets, automatic dim-0 row-chunking
(L > kMaxBucketRows), and SDPA seq-first transpose folding."""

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


def _apply_rope_3d(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (L, H, D), cos/sin: (L, R)
    r = cos.shape[-1]
    x_rot = x[..., :r]
    x_pass = x[..., r:]
    c = cos.to(x.dtype)[:, None, :]
    s = sin.to(x.dtype)[:, None, :]
    x1, x2 = x_rot.chunk(2, dim=-1)
    x_rot = x_rot * c + torch.cat((-x2, x1), dim=-1) * s
    return torch.cat((x_rot, x_pass), dim=-1)


class TokenMajorDiTBlock(nn.Module):
    """Token-major (L, H) DiT block using standard PyTorch ops."""

    def __init__(self, hidden=512, heads=4, head_dim=128, ffn=1024, time_dim=256, modalities=3):
        super().__init__()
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

    def forward(self, x, adaln_idx, cos, sin, temb):
        mod = self.adaln(F.silu(temb).to(x.dtype)).view(-1, 6 * self.hidden)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)

        h = self.norm1(x)
        h = h * (1.0 + scale_msa.index_select(0, adaln_idx)) + shift_msa.index_select(0, adaln_idx)
        q = self.norm_q(self.to_q(h).unflatten(-1, (-1, self.head_dim)))
        k = self.norm_k(self.to_k(h).unflatten(-1, (-1, self.head_dim)))
        v = self.to_v(h).unflatten(-1, (-1, self.head_dim))
        q = _apply_rope_3d(q, cos, sin).transpose(0, 1)
        k = _apply_rope_3d(k, cos, sin).transpose(0, 1)
        v = v.transpose(0, 1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(0, 1).flatten(1, 2)
        x = x + gate_msa.index_select(0, adaln_idx) * self.to_out(attn)

        h2 = self.norm2(x)
        h2 = h2 * (1.0 + scale_mlp.index_select(0, adaln_idx)) + shift_mlp.index_select(0, adaln_idx)
        up, gate = self.ff_in(h2).chunk(2, dim=-1)
        x = x + gate_mlp.index_select(0, adaln_idx) * self.ff_out(up * F.silu(gate))
        return x


def run_tests(dev: torch.device):
    torch.manual_seed(2026)

    print("=== 1. Fine-grained bucket_step=256 (exact 1280 bucket, no 2048 padding) ===")
    mlp_cpu = nn.Sequential(nn.Linear(256, 512, bias=False), nn.SiLU(), nn.Linear(512, 256, bias=False)).bfloat16().eval()
    mlp_dev = nn.Sequential(nn.Linear(256, 512, bias=False), nn.SiLU(), nn.Linear(512, 256, bias=False)).bfloat16().eval()
    mlp_dev.load_state_dict(mlp_cpu.state_dict())
    mlp_dev = mlp_dev.to(dev)
    compiled_mlp = gaudirt_compile(mlp_dev, dynamic_arg_indices=(0,), bucket_step=256)
    for L in (1280, 1500):
        x = torch.randn(L, 256, dtype=torch.bfloat16)
        with torch.no_grad():
            ref = mlp_cpu(x).float()
            got = compiled_mlp(x.to(dev))
        check_parity(f"bucket_step_256_L{L}", got, ref, 0.9999, 1e-2)
    keys = gaudirt._C._recipe_cache_keys()
    assert any(k.endswith("_b1280") for k in keys), f"Expected exact _b1280 recipe key, got {keys}"
    assert any(k.endswith("_b1536") for k in keys), f"Expected aligned _b1536 recipe key, got {keys}"
    print("  Verified exact/aligned bucket keys (_b1280, _b1536)!")

    print("=== 2. Automatic dim-0 row_chunk_size=2560 across L=1280 and L=10000 (>8192!) ===")
    blk_cpu = TokenMajorDiTBlock().bfloat16().eval()
    blk_dev = TokenMajorDiTBlock().bfloat16().eval()
    blk_dev.load_state_dict(blk_cpu.state_dict())
    blk_dev = blk_dev.to(dev)

    compiled_blk = gaudirt_compile(
        blk_dev,
        dynamic_arg_indices=(0, 1, 2, 3),
        row_chunk_size=2560,
        bucket_step=256,
    )
    temb = torch.randn(3, 256, dtype=torch.float32)
    temb_dev = temb.to(dev)

    for L in (1280, 10000):
        x = torch.randn(L, 512, dtype=torch.bfloat16)
        idx = torch.randint(0, 9, (L,), dtype=torch.int64)
        ang = torch.randn(L, 96, dtype=torch.float32)
        cos, sin = ang.cos(), ang.sin()
        with torch.no_grad():
            ref = blk_cpu(x, idx, cos, sin, temb).float()
            got = compiled_blk(x.to(dev), idx.to(dev), cos.to(dev), sin.to(dev), temb_dev)
        check_parity(f"row_chunked_dit_L{L}", got, ref, 0.9999, 1.5e-2)

    sched = compiled_blk._gaudirt_last_execution.runner.schedule_summary()
    print("  Token-major DiT schedule:", sched)
    assert all(k in ("program", "sdpa") for k, _, _ in sched)
    assert sum(1 for k, _, _ in sched if k == "sdpa") == 1


def main():
    gaudirt.initialize(hbm_bytes=4 << 30)
    try:
        run_tests(torch.device("gaudirt:0"))
        print("ALL ROW-CHUNKING & BUCKET-STEP TESTS PASSED!")
    finally:
        gc.collect()
        gaudirt.shutdown()


if __name__ == "__main__":
    main()
