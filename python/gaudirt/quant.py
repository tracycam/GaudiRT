# SPDX-License-Identifier: Apache-2.0
"""Generic Gaudi2 native per-channel FP8 linear quantization utilities.

Converts standard ``torch.nn.Linear`` layers whose shapes satisfy Gaudi2's
128-aligned FP8 MME contract (``in_features % 128 == 0`` and
``out_features % 128 == 0``) into ``FP8Linear`` modules backed by
``torch.ops.gaudirt.fp8_linear`` (24-core dynamic per-row FP8 activation
quantization + un-tiled native FP8 MME GEMM + SRAM-bundled row/col scale).
"""

from __future__ import annotations

from typing import Iterable, Tuple

import torch
import torch.nn as nn


# Gaudi2 IEEE-FP8 E4M3 (bias 7) is bit-identical to PyTorch float8_e4m3fn for
# every finite value in [-240.0, 240.0] (exponents 0..14: 0x00..0x77, 0x80..0xf7).
GAUDI2_FP8_E4M3_MAX = 240.0


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def quantize_weight_fp8_gaudi2(
    weight: torch.Tensor,
    *,
    pad_to_128: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel quantize a 2D weight ``[N, K]`` to Gaudi2 native FP8.

    Returns ``(weight_fp8, weight_scale_f32)`` on CPU with shapes ``[N_pad, K_pad]``
    (``torch.float8_e4m3fn``, values in ``[-240, 240]``) and ``[N_pad]`` (``float32``).
    When ``pad_to_128=True``, non-128-multiple dimensions are zero-padded to the next
    multiple of 128 (zero-scale padded rows, mathematically exact in ``[:N]``).
    """
    if weight.ndim != 2:
        raise ValueError(f"quantize_weight_fp8_gaudi2 expects 2D weight, got {tuple(weight.shape)}")
    n_out, k_in = weight.shape
    if n_out <= 0 or k_in <= 0:
        raise ValueError(f"Gaudi2 FP8Linear requires positive N and K, got {(n_out, k_in)}")
    if not pad_to_128 and (n_out % 128 != 0 or k_in % 128 != 0):
        raise ValueError(
            f"Gaudi2 FP8Linear requires N and K to be positive multiples of 128, got {(n_out, k_in)}"
        )
    w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
    n_pad, k_pad = _align128(n_out), _align128(k_in)
    if n_pad != n_out or k_pad != k_in:
        padded = torch.zeros((n_pad, k_pad), dtype=torch.float32, device="cpu")
        padded[:n_out, :k_in] = w_f32
        w_f32 = padded
    max_abs = w_f32.abs().amax(dim=1)
    scale = torch.where(max_abs > 0, max_abs / GAUDI2_FP8_E4M3_MAX, torch.ones_like(max_abs))
    q = (w_f32 / scale.unsqueeze(1)).clamp(-GAUDI2_FP8_E4M3_MAX, GAUDI2_FP8_E4M3_MAX)
    q_fp8 = q.to(torch.float8_e4m3fn).contiguous()
    scale_f32 = torch.where(max_abs > 0, scale, torch.zeros_like(scale)).to(torch.float32).contiguous()
    return q_fp8, scale_f32


def quantize_weight_fp8_gaudi2_device(
    weight: torch.Tensor,
    *,
    pad_to_128: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """On-device per-output-channel quantization ``[N, K]`` BF16/FP32 -> Gaudi2 FP8 + FP32 scale.

    Avoids CPU float32 round-trip for large shard-by-shard model loading (e.g. 100B–480B).
    When ``pad_to_128=True``, non-128-multiple dimensions are zero-padded on device.
    """
    if weight.ndim != 2:
        raise ValueError(
            f"quantize_weight_fp8_gaudi2_device expects 2D weight, got {tuple(weight.shape)}"
        )
    n_out, k_in = weight.shape
    if n_out <= 0 or k_in <= 0:
        raise ValueError(f"Gaudi2 FP8Linear requires positive N and K, got {(n_out, k_in)}")
    if not pad_to_128 and (n_out % 128 != 0 or k_in % 128 != 0):
        raise ValueError(
            f"Gaudi2 FP8Linear requires N and K to be positive multiples of 128, got {(n_out, k_in)}"
        )
    w_f32 = weight.detach().to(dtype=torch.float32)
    n_pad, k_pad = _align128(n_out), _align128(k_in)
    if n_pad != n_out or k_pad != k_in:
        padded = torch.zeros((n_pad, k_pad), dtype=torch.float32, device=w_f32.device)
        padded[:n_out, :k_in] = w_f32
        w_f32 = padded
    max_abs = w_f32.abs().amax(dim=1)
    pos = max_abs > 0
    scale = torch.where(pos, max_abs / GAUDI2_FP8_E4M3_MAX, torch.ones_like(max_abs))
    q = (w_f32 / scale.unsqueeze(1)).clamp(-GAUDI2_FP8_E4M3_MAX, GAUDI2_FP8_E4M3_MAX)
    q_fp8 = q.to(torch.float8_e4m3fn).contiguous()
    scale_f32 = torch.where(pos, scale, torch.zeros_like(scale)).to(torch.float32).contiguous()
    return q_fp8, scale_f32


def quantize_block_fp8_gaudi2_device(
    weight: torch.Tensor,
    block_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """On-device 128x128 Block-FP8 quantization for 3D canonical MoE weights ``[E, K, N]``.

    Returns ``(weight_fp8 [E, K, N], scales_f32 [E, K//bs, N//bs])`` on ``weight.device``.
    """
    if weight.ndim != 3:
        raise ValueError(
            f"quantize_block_fp8_gaudi2_device expects 3D weight [E, K, N], got {tuple(weight.shape)}"
        )
    e_cnt, k_dim, n_dim = weight.shape
    if k_dim % block_size != 0 or n_dim % block_size != 0:
        raise ValueError(
            f"Block-FP8 requires K ({k_dim}) and N ({n_dim}) divisible by {block_size}"
        )
    kb = k_dim // block_size
    nb = n_dim // block_size
    w_blk = weight.detach().to(dtype=torch.float32).view(e_cnt, kb, block_size, nb, block_size)
    max_abs = w_blk.abs().amax(dim=(2, 4))
    pos = max_abs > 0
    scale = torch.where(pos, max_abs / GAUDI2_FP8_E4M3_MAX, torch.ones_like(max_abs))
    q = (w_blk / scale.unsqueeze(2).unsqueeze(4)).clamp(
        -GAUDI2_FP8_E4M3_MAX, GAUDI2_FP8_E4M3_MAX
    )
    q_fp8 = q.reshape(e_cnt, k_dim, n_dim).to(torch.float8_e4m3fn).contiguous()
    scale_f32 = torch.where(pos, scale, torch.zeros_like(scale)).to(torch.float32).contiguous()
    return q_fp8, scale_f32


class FP8Linear(nn.Module):
    """Drop-in replacement for ``nn.Linear`` using ``torch.ops.gaudirt.fp8_linear``.

    Transparently supports arbitrary ``in_features`` / ``out_features`` by zero-padding
    weights (and activations/outputs when needed) to Gaudi2's 128-element FP8 MME alignment.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self._pad_k = int(weight_fp8.shape[1]) - self.in_features
        self._pad_n = int(weight_fp8.shape[0]) - self.out_features
        self.register_buffer("weight", weight_fp8)
        self.register_buffer("weight_scale", weight_scale)
        if bias is not None:
            self.register_buffer("bias", bias.detach().contiguous())
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        device: torch.device | str | None = None,
        *,
        pad_to_128: bool = True,
    ) -> "FP8Linear":
        target_device = linear.weight.device if device is None else torch.device(device)
        if linear.weight.device.type == "gaudirt" and (device is None or target_device == linear.weight.device):
            w_fp8, w_scale = quantize_weight_fp8_gaudi2_device(linear.weight, pad_to_128=pad_to_128)
        else:
            w_fp8, w_scale = quantize_weight_fp8_gaudi2(linear.weight, pad_to_128=pad_to_128)
            w_fp8 = w_fp8.to(device=target_device)
            w_scale = w_scale.to(device=target_device)
        bias = None
        if linear.bias is not None:
            b_dtype = linear.bias.dtype if linear.bias.dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
            bias = linear.bias.detach().to(device=target_device, dtype=b_dtype).contiguous()
            n_pad = int(w_fp8.shape[0])
            if n_pad > linear.out_features:
                b_pad = torch.zeros((n_pad,), dtype=b_dtype, device=target_device)
                b_pad[: linear.out_features] = bias
                bias = b_pad
        return cls(linear.in_features, linear.out_features, w_fp8, w_scale, bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._pad_k > 0:
            pad_z = torch.zeros((*x.shape[:-1], self._pad_k), dtype=x.dtype, device=x.device)
            x = torch.cat([x, pad_z], dim=-1)
        if self.bias is None:
            out = torch.ops.gaudirt.fp8_linear.default(x, self.weight, self.weight_scale)
        else:
            out = torch.ops.gaudirt.fp8_linear.default(x, self.weight, self.weight_scale, self.bias)
        if self._pad_n > 0:
            out = out.narrow(-1, 0, self.out_features).contiguous()
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, dtype=fp8_e4m3"
        )


def quantize_linears_fp8(
    module: nn.Module,
    *,
    min_features: int = 512,
    exclude: Iterable[str] = (),
    device: torch.device | str | None = None,
    pad_to_128: bool = True,
) -> Tuple[int, int]:
    """Recursively replace qualifying ``nn.Linear`` submodules with ``FP8Linear``.

    Returns ``(converted_count, bytes_saved)``.
    """
    exclude_tuple = tuple(exclude)
    converted = 0
    saved_bytes = 0

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal converted, saved_bytes
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if any(pat in full_name for pat in exclude_tuple):
                continue
            if isinstance(child, nn.Linear):
                k_in, n_out = child.in_features, child.out_features
                shape_ok = pad_to_128 or (k_in % 128 == 0 and n_out % 128 == 0)
                if k_in >= min_features and n_out >= min_features and shape_ok:
                    orig_bytes = child.weight.numel() * child.weight.element_size()
                    fp8_mod = FP8Linear.from_linear(child, device=device, pad_to_128=pad_to_128)
                    new_bytes = fp8_mod.weight.numel() + fp8_mod.weight_scale.numel() * 4
                    setattr(parent, child_name, fp8_mod)
                    converted += 1
                    saved_bytes += max(0, orig_bytes - new_bytes)
            else:
                _walk(child, full_name)

    _walk(module, "")
    return converted, saved_bytes
