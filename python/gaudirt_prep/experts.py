# SPDX-License-Identifier: Apache-2.0
"""Prepare canonical packed MXFP4 expert weights for hardware LUT_256 kernels.

Inputs are sequences of projections, each containing E checkpoint expert tensors:
each weight is CPU FP4-packed (int8/uint8/float4_e2m1fn_x2) ``[N_i, K/2]`` (low
nibble = even k, high nibble = odd k) and each scale is CPU E8M0 (uint8 or
float8_e8m0fnu) ``[N_i, K/32]``.

Returns CPU contiguous tensors in canonical Synapse ``{N, K/2, E}`` / ``{N, K/32, E}``
order (PyTorch order ``[E, K/2, sum(N_i)]`` and ``[E, K/32, sum(N_i)]``, both uint8),
halving device HBM residency versus pre-decoded 8-bit tables while keeping exact
MXFP4 E2M1 + E8M0 checkpoint semantics.
"""

from collections.abc import Sequence

import torch

_E2M1_TABLE = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def mxfp4_lut() -> torch.Tensor:
    """Return the 512-element BF16 LUT for Gaudi2 hardware set_lut_256 / v_bf16_lookup_2c.

    For every packed byte b in [0..255]:
      lut[2*b]   = E2M1[b & 0xF]  (low nibble  -> even k)
      lut[2*b+1] = E2M1[b >> 4]   (high nibble -> odd  k)
    """
    vals = []
    for b in range(256):
        vals.append(_E2M1_TABLE[b & 0xF])
        vals.append(_E2M1_TABLE[b >> 4])
    return torch.tensor(vals, dtype=torch.bfloat16)


def prepare_experts(weights: Sequence[Sequence[torch.Tensor]],
                    scales: Sequence[Sequence[torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Pack checkpoint MXFP4 projections into canonical [E, K/2, sum(N_i)] / [E, K/32, sum(N_i)] uint8."""
    if not weights or len(weights) != len(scales):
        raise ValueError("expert weights and scales must be nonempty and paired")

    weight_types = {torch.uint8, torch.int8, torch.float4_e2m1fn_x2}
    scale_types = {torch.uint8, torch.float8_e8m0fnu}
    proj_w_list, proj_s_list = [], []
    expert_count = packed_width = None

    for projection_weights, projection_scales in zip(weights, scales):
        e = len(projection_weights)
        if not e or len(projection_scales) != e or (expert_count is not None and e != expert_count):
            raise ValueError("each projection must contain the same number of paired experts")
        rows = None
        w_experts, s_experts = [], []
        for weight, scale in zip(projection_weights, projection_scales):
            if weight.device.type != "cpu" or scale.device.type != "cpu":
                raise ValueError("expert weights and scales must be CPU tensors")
            if weight.dtype not in weight_types or scale.dtype not in scale_types:
                raise ValueError("expert weights must be FP4-packed bytes and scales E8M0 bytes")
            if weight.ndim != 2 or scale.ndim != 2 or any(d == 0 for d in weight.shape):
                raise ValueError("each expert weight and scale must be nonempty 2-D")
            n, half_k = weight.shape
            if half_k % 16 or scale.shape != (n, half_k // 16):
                raise ValueError("expert scale shape must be [N,K/32] and K divisible by 32")
            if (rows is not None and n != rows) or (packed_width is not None and half_k != packed_width):
                raise ValueError("mismatched expert shapes across projections or experts")
            rows, packed_width = n, half_k
            w_experts.append(weight.view(torch.uint8))
            s_experts.append(scale.view(torch.uint8))
        expert_count = e
        # [E, N_i, K/2] -> [E, K/2, N_i]
        proj_w_list.append(torch.stack(w_experts, dim=0).transpose(1, 2))
        proj_s_list.append(torch.stack(s_experts, dim=0).transpose(1, 2))

    # Concatenate along N (last dim) so Synapse sees {sum(N_i), K/2, E} and {sum(N_i), K/32, E}.
    packed_w = torch.cat(proj_w_list, dim=2).contiguous()
    packed_s = torch.cat(proj_s_list, dim=2).contiguous()
    # Precompute static per-column E8M0 exponent offset [E, sum(N_i)] uint8
    # (bit-identical to gk_mxfp4_col_exp_u8_v1: clamp(max_kg(scale) - 5, 0, 254)).
    col_exp = (packed_s.amax(dim=1).clamp(min=5) - 5).contiguous()
    return {"weight": packed_w, "scale": packed_s, "col_exp": col_exp}
