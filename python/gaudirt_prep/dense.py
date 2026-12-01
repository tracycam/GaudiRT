# SPDX-License-Identifier: Apache-2.0
"""Prepare dense weights on CPU.

prepare_dense(weight, scales) accepts an OCP E4M3 weight [N,K] and its E8M0
block scales [N/32,K/32] (32x32 blocks) and returns

    {"weight": torch.Tensor [N,K] bfloat16}

i.e. the weight with each block's power-of-two scale applied, stored once as a
resident BF16 tensor. The dense linear multiplies it with the reference's own
quantised activation (an 8-bit code times a per-group power of two, also BF16):
both operands are exactly representable in BF16, so the product uses the
reference's values and only the FP32 accumulation order differs.

The returned tensor is [N,K] row-major, which is the memory order of a Synapse
tensor of shape {K,N} (element (k,n) at k + K*n), the layout the gemm reads as
its second operand. K must be a multiple of 256 and N of 128.

Values are exact by construction: a code has four significant bits and the
scale is a power of two, so code * scale needs no rounding unless it leaves
BF16's normal range (|v| below 2^-126 or at or above 2^128), which raises.

The older grouped 8-bit representation (codes [K/128,N,128] plus one FP32
scale per group) is gone: folding block scales into the codes moves results
outside the reference's own numerical spread at some layers.
"""
import numpy as np
import torch


def grid():
    code = np.arange(256, dtype=np.uint8)
    mag = code & 127
    exponent, mantissa = mag >> 3, mag & 7
    values = np.where(exponent == 0, mantissa.astype(np.float64) * 2.0**-9,
                      (1 + mantissa.astype(np.float64) / 8) * np.exp2(exponent.astype(np.int16)-7))
    values = np.where(code & 128, -values, values)
    values[mag == 127] = np.nan
    return values


OCP = grid()


def prepare_dense(weight, scales):
    """OCP FP8 [N,K] + E8M0 [N/32,K/32] -> {"weight": BF16 [N,K]}."""
    if weight.device.type != "cpu" or scales.device.type != "cpu":
        raise ValueError("dense preparation requires CPU tensors")
    if weight.ndim != 2 or scales.ndim != 2 or weight.dtype != torch.float8_e4m3fn or scales.dtype != torch.float8_e8m0fnu:
        raise ValueError("expected OCP FP8 weight and E8M0 scales")
    n, k = weight.shape
    if not n or not k or n % 128 or k % 256 or tuple(scales.shape) != (n // 32, k // 32):
        raise ValueError("incompatible dense weight and scale shapes")
    raw_scales = scales.contiguous().view(torch.uint8).numpy()
    if np.any(raw_scales == 255):
        raise ValueError("nonfinite E8M0 scale")
    codes = weight.contiguous().view(torch.uint8).numpy()
    values = OCP[codes]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite OCP weight code")
    # One power of two per 32x32 block, applied in FP64 and rounded once to BF16.
    exponent = raw_scales.astype(np.int16) - 127
    scaled = np.ldexp(values.reshape(n // 32, 32, k // 32, 32), exponent[:, None, :, None])
    magnitude = np.abs(scaled)
    if magnitude.max() >= 2.0 ** 128:
        raise ValueError("scale-applied weight leaves BF16's normal range")
    nonzero = magnitude[magnitude > 0]
    if nonzero.size and nonzero.min() < 2.0 ** -126:
        raise ValueError("scale-applied weight leaves BF16's normal range")
    exact = torch.from_numpy(scaled.reshape(n, k).astype(np.float32))
    result = exact.to(torch.bfloat16)
    if not torch.equal(result.float(), exact):
        raise ValueError("scale-applied weight is not exactly representable in BF16")
    if not torch.isfinite(result).all():
        raise ValueError("nonfinite prepared dense weight")
    return {"weight": result}
