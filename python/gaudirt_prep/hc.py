"""Prepare hyper-connection checkpoint weights on CPU.

Input: fn FP32 [24, 20480], scale FP32 [3], base FP32 [24].
Output: weight BF16 [48, 20480] (high rows then low rows), scale and base FP32.
The two BF16 terms approximate each FP32 weight with relative error <= 2^-16.
"""

import torch


def prepare_hc(fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor) -> dict[str, torch.Tensor]:
    for name, tensor, shape in (("fn", fn, (24, 20480)), ("scale", scale, (3,)), ("base", base, (24,))):
        if tensor.device.type != "cpu" or tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
            raise ValueError(f"{name} must be CPU FP32 with shape {shape}")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"{name} must contain only finite values")
    hi = fn.to(torch.bfloat16)
    lo = (fn - hi.float()).to(torch.bfloat16)
    if not torch.isfinite(hi).all().item() or not torch.isfinite(lo).all().item():
        raise ValueError("weight split contains nonfinite BF16 values")
    reconstructed = hi.float() + lo.float()
    nonzero = fn != 0
    relative = (reconstructed[nonzero].double() - fn[nonzero].double()).abs() / fn[nonzero].double().abs()
    if relative.numel() and relative.max().item() > 2**-16:
        raise ValueError("BF16 weight reconstruction exceeds 2^-16 relative error")
    return {"weight": torch.cat((hi, lo), dim=0).contiguous(),
            "scale": scale.contiguous(), "base": base.contiguous()}
