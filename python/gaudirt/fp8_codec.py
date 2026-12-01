"""Load-time conversion from OCP E4M3FN to Gaudi2 E4M3 half range.

The returned bytes are Gaudi2 IEEE-specials bit patterns, not an OCP tensor
despite using PyTorch's one-byte E4M3FN storage type.  Halving values near
zero requires rounding: odd low-end significands cannot be represented exactly
after the scale is doubled.  The caller must retain the checkpoint as its
independent numerical reference.
"""

import atexit
from concurrent.futures import ThreadPoolExecutor
import os
import threading

import numpy as np
import torch


def _build_half_reencode_table() -> np.ndarray:
    # Exact halves are representable except for odd low-end significands;
    # those use round-to-nearest, ties-to-even in the Gaudi2 encoding.
    codes = np.arange(256, dtype=np.uint16)
    magnitude = codes & 0x7f
    half = np.where(magnitude >= 16, magnitude - 8,
                    (magnitude >> 1) + ((magnitude & 1) & ((magnitude >> 1) & 1)))
    return ((codes & 0x80) | half).astype(np.uint8)


_HALF_REENCODE_TABLE = _build_half_reencode_table()
_PARALLEL_THRESHOLD = 1024 * 1024  # 1 MiB
_MIN_CHUNK_BYTES = 512 * 1024      # 512 KiB (L2-resident)
_MAX_CHUNK_BYTES = 2 * 1024 * 1024 # 2 MiB (bounds peak temporary RAM)
_MAX_WORKERS = min(os.cpu_count() or 1, 16)

_POOL_LOCK = threading.Lock()
_POOL = None


def _get_pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(max_workers=_MAX_WORKERS,
                                           thread_name_prefix="gk-fp8-codec")
                atexit.register(_POOL.shutdown, wait=False)
    return _POOL


def _reencode_chunk(raw: np.ndarray, dst: np.ndarray) -> int:
    # Single-allocation L2-resident pass:
    # 1) Nonfinite OCP E4M3FN codes have (raw & 0x7f) == 0x7f (max == 0x7f).
    # 2) Odd low-end significands ((mag < 16) & (mag & 1)) match (mag & 0x71) == 1.
    tmp = np.bitwise_and(raw, np.uint8(0x7f))
    if int(tmp.max()) == 0x7f:
        return -1
    np.bitwise_and(tmp, np.uint8(0x71), out=tmp)
    rounded = int(np.count_nonzero(tmp == np.uint8(1)))
    np.take(_HALF_REENCODE_TABLE, raw, out=dst)
    return rounded


def reencode_e4m3fn_half(weight, scales):
    """Return (encoded bytes, doubled FP32 scales, rounded element count).

    Inputs must be contiguous CPU tensors.  Neither input is modified, and
    nonfinite checkpoint codes or overflowing/nonfinite scales are rejected.
    The shape of each tensor is preserved; layout packing is a separate step.
    """
    if (not isinstance(weight, torch.Tensor) or weight.device.type != "cpu"
            or weight.dtype != torch.float8_e4m3fn or not weight.is_contiguous()
            or not weight.numel() or weight.requires_grad):
        raise ValueError("expected a nonempty contiguous CPU E4M3FN weight")
    if (not isinstance(scales, torch.Tensor) or scales.device.type != "cpu"
            or scales.dtype != torch.float32 or not scales.is_contiguous()
            or not scales.numel() or scales.requires_grad
            or not bool(torch.isfinite(scales).all()) or bool((scales < 0).any())):
        raise ValueError("expected nonempty contiguous finite nonnegative CPU FP32 scales")
    adjusted_scales = scales * 2.0
    if not bool(torch.isfinite(adjusted_scales).all()):
        raise ValueError("doubling FP8 scales overflows FP32")

    source = weight.detach().view(torch.uint8).numpy().reshape(-1)
    result = np.empty(source.shape, dtype=np.uint8)
    total = source.size

    if total < _PARALLEL_THRESHOLD or _MAX_WORKERS <= 1:
        rounded = _reencode_chunk(source, result)
        if rounded < 0:
            raise ValueError("nonfinite OCP E4M3FN checkpoint code")
    else:
        chunk = max(_MIN_CHUNK_BYTES, min(_MAX_CHUNK_BYTES, (total + _MAX_WORKERS - 1) // _MAX_WORKERS))
        pool = _get_pool()
        futures = [
            pool.submit(_reencode_chunk, source[start:start + chunk], result[start:start + chunk])
            for start in range(0, total, chunk)
        ]
        rounded = 0
        nonfinite = False
        for fut in futures:
            cnt = fut.result()
            if cnt < 0:
                nonfinite = True
            else:
                rounded += cnt
        if nonfinite:
            raise ValueError("nonfinite OCP E4M3FN checkpoint code")

    encoded = torch.from_numpy(result.reshape(tuple(weight.shape))).view(torch.float8_e4m3fn)
    return encoded, adjusted_scales.contiguous(), rounded
