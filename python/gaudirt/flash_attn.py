"""FlashAttention-compatible dense/KV-cache attention over `gaudirt::_sdpa_validated`."""

from __future__ import annotations

import torch


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: float | None = None,
    causal: bool = False,
    window_size: tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: torch.Tensor | None = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> torch.Tensor:
    """FlashAttention-2/3 compatible `[B, S, H, D]` attention backed by GaudiRT MME SDPA.

    Handles FlashAttention's bottom-right causal alignment (`k_idx <= q_idx + (L_k - L_q)`)
    when `L_q != L_k` and runs directly on seq-first `[B, S, H, D]` without transposing.
    """
    del deterministic
    if dropout_p != 0.0 or alibi_slopes is not None or return_attn_probs or softcap != 0.0:
        raise ValueError(
            "gaudirt.flash_attn_func does not support dropout, alibi_slopes, "
            "return_attn_probs, or dense softcap"
        )
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"gaudirt.flash_attn_func expects 4D [B, S, H, D] tensors, "
            f"got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )

    attn_mask = None
    win_l, win_r = int(window_size[0]), int(window_size[1])
    lq, lk = q.shape[1], k.shape[1]
    if win_l >= 0 or win_r >= 0 or (causal and lq != lk and lq > 1):
        q_idx = torch.arange(lq, device="cpu")[:, None]
        k_idx = torch.arange(lk, device="cpu")[None, :]
        offset = lk - lq
        allow = torch.ones((lq, lk), dtype=torch.bool)
        if causal:
            allow &= k_idx <= (q_idx + offset)
        if win_l >= 0:
            allow &= k_idx >= (q_idx + offset - win_l)
        if win_r >= 0:
            allow &= k_idx <= (q_idx + offset + win_r)
        attn_mask = torch.where(allow, 0.0, float("-inf")).to(dtype=q.dtype, device=q.device)
        causal_flag = False
    elif causal and lq == 1:
        # Bottom-right causal alignment for L_q == 1 attends to all keys 0..L_k-1.
        causal_flag = False
    else:
        causal_flag = bool(causal)

    has_scale = softmax_scale is not None
    scale = float(q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale)
    return torch.ops.gaudirt._sdpa_validated.default(
        q,
        k,
        v,
        attn_mask,
        causal_flag,
        has_scale,
        scale,
        bool(q.shape[2] != k.shape[2]),
        True,
    )


__all__ = ["flash_attn_func"]
