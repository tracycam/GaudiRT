"""Generic block-sparse scaled dot-product attention & pluggable routers for GaudiRT.

Provides:
  - ``block_sparse_sdpa``: thin wrapper over ``torch.ops.gaudirt.block_sparse_sdpa``
    (gather + batched ``sdpa_recomp_fwd_{hf8,bf16,f32}`` on Gaudi2).
  - ``block_topk``: thin wrapper over ``torch.ops.gaudirt.block_topk`` (on-device top-K
    along the last dimension returning ``int32`` indices).
  - ``BlockSparseRouter``: common router interface.
  - ``RadialBlockMask``: training-free ``O(L log L)`` 3D spatio-temporal radial static
    block mask with multimodal sink preservation (0 ms/layer routing).
  - ``PooledKVTopKRouter``: training-free content-adaptive block-mean-pooled ``Q @ K^T``
    Top-K router (SpargeAttn / Sol-Attn style) with mandatory sink & local window bias,
    running 100% on-device with zero host synchronization.
  - ``LearnedPredictorRouter``: pluggable interface for learned sparse attention
    predictors (e.g., Veda-Sparse tile-score predictors or FastVideo VSA gate modules).
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence, Tuple

import torch


def block_sparse_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_indices: torch.Tensor,
    block_size: int = 128,
    scale: Optional[float] = None,
    use_fp8: bool = True,
) -> torch.Tensor:
    """Compute block-sparse SDPA on Gaudi2.

    Args:
        query: ``[B, H_q, L_q, D_qk]`` (or 3D ``[H_q, L_q, D_qk]``) BF16/FP32 on ``gaudirt``.
        key: ``[B, H_kv, L_kv, D_qk]`` (or 3D) with ``H_q % H_kv == 0``.
        value: ``[B, H_kv, L_kv, D_v]`` (or 3D).
        block_indices: ``int32`` tensor of shape ``[B_idx, H_idx, N_q, K_sel]``
            (or rank 2/3, broadcastable to ``[B, H_q, N_q, K_sel]``), where
            ``N_q = ceil(L_q / block_size)`` and entries are KV block IDs in
            ``[0, ceil(L_kv / block_size))``.
        block_size: block size (positive multiple of 64; 128 or 256 recommended).
        scale: optional softmax scale (defaults to ``1 / sqrt(D_qk)``).
        use_fp8: if True (default), execute batched SDPA in dynamic FP8 E4M3
            (``sdpa_recomp_fwd_hf8``) with BF16 inputs/output.
    """
    return torch.ops.gaudirt.block_sparse_sdpa(
        query, key, value, block_indices, int(block_size), scale, bool(use_fp8)
    )


def block_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Select top-``k`` indices along the last dimension on-device (returns ``int32``)."""
    return torch.ops.gaudirt.block_topk(scores, int(k))


def pooled_kv_topk(
    query: torch.Tensor,
    key: torch.Tensor,
    prior_bias: Optional[torch.Tensor] = None,
    block_size: int = 128,
    k_sel: int = 0,
    keep_ratio: float = 0.2,
    is_seq_first: bool = False,
) -> torch.Tensor:
    """Fused on-device block-mean-pool(Q, K) -> Q_pool @ K_pool^T + prior_bias -> Top-K."""
    return torch.ops.gaudirt.pooled_kv_topk(
        query, key, prior_bias, int(block_size), int(k_sel), float(keep_ratio), bool(is_seq_first)
    )


def _resolve_k_sel(n_kv: int, keep_ratio: float, num_selected_blocks: Optional[int], min_k: int = 1) -> int:
    if num_selected_blocks is not None:
        k_sel = int(num_selected_blocks)
    else:
        if not (0.0 < keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")
        k_sel = int(round(n_kv * keep_ratio))
    return max(min_k, min(n_kv, k_sel))


def _sink_block_flags(
    seq_len: int,
    block_size: int,
    sink_ranges: Sequence[Tuple[int, int]],
) -> list[bool]:
    n_blocks = (seq_len + block_size - 1) // block_size
    is_sink = [False] * n_blocks
    for start, end in sink_ranges:
        s = max(0, int(start))
        e = min(seq_len, int(end))
        if e <= s:
            continue
        for b in range(s // block_size, (e - 1) // block_size + 1):
            is_sink[b] = True
    return is_sink


class BlockSparseRouter:
    """Base interface for block-sparse attention routers."""

    def __init__(self, block_size: int = 128) -> None:
        if block_size < 64 or (block_size % 64) != 0:
            raise ValueError(f"block_size must be a positive multiple of 64, got {block_size}")
        self.block_size = int(block_size)

    def select_blocks(self, query: torch.Tensor, key: torch.Tensor, **meta) -> torch.Tensor:
        raise NotImplementedError

    def __call__(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scale: Optional[float] = None,
        use_fp8: bool = True,
        **meta,
    ) -> torch.Tensor:
        indices = self.select_blocks(query, key, **meta)
        return block_sparse_sdpa(
            query,
            key,
            value,
            indices,
            block_size=self.block_size,
            scale=scale,
            use_fp8=use_fp8,
        )


class RadialBlockMask(BlockSparseRouter):
    """Training-free ``O(L log L)`` 3D spatio-temporal radial static block mask.

    Precomputes deterministic ``int32`` ``[1, 1, N, K_sel]`` block indices once on CPU
    and caches the uploaded device tensor per target device (0 ms/layer routing).

    Every query block always attends to:
      1. Itself (diagonal block).
      2. All global sink blocks (any token range outside video, e.g. text/audio tokens,
         plus any explicitly specified ``sink_ranges``).
      3. Local temporal window (``|f_q - f_k| <= local_temporal_window``) and Frame-0 anchor.
      4. Logarithmically decaying spatio-temporal radial bands across distant frames.
    """

    def __init__(
        self,
        seq_len: int,
        num_frames: int,
        frame_tokens: int,
        video_offset: int = 0,
        block_size: int = 128,
        keep_ratio: float = 0.20,
        num_selected_blocks: Optional[int] = None,
        local_temporal_window: int = 1,
        decay_factor: float = 1.0,
        anchor_frame_bonus: float = 12.0,
        sink_ranges: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> None:
        super().__init__(block_size=block_size)
        if seq_len <= 0 or num_frames <= 0 or frame_tokens <= 0:
            raise ValueError("seq_len, num_frames, and frame_tokens must be positive")
        video_end = video_offset + num_frames * frame_tokens
        if video_offset < 0 or video_end > seq_len:
            raise ValueError(
                f"video range [{video_offset}, {video_end}) exceeds seq_len={seq_len}"
            )

        self.seq_len = int(seq_len)
        self.num_frames = int(num_frames)
        self.frame_tokens = int(frame_tokens)
        self.video_offset = int(video_offset)
        self.n_blocks = (self.seq_len + self.block_size - 1) // self.block_size

        ranges: list[Tuple[int, int]] = []
        if video_offset > 0:
            ranges.append((0, video_offset))
        if video_end < seq_len:
            ranges.append((video_end, seq_len))
        if sink_ranges:
            ranges.extend(sink_ranges)

        is_sink = _sink_block_flags(self.seq_len, self.block_size, ranges)
        n_sink = sum(is_sink)
        self.k_sel = _resolve_k_sel(
            self.n_blocks, keep_ratio, num_selected_blocks, min_k=min(self.n_blocks, n_sink + 1)
        )

        # Compute representative (frame, normalized spatial pos) for each video block.
        blk_frame = [0.0] * self.n_blocks
        blk_pos = [0.0] * self.n_blocks
        for b in range(self.n_blocks):
            if is_sink[b]:
                continue
            t0 = max(video_offset, b * self.block_size)
            t1 = min(video_end, (b + 1) * self.block_size)
            mid = 0.5 * (t0 + t1 - 1) - video_offset
            blk_frame[b] = mid // frame_tokens
            blk_pos[b] = (mid % frame_tokens) / float(max(1, frame_tokens))

        # Precompute [1, 1, N, K_sel] int32 indices sorted per query block for sequential gather.
        idx_rows = []
        video_blocks = [b for b in range(self.n_blocks) if not is_sink[b]]
        for q_b in range(self.n_blocks):
            scores = torch.full((self.n_blocks,), -1e9, dtype=torch.float32)
            for k_b in range(self.n_blocks):
                if k_b == q_b:
                    scores[k_b] = 1e6
                elif is_sink[k_b]:
                    scores[k_b] = 5e5 - 1e-3 * k_b
                elif is_sink[q_b]:
                    # Sink queries (text/audio) attend uniformly across video timeline + sinks.
                    # Use bit-reversed / strided coverage across frames so audio stays synced.
                    scores[k_b] = 10.0 - 1e-4 * k_b
                else:
                    df = abs(blk_frame[q_b] - blk_frame[k_b])
                    dp = abs(blk_pos[q_b] - blk_pos[k_b])
                    if df <= local_temporal_window:
                        s = 100.0 - 2.0 * df - 0.5 * dp
                    else:
                        # Radial O(L log L) decay: spatial band narrows as log2(temporal distance).
                        s = 10.0 / (1.0 + decay_factor * math.log2(df + 1.0)) - 2.0 * dp
                    if blk_frame[k_b] == 0.0:
                        s += anchor_frame_bonus
                    scores[k_b] = s

            if is_sink[q_b] and video_blocks:
                # For sink queries, pick all sink blocks + evenly strided video blocks.
                sink_ids = [b for b in range(self.n_blocks) if is_sink[b]]
                rem = self.k_sel - len(sink_ids)
                chosen = list(sink_ids)
                if rem > 0:
                    if rem >= len(video_blocks):
                        chosen.extend(video_blocks)
                    else:
                        step = len(video_blocks) / float(rem)
                        for j in range(rem):
                            chosen.append(video_blocks[min(len(video_blocks) - 1, int(j * step))])
                chosen = sorted(set(chosen))
                # Pad if deduplication shrank count (only if k_sel > len(chosen)).
                if len(chosen) < self.k_sel:
                    chosen_set = set(chosen)
                    for b in range(self.n_blocks):
                        if b not in chosen_set:
                            chosen.append(b)
                            chosen_set.add(b)
                            if len(chosen) == self.k_sel:
                                break
                    chosen.sort()
                idx_rows.append(chosen[: self.k_sel])
            else:
                topk_ids = torch.topk(scores, k=self.k_sel, largest=True).indices.tolist()
                topk_ids.sort()
                idx_rows.append(topk_ids)

        self._cpu_indices = torch.tensor(idx_rows, dtype=torch.int32).view(1, 1, self.n_blocks, self.k_sel)
        self._device_cache: dict[torch.device, torch.Tensor] = {}

    def indices_for(self, device: torch.device) -> torch.Tensor:
        dev = torch.device(device)
        cached = self._device_cache.get(dev)
        if cached is None:
            cached = self._cpu_indices.to(dev)
            self._device_cache[dev] = cached
        return cached

    def select_blocks(self, query: torch.Tensor, key: torch.Tensor, **meta) -> torch.Tensor:
        del key, meta
        return self.indices_for(query.device)


class PooledKVTopKRouter(BlockSparseRouter):
    """Training-free content-adaptive block-mean-pooled ``Q @ K^T`` Top-K router.

    Computes block-level mean-pooled ``Q_pool`` and ``K_pool`` directly on-device,
    scores ``Q_pool @ K_pool^T`` with mandatory diagonal/local-window/sink prior bias,
    and selects exact top-``K_sel`` KV blocks per head via ``gaudirt.ops.block_topk``.
    Fully traceable by ``gaudirt.compiler.compile`` with zero host synchronization.
    """

    def __init__(
        self,
        block_size: int = 128,
        keep_ratio: float = 0.20,
        num_selected_blocks: Optional[int] = None,
        local_window_blocks: int = 1,
        sink_ranges: Sequence[Tuple[int, int]] = (),
        prior_bias_value: float = 1e4,
    ) -> None:
        super().__init__(block_size=block_size)
        self.keep_ratio = float(keep_ratio)
        self.num_selected_blocks = num_selected_blocks
        self.local_window_blocks = int(local_window_blocks)
        self.sink_ranges = tuple((int(s), int(e)) for s, e in sink_ranges)
        self.prior_bias_value = float(prior_bias_value)
        self._prior_cache: dict[tuple, torch.Tensor] = {}

    def build_prior_bias(
        self,
        l_q: int,
        l_kv: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        n_q = (l_q + self.block_size - 1) // self.block_size
        n_kv = (l_kv + self.block_size - 1) // self.block_size
        key = (n_q, n_kv, l_kv, dtype, torch.device(device))
        cached = self._prior_cache.get(key)
        if cached is not None:
            return cached

        bias = torch.zeros((1, n_q, n_kv), dtype=torch.float32)
        if self.local_window_blocks >= 0 and n_q == n_kv:
            for q_b in range(n_q):
                lo = max(0, q_b - self.local_window_blocks)
                hi = min(n_kv, q_b + self.local_window_blocks + 1)
                bias[:, q_b, lo:hi] = 0.5 * self.prior_bias_value
        elif self.local_window_blocks >= 0:
            # Cross-length diagonal alignment fallback.
            for q_b in range(n_q):
                center = min(n_kv - 1, int(round(q_b * (n_kv / float(max(1, n_q))))))
                lo = max(0, center - self.local_window_blocks)
                hi = min(n_kv, center + self.local_window_blocks + 1)
                bias[:, q_b, lo:hi] = 0.5 * self.prior_bias_value
        if self.sink_ranges:
            is_sink_kv = _sink_block_flags(l_kv, self.block_size, self.sink_ranges)
            for k_b, flag in enumerate(is_sink_kv):
                if flag:
                    bias[:, :, k_b] = 1.5 * self.prior_bias_value
        if n_q == n_kv:
            for q_b in range(n_q):
                bias[:, q_b, q_b] = 2.0 * self.prior_bias_value

        dev_bias = bias.to(device=device, dtype=dtype)
        self._prior_cache[key] = dev_bias
        return dev_bias

    def select_blocks(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        prior_bias: Optional[torch.Tensor] = None,
        is_seq_first: bool = False,
        **meta,
    ) -> torch.Tensor:
        del meta
        if prior_bias is None and not torch.compiler.is_compiling():
            l_q = int(query.shape[-3] if is_seq_first else query.shape[-2])
            l_kv = int(key.shape[-3] if is_seq_first else key.shape[-2])
            prior_bias = self.build_prior_bias(l_q, l_kv, query.dtype, query.device)
        k_sel = 0 if self.num_selected_blocks is None else int(self.num_selected_blocks)
        return pooled_kv_topk(
            query,
            key,
            prior_bias=prior_bias,
            block_size=self.block_size,
            k_sel=k_sel,
            keep_ratio=self.keep_ratio,
            is_seq_first=is_seq_first,
        )


class LearnedPredictorRouter(BlockSparseRouter):
    """Pluggable router for learned sparse attention predictors (Veda-Sparse / FastVideo VSA).

    Wraps an arbitrary predictor callable / ``nn.Module``:
      - If ``returns_indices=False`` (default): ``predictor(query, key, **meta)`` returns
        dense block scores ``[B_or_1, H_or_1, N_q, N_kv]`` (BF16/FP32 on ``gaudirt``),
        which are optionally combined with ``prior_bias`` and fed into ``block_topk``.
      - If ``returns_indices=True``: ``predictor(query, key, **meta)`` directly returns
        ``int32`` block indices ``[B_or_1, H_or_1, N_q, K_sel]``.
    """

    def __init__(
        self,
        predictor: Callable[..., torch.Tensor],
        block_size: int = 128,
        keep_ratio: float = 0.15,
        num_selected_blocks: Optional[int] = None,
        returns_indices: bool = False,
        prior_bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__(block_size=block_size)
        self.predictor = predictor
        self.keep_ratio = float(keep_ratio)
        self.num_selected_blocks = num_selected_blocks
        self.returns_indices = bool(returns_indices)
        self.prior_bias = prior_bias

    def select_blocks(self, query: torch.Tensor, key: torch.Tensor, **meta) -> torch.Tensor:
        out = self.predictor(query, key, **meta)
        if self.returns_indices:
            if out.dtype != torch.int32:
                raise TypeError(
                    f"LearnedPredictorRouter(returns_indices=True) requires int32 indices, got {out.dtype}"
                )
            return out
        if self.prior_bias is not None:
            out = out + self.prior_bias
        n_kv = int(out.shape[-1])
        k_sel = _resolve_k_sel(n_kv, self.keep_ratio, self.num_selected_blocks)
        return block_topk(out, k_sel)


__all__ = [
    "block_sparse_sdpa",
    "block_topk",
    "pooled_kv_topk",
    "BlockSparseRouter",
    "RadialBlockMask",
    "PooledKVTopKRouter",
    "LearnedPredictorRouter",
]
