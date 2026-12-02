"""GaudiRT PyTorch PrivateUse1 & c10d distributed backend."""

import atexit
import os
import sys
from pathlib import Path

from ._module_fence import (
    _assert_allowed_visible_modules,
    _parse_allowed_modules,
    _resolve_fenced_module_id,
)

if os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") != "0":
    raise RuntimeError("set TORCH_DEVICE_BACKEND_AUTOLOAD=0 before importing torch")
if "PT_HPU_LAZY_MODE" in os.environ:
    raise RuntimeError("PT_HPU_LAZY_MODE is incompatible with GaudiRT")


def _audit_legacy_bridge():
    if any(name == "habana_frameworks" or name.startswith("habana_frameworks.")
           for name in sys.modules):
        raise RuntimeError("GaudiRT: legacy Python bridge is loaded")
    with open("/proc/self/maps", encoding="utf-8") as maps:
        mapped = maps.read().lower()
    if any(name in mapped for name in ("libhabana_pytorch", "gaudi-pytorch-bridge",
                                       "habana_frameworks")):
        raise RuntimeError("GaudiRT: legacy bridge library is mapped")


def _ensure_gc_kernel_path():
    existing = os.environ.get("GC_KERNEL_PATH", "")
    if "libgaudi_kernels_bundle.so" in existing:
        return
    import importlib.util
    candidates = []
    spec = importlib.util.find_spec("_gaudirt_C")
    if spec and spec.origin:
        ext_dir = Path(spec.origin).resolve().parent
        candidates.append(ext_dir / "libgaudi_kernels_bundle.so")
        candidates.append(ext_dir / "gaudirt" / "libgaudi_kernels_bundle.so")
    pkg_dir = Path(__file__).resolve().parent
    candidates.append(pkg_dir / "libgaudi_kernels_bundle.so")
    repo_root = pkg_dir.parent.parent
    candidates.append(repo_root / "build" / "libgaudi_kernels_bundle.so")
    for path in candidates:
        if path.is_file():
            tail = existing if existing else "/usr/lib/habanalabs/libtpc_kernels.so"
            os.environ["GC_KERNEL_PATH"] = f"{path}:{tail}"
            return


_audit_legacy_bridge()
_assert_allowed_visible_modules()
_ensure_gc_kernel_path()
import torch
import torch.distributed as _dist
import _gaudirt_C as _C
_audit_legacy_bridge()


def _resolve_device_index(device=None) -> int:
    count = _C.device_count()
    if device is None:
        idx = _C.current_device()
    elif isinstance(device, bool):
        raise ValueError(f"GaudiRT: invalid device {device!r}")
    elif isinstance(device, int):
        idx = device
    elif isinstance(device, str):
        if device == "gaudirt":
            idx = _C.current_device()
        elif device.startswith("gaudirt:"):
            tail = device.split(":", 1)[1]
            if not tail.isdigit():
                raise ValueError(f"GaudiRT: invalid device {device!r}")
            idx = int(tail)
        else:
            raise ValueError(f"GaudiRT: invalid device {device!r}")
    elif isinstance(device, torch.device):
        if device.type != "gaudirt":
            raise ValueError(f"GaudiRT: invalid device {device!r}")
        idx = _C.current_device() if device.index is None else int(device.index)
    else:
        raise ValueError(f"GaudiRT: invalid device {device!r}")
    if idx < 0 or idx >= count:
        raise ValueError(f"GaudiRT: device index {idx} out of range for visible count {count}")
    return idx


def _check_active_device(device=None) -> int:
    idx = _resolve_device_index(device)
    active = _C.current_device()
    if idx != active:
        raise ValueError(
            f"GaudiRT: process active device is gaudirt:{active}, cannot query gaudirt:{idx}"
        )
    return idx


class Stream(torch.Stream):
    def __new__(cls, device=None, priority=0):
        idx = _resolve_device_index(device)
        return super().__new__(cls, device=f"gaudirt:{idx}", priority=priority)


class Event:
    def __new__(cls, enable_timing=False, blocking=False, interprocess=False):
        if blocking or interprocess:
            raise ValueError("GaudiRT: blocking and interprocess events are unsupported")
        idx = _C.current_device()
        return torch.Event(device=f"gaudirt:{idx}", enable_timing=enable_timing)


def set_device(device):
    idx = _resolve_device_index(device)
    _C.set_device(idx)


def current_stream(device=None):
    idx = _resolve_device_index(device)
    return torch.accelerator.current_stream(idx)


def stream(value):
    if not isinstance(value, torch.Stream) or value.device.type != "gaudirt":
        raise ValueError("GaudiRT: expected a gaudirt stream")
    return value


StreamContext = stream


@torch.library.register_fake("gaudirt::rms_norm")
def _fake_rms_norm(input, weight, epsilon, weight_offset=0.0):
    return torch.empty_like(input, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::fused_add_rms_norm")
def _fake_fused_add_rms_norm(input, residual, weight, epsilon, weight_offset=0.0):
    if input.ndim >= 1 and residual.ndim >= 1:
        torch._check(residual.shape[0] == input.shape[0])
    return (torch.empty_like(input, memory_format=torch.contiguous_format),
            torch.empty_like(residual, memory_format=torch.contiguous_format))


@torch.library.register_fake("gaudirt::silu_and_mul")
def _fake_silu_and_mul(input, clamp_limit=0.0):
    del clamp_limit
    return input.new_empty((*input.shape[:-1], input.shape[-1] // 2))


@torch.library.register_fake("gaudirt::gelu_and_mul")
def _fake_gelu_and_mul(input, approximate="none"):
    return input.new_empty((*input.shape[:-1], input.shape[-1] // 2))


@torch.library.register_fake("gaudirt::block_fp8_linear")
def _fake_block_fp8_linear(input, weight, scales, bias=None):
    return input.new_empty((*input.shape[:-1], weight.shape[1]))


@torch.library.register_fake("gaudirt::fp8_linear")
def _fake_fp8_linear(input, weight, scales, bias=None):
    return input.new_empty((*input.shape[:-1], weight.shape[0]))


@torch.library.register_fake("gaudirt::paged_attn")
def _fake_paged_attn(query, key, value, key_pool, value_pool, metadata, head_dim, scale,
                     softcap=0.0, sliding_window=-1):
    torch._check(key.shape[0] == query.shape[0])
    torch._check(value.shape[0] == query.shape[0])
    return torch.empty_like(query, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::_paged_attn_validated")
def _fake_paged_attn_validated(query, key, value, key_pool, value_pool, locations,
                               requests, positions, mapping, header, head_dim, scale,
                               softcap=0.0, sliding_window=-1):
    torch._check(key.shape[0] == query.shape[0])
    torch._check(value.shape[0] == query.shape[0])
    torch._check(locations.shape[0] == query.shape[0])
    torch._check(requests.shape[0] == query.shape[0])
    torch._check(positions.shape[0] == query.shape[0])
    return torch.empty_like(query, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::rotary_embedding")
def _fake_rotary_embedding(query, key, cache, metadata, head_dim, rotary_dim, is_neox):
    torch._check(key.shape[0] == query.shape[0])
    return (torch.empty_like(query, memory_format=torch.contiguous_format),
            torch.empty_like(key, memory_format=torch.contiguous_format))


@torch.library.register_fake("gaudirt::rotary_embedding_positions")
def _fake_rotary_embedding_positions(query, key, cache, positions, head_dim, rotary_dim, is_neox):
    torch._check(key.shape[0] == query.shape[0])
    torch._check(positions.shape[0] == query.shape[0])
    return (torch.empty_like(query, memory_format=torch.contiguous_format),
            torch.empty_like(key, memory_format=torch.contiguous_format))


@torch.library.register_fake("gaudirt::_rotary_embedding_validated")
def _fake_rotary_embedding_validated(query, key, cache, positions, header, context,
                                     head_dim, rotary_dim, is_neox):
    torch._check(key.shape[0] == query.shape[0])
    torch._check(positions.shape[0] == query.shape[0])
    return (torch.empty_like(query, memory_format=torch.contiguous_format),
            torch.empty_like(key, memory_format=torch.contiguous_format))


@torch.library.register_fake("gaudirt::softcap_")
def _fake_softcap_inplace(logits, cap):
    return logits


@torch.library.register_fake("gaudirt::sample_from_logits")
def _fake_sample_from_logits(logits, temperatures, top_ps, top_ks, min_ps,
                             seeds=None, positions=None, nan_to_neg_inf=True):
    return logits.new_empty((logits.shape[0],), dtype=torch.int32)


@torch.library.register_fake("gaudirt::rms_norm_gated")
def _fake_rms_norm_gated(x, gate, weight, epsilon, gate_mode, norm_before_gate):
    torch._check(gate.shape == x.shape)
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::mxfp4_linear")
def _fake_mxfp4_linear(input, weight, weight_scale, bias=None):
    return input.new_empty((*input.shape[:-1], weight.shape[0]))


@torch.library.register_fake("gaudirt::_moe_router_topk_validated")
def _fake_moe_router_topk_validated(logits, correction_bias, top_k, scoring_mode,
                                    renormalize, routed_scale):
    t = logits.shape[0]
    return (logits.new_empty((t, top_k), dtype=torch.float32),
            logits.new_empty((t, top_k), dtype=torch.int32))


@torch.library.register_fake("gaudirt::_fused_moe_validated")
def _fake_fused_moe_validated(hidden_states, w13_weight, w2_weight, topk_weights, topk_ids,
                              w13_scale, w2_scale, quant_mode, activation_mode,
                              ep_rank, ep_size, clamp_limit=0.0,
                              w13_col_exp=None, w2_col_exp=None):
    del w13_col_exp, w2_col_exp
    torch._check(topk_weights.shape[0] == hidden_states.shape[0])
    torch._check(topk_ids.shape[0] == hidden_states.shape[0])
    return torch.empty_like(hidden_states, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::_causal_conv1d_update_validated")
def _fake_causal_conv1d_update_validated(x, conv_state, weight_t, bias, state_indices,
                                         apply_silu, pad_slot_id):
    torch._check(state_indices.shape[0] == x.shape[0])
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::_causal_conv1d_fn_validated")
def _fake_causal_conv1d_fn_validated(x, conv_state, weight_t, bias, query_start_loc,
                                     cache_indices, has_initial_state, apply_silu,
                                     pad_slot_id):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::_gdn_recurrent_validated")
def _fake_gdn_recurrent_validated(q, k, v, a_or_g, b_or_beta, A_log, dt_bias,
                                  query_start_loc, cache_indices, has_initial_state,
                                  ssm_state, q_scale, gate_lower_bound=0.0):
    torch._check(k.shape[0] == q.shape[0])
    torch._check(v.shape[0] == q.shape[0])
    return torch.empty_like(v, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::_gdn_attn_validated")
def _fake_gdn_attn_validated(mixed_qkv, conv_state, weight_t, bias, a_or_g, b_or_beta,
                             A_log, dt_bias, query_start_loc, cache_indices,
                             has_initial_state, ssm_state, num_k_heads, num_v_heads,
                             head_k_dim, head_v_dim, apply_silu, pad_slot_id,
                             is_decode, q_scale, gate_lower_bound=0.0):
    t = mixed_qkv.shape[0]
    torch._check(a_or_g.shape[0] == t)
    torch._check(b_or_beta.shape[0] == t)
    return mixed_qkv.new_empty((t, num_v_heads, head_v_dim))


@torch.library.register_fake("gaudirt::_mamba_slot_clear_")
def _fake_mamba_slot_clear_(state, slots):
    return None


@torch.library.register_fake("gaudirt::_mamba_slot_copy_")
def _fake_mamba_slot_copy_(state, src_slots, dst_slots):
    return None


@torch.library.register_fake("gaudirt::_rank_sum_validated")
def _fake_rank_sum_validated(gathered, world_size):
    torch._check(world_size >= 2 and world_size <= 8)
    out_shape = (gathered.shape[0] // world_size, *gathered.shape[1:])
    return gathered.new_empty(out_shape)


@torch.library.register_fake("gaudirt::_sdpa_validated")
def _fake_sdpa_validated(query, key, value, attn_mask, is_causal, has_scale, scale, enable_gqa,
                         is_seq_first=False):
    del key, attn_mask, is_causal, has_scale, scale, enable_gqa, is_seq_first
    return query.new_empty((*query.shape[:-1], value.shape[-1]))


@torch.library.register_fake("gaudirt::sdpa_with_sink")
def _fake_sdpa_with_sink(query, key, value, sinks, attn_mask=None, is_causal=False, scale=None,
                         enable_gqa=False, is_seq_first=False):
    del key, sinks, attn_mask, is_causal, scale, enable_gqa, is_seq_first
    return query.new_empty((*query.shape[:-1], value.shape[-1]))


@torch.library.register_fake("gaudirt::_sdpa_with_sink_validated")
def _fake_sdpa_with_sink_validated(query, key, value, sinks, attn_mask, is_causal, has_scale,
                                   scale, enable_gqa, is_seq_first=False):
    del key, sinks, attn_mask, is_causal, has_scale, scale, enable_gqa, is_seq_first
    return query.new_empty((*query.shape[:-1], value.shape[-1]))


@torch.library.register_fake("gaudirt::swiglu_oai")
def _fake_swiglu_oai(gate_up, alpha=1.702, limit=7.0, up_bias=1.0):
    del alpha, limit, up_bias
    return gate_up.new_empty((*gate_up.shape[:-1], gate_up.shape[-1] // 2))


@torch.library.register_fake("gaudirt::apply_rope")
def _fake_apply_rope(x, sin, cos, mode=1):
    del sin, cos, mode
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.register_fake("gaudirt::block_sparse_sdpa")
def _fake_block_sparse_sdpa(query, key, value, block_indices, block_size=128, scale=None,
                            use_fp8=True):
    del key, block_indices, block_size, scale, use_fp8
    return query.new_empty((*query.shape[:-1], value.shape[-1]))


@torch.library.register_fake("gaudirt::_block_sparse_sdpa_validated")
def _fake_block_sparse_sdpa_validated(query, key, value, block_indices, block_size, has_scale,
                                      scale, use_fp8, is_seq_first=False):
    del key, block_indices, block_size, has_scale, scale, use_fp8, is_seq_first
    return query.new_empty((*query.shape[:-1], value.shape[-1]))


@torch.library.register_fake("gaudirt::block_topk")
def _fake_block_topk(scores, k):
    return scores.new_empty((*scores.shape[:-1], int(k)), dtype=torch.int32)


@torch.library.register_fake("gaudirt::pooled_kv_topk")
def _fake_pooled_kv_topk(query, key, prior_bias=None, block_size=128, k_sel=0, keep_ratio=0.2,
                         is_seq_first=False):
    del prior_bias
    b = 1 if query.ndim == 3 else query.shape[0]
    h_q = query.shape[-2] if is_seq_first else query.shape[-3]
    l_q = query.shape[-3] if is_seq_first else query.shape[-2]
    l_kv = key.shape[-3] if is_seq_first else key.shape[-2]
    n_q = (l_q + block_size - 1) // block_size
    n_kv = (l_kv + block_size - 1) // block_size
    resolved_k = k_sel if k_sel > 0 else max(1, min(int(n_kv), int(round(int(n_kv) * float(keep_ratio)))))
    return query.new_empty((b, h_q, n_q, resolved_k), dtype=torch.int32)


@torch.library.register_fake("gaudirt::adaln_modulate")
def _fake_adaln_modulate(x, mod_table, adaln_idx, gamma, epsilon, shift_chunk, scale_chunk):
    del mod_table, adaln_idx, gamma, epsilon, shift_chunk, scale_chunk
    return torch.empty_like(x)


@torch.library.register_fake("gaudirt::gated_residual_add")
def _fake_gated_residual_add(residual, sub, mod_table, adaln_idx, gate_chunk):
    del sub, mod_table, adaln_idx, gate_chunk
    return torch.empty_like(residual)


@torch.library.register_fake("gaudirt::mhc_pre")
def _fake_mhc_pre(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters):
    del fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters
    s, total = residual.shape
    return (
        residual.new_empty((s, total // 4)),
        residual.new_empty((s, 16), dtype=torch.float32),
        residual.new_empty((s, 4), dtype=torch.float32),
    )


@torch.library.register_fake("gaudirt::mhc_post")
def _fake_mhc_post(x, residual, h_post, h_res):
    torch._check(x.shape[0] == residual.shape[0])
    torch._check(h_post.shape[0] == residual.shape[0])
    torch._check(h_res.shape[0] == residual.shape[0])
    return torch.empty_like(residual)


@torch.library.register_fake("gaudirt::act_qdq_fp8_g32")
def _fake_act_qdq_fp8_g32(x):
    return torch.empty_like(x)


@torch.library.register_fake("gaudirt::mhc_mix_stats")
def _fake_mhc_mix_stats(residual, fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters):
    del fn, hc_scale, hc_base, rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters
    s = residual.shape[0]
    return (
        residual.new_empty((s, 4), dtype=torch.float32),
        residual.new_empty((s, 4), dtype=torch.float32),
        residual.new_empty((s, 16), dtype=torch.float32),
    )


@torch.library.register_fake("gaudirt::mhc_combine")
def _fake_mhc_combine(residual, pre):
    torch._check(pre.shape[0] == residual.shape[0])
    s, total = residual.shape
    return residual.new_empty((s, total // 4))


@torch.library.register_fake("gaudirt::engram_gate")
def _fake_engram_gate(streams, kv, gate_product, epsilon, clamp_value):
    torch._check(kv.shape[0] == streams.shape[0])
    del gate_product, epsilon, clamp_value
    return torch.empty_like(streams)


@torch.library.register_fake("gaudirt::rope_tail")
def _fake_rope_tail(x, rope_table, positions, rope_dim, inverse=False):
    torch._check(positions.shape[0] == x.shape[0])
    del rope_table, rope_dim, inverse
    return torch.empty_like(x)


@torch.library.register_fake("gaudirt::grouped_linear")
def _fake_grouped_linear(x, weight):
    return x.new_empty((x.shape[0], x.shape[1], weight.shape[1]))


@torch.library.register_fake("gaudirt::dsv4_key_source_select")
def _fake_dsv4_key_source_select(
    x_norm, q_lora, seq_slot, positions, first_pos, bucket_meta,
    wkv_comp, wgate_comp, comp_norm, idx_wk, idx_k_norm, idx_wq, idx_weights_proj,
    rope_table, rope_pairs, compressed_cache, index_cache, comp_kv_state, comp_score_state,
    ratio, top_k, sequences, slot_capacity, rms_eps,
):
    torch._check(q_lora.shape[0] == x_norm.shape[0])
    torch._check(seq_slot.shape[0] == x_norm.shape[0])
    torch._check(positions.shape[0] == x_norm.shape[0])
    torch._check(first_pos.shape[0] == x_norm.shape[0])
    del bucket_meta, wkv_comp, wgate_comp
    del comp_norm, idx_wk, idx_k_norm, idx_wq, idx_weights_proj, rope_table, rope_pairs
    del compressed_cache, index_cache, comp_kv_state, comp_score_state, ratio, sequences, slot_capacity, rms_eps
    return x_norm.new_empty((x_norm.shape[0], int(top_k)), dtype=torch.int32)


@torch.library.register_fake("gaudirt::dsv4_sparse_attn")
def _fake_dsv4_sparse_attn(
    q, kv, seq_slot, positions, first_pos, sink, window_pool,
    compressed_cache, selection, sequences, window_size, softmax_scale,
):
    torch._check(kv.shape[0] == q.shape[0])
    torch._check(seq_slot.shape[0] == q.shape[0])
    torch._check(positions.shape[0] == q.shape[0])
    torch._check(first_pos.shape[0] == q.shape[0])
    if selection is not None:
        torch._check(selection.shape[0] == q.shape[0])
    del sink, window_pool, compressed_cache
    del sequences, window_size, softmax_scale
    return torch.empty_like(q)


MAX_BUCKET_ROWS = int(_C._max_bucket_rows)


torch.utils.rename_privateuse1_backend("gaudirt")
torch._register_device_module("gaudirt", sys.modules[__name__])
torch.utils.generate_methods_for_privateuse1_backend(for_packed_sequence=False)


def _create_gaudirt_process_group(dist_opts, pg_opts=None):
    del pg_opts
    group_id = getattr(dist_opts, "group_id", "") or ""
    return _C._create_process_group_gaudirt(
        dist_opts.store,
        int(dist_opts.group_rank),
        int(dist_opts.group_size),
        str(group_id),
    )


if "gaudirt" not in _dist.Backend.backend_list:
    _dist.Backend.register_backend(
        "gaudirt",
        _create_gaudirt_process_group,
        extended_api=True,
        devices=["gaudirt"],
    )


def configure_default_runtime(hbm_bytes=256 * 1024 * 1024, pinned_bytes=8 * 1024 * 1024):
    _assert_allowed_visible_modules(require_explicit_visible=True)
    _C.configure_default_runtime(hbm_bytes, pinned_bytes)


def initialize_current_device(hbm_bytes=256 * 1024 * 1024, pinned_bytes=8 * 1024 * 1024):
    _assert_allowed_visible_modules(require_explicit_visible=True)
    _C.initialize_current_device(hbm_bytes, pinned_bytes)


def initialize(module_id=None, hbm_bytes=256 * 1024 * 1024, pinned_bytes=8 * 1024 * 1024):
    resolved = _resolve_fenced_module_id(module_id)
    if resolved is None:
        _C.initialize_current_device(hbm_bytes, pinned_bytes)
    else:
        _C.initialize(resolved, hbm_bytes, pinned_bytes)


def _reserve_rotary_cache(cache):
    """Keep the logical lookup extent while reserving static descriptor storage."""
    if (cache.device.type not in ("cpu", "gaudirt") or cache.dtype != torch.bfloat16 or
            cache.ndim != 2 or not cache.is_contiguous() or min(cache.shape) <= 0):
        raise ValueError("GaudiRT: rotary cache must be a contiguous BF16 matrix")
    max_static = int(_C._max_rotary_static_rows)
    rows = (
        int(_C._rotary_static_rows_for(int(cache.shape[0])))
        if cache.shape[0] <= max_static
        else int(cache.shape[0])
    )
    target_device = (
        cache.device if cache.device.type == "gaudirt"
        else torch.device(f"gaudirt:{_C.current_device()}")
    )
    storage = torch.empty((rows, cache.shape[1]), device=target_device, dtype=cache.dtype)
    visible = storage.narrow(0, 0, cache.shape[0])
    visible.copy_(cache, non_blocking=True)
    return visible


def validated_token_ids(metadata):
    """Return logical token IDs that have passed the batch metadata gate."""
    tokens = metadata.token_ids()
    vocabulary = metadata.vocabulary()
    if vocabulary <= 0:
        raise ValueError("GaudiRT: token metadata has no validated vocabulary")
    tokens._gaudirt_validated_vocab = vocabulary
    return tokens


def validated_last_token_indices(metadata):
    """Return one validated last-row index per request in the current batch."""
    indices = metadata.last_token_indices()
    indices._gaudirt_validated_rows = metadata.rows()
    return indices


def mark_static(tensor):
    """Mark a persistent non-Parameter device tensor for static recipe address binding."""
    if tensor is not None and isinstance(tensor, torch.Tensor):
        if not torch.compiler.is_compiling():
            tensor._gaudirt_static_binding = True
            torch._dynamo.mark_static(tensor)
    return tensor


def is_initialized():
    return _C.is_initialized()


def mem_get_info(device=None):
    _check_active_device(device)
    return _C.memory_info()


def physical_mem_get_info(device=None):
    _check_active_device(device)
    return _C.physical_memory_info()


def shutdown():
    _C.shutdown()


def synchronize(device=None):
    _check_active_device(device)
    _C.synchronize()


def is_available():
    return True


def get_amp_supported_dtype():
    return [torch.bfloat16]


def device_count():
    return _C.device_count()


def current_device():
    return _C.current_device()


def visible_module_for_device(device=None):
    return _C.visible_module_for_device(_resolve_device_index(device))


def _is_in_bad_fork():
    return False


def largest_free_block(device=None):
    """Largest block the runtime allocator can still hand out, in bytes."""
    if device is not None:
        _check_active_device(device)
    return _C.largest_free_block()


def memory_allocated(device=None):
    if device is not None:
        _check_active_device(device)
    return _C.memory_allocated()


def max_memory_allocated(device=None):
    if device is not None:
        _check_active_device(device)
    return _C.max_memory_allocated()


def empty_cache():
    _C.empty_cache()


def recipe_cache_stats():
    return _C.recipe_cache_stats()


_unhandled_exception = False
_prev_excepthook = sys.excepthook


def _gaudirt_excepthook(exc_type, exc_value, exc_tb):
    global _unhandled_exception
    _unhandled_exception = True
    try:
        name = getattr(exc_type, "__name__", "Exception")
        _C._abort_process_groups(f"python_exception:{name}")
    except Exception:
        pass
    _prev_excepthook(exc_type, exc_value, exc_tb)


sys.excepthook = _gaudirt_excepthook


def _exit_audit():
    try:
        _audit_legacy_bridge()
        _C._shutdown_at_exit(_unhandled_exception)
    except Exception as error:
        print(error, file=sys.stderr, flush=True)
        os._exit(1)


from .fx_collectives import register_collective_op, register_comm_group_resolver  # noqa: E402
from .compiler import compile, gaudirt_backend  # noqa: E402

_aten_composite_lib = torch.library.Library("aten", "IMPL")


def _gaudirt_linalg_vector_norm(self, ord=2.0, dim=None, keepdim=False, *, dtype=None):
    out_dtype = dtype if dtype is not None else (self.dtype if self.is_floating_point() else torch.float32)
    acc_dtype = torch.float32 if out_dtype in (torch.bfloat16, torch.float16) else out_dtype
    x = self.to(acc_dtype)
    if dim is None or len(dim) == 0:
        dims = list(range(x.ndim))
    else:
        dims = [d % x.ndim for d in dim]
    p = float(ord)
    if p == 2.0:
        res = torch.sqrt(torch.sum(x * x, dim=dims, keepdim=keepdim))
    elif p == 1.0:
        res = torch.sum(torch.abs(x), dim=dims, keepdim=keepdim)
    elif p == float("inf"):
        res = torch.abs(x)
        for d in sorted(dims, reverse=True):
            res = torch.amax(res, dim=d, keepdim=keepdim)
    elif p == float("-inf"):
        res = -torch.abs(x)
        for d in sorted(dims, reverse=True):
            res = torch.amax(res, dim=d, keepdim=keepdim)
        res = -res
    elif p == 0.0:
        res = torch.sum((x != 0).to(acc_dtype), dim=dims, keepdim=keepdim)
    else:
        res = torch.pow(torch.sum(torch.pow(torch.abs(x), p), dim=dims, keepdim=keepdim), 1.0 / p)
    return res.to(out_dtype)


def _gaudirt_linalg_vector_norm_out(self, ord=2.0, dim=None, keepdim=False, *, dtype=None, out):
    res = _gaudirt_linalg_vector_norm(self, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype)
    out.resize_(res.shape)
    out.copy_(res)
    return out


_aten_composite_lib.impl("linalg_vector_norm", _gaudirt_linalg_vector_norm, "PrivateUse1")
_aten_composite_lib.impl("linalg_vector_norm.out", _gaudirt_linalg_vector_norm_out, "PrivateUse1")

ops = torch.ops.gaudirt

atexit.register(_exit_audit)
