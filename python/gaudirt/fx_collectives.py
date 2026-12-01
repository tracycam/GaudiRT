"""FX collective canonicalization and external collective plugin registration."""

import math
import operator

import torch

from . import _C

_COMM_GROUP_RESOLVERS = []
_COLLECTIVE_OPS = {}

_INPLACE_OPERATOR_TARGETS = (
    operator.iadd,
    operator.isub,
    operator.imul,
    operator.itruediv,
    operator.iand,
    operator.ior,
    operator.ixor,
)

_GAUDIRT_IMPURE_OP_NAMES = (
    "_paged_attn_validated",
    "_causal_conv1d_update_validated",
    "_causal_conv1d_fn_validated",
    "_gdn_recurrent_validated",
    "_gdn_attn_validated",
    "softcap_",
    "apply_token_bitmask_inplace_",
    "_index_put_validated_",
    "_mamba_slot_clear_",
    "_mamba_slot_copy_",
)


def _fx_collective(source, comm_id, kind):
    raise RuntimeError("GaudiRT FX: internal _fx_collective must be lowered")


def _is_impure_fx_node(node: torch.fx.Node, extra_impure=()) -> bool:
    """Return True if FX DCE must treat `node` as side-effecting."""
    if node.op in ("placeholder", "output"):
        return True
    if node.op == "call_method" and isinstance(node.target, str) and node.target.endswith("_"):
        return True
    if node.op == "call_function" and node.target in _INPLACE_OPERATOR_TARGETS:
        return True
    if node.target is _fx_collective or node.target in extra_impure:
        return True
    if getattr(getattr(node.target, "_schema", None), "is_mutable", False):
        return True
    if node.op == "call_function":
        gaudirt_ns = getattr(torch.ops, "gaudirt", None)
        if gaudirt_ns is not None:
            for name in _GAUDIRT_IMPURE_OP_NAMES:
                pkt = getattr(gaudirt_ns, name, None)
                if pkt is not None and (node.target is pkt or node.target is getattr(pkt, "default", None)):
                    return True
    return False


def register_comm_group_resolver(resolver) -> None:
    """Register a callback `(group_name: str) -> ProcessGroup | None`."""
    if not callable(resolver):
        raise TypeError("GaudiRT FX: comm group resolver must be callable")
    if resolver not in _COMM_GROUP_RESOLVERS:
        _COMM_GROUP_RESOLVERS.append(resolver)


def register_collective_op(
    op_packet,
    kind,
    mode: str = "outplace",
    *,
    src_index: int = 0,
    out_index: int | None = None,
    group_index: int = 1,
) -> None:
    """Register an external custom collective op for FX normalization."""
    if mode not in ("outplace", "inplace_self", "inplace_out"):
        raise ValueError(f"GaudiRT FX: unsupported collective lowering mode {mode!r}")
    if mode == "inplace_out" and out_index is None:
        raise ValueError("GaudiRT FX: inplace_out collective requires out_index")
    spec = (int(kind), mode, src_index, out_index, group_index)
    default = getattr(op_packet, "default", None)
    for target in (op_packet, default):
        if target is not None:
            _COLLECTIVE_OPS[target] = spec


def _resolve_comm_group(group_name: str):
    if not isinstance(group_name, str) or not group_name:
        raise RuntimeError(f"GaudiRT FX: invalid collective group_name {group_name!r}")
    pg = None
    for resolver in _COMM_GROUP_RESOLVERS:
        pg = resolver(group_name)
        if pg is not None:
            break
    if pg is None:
        from torch.distributed.distributed_c10d import _resolve_process_group

        pg = _resolve_process_group(group_name)
    world_size = int(pg.size())
    if world_size <= 1:
        return -1, 1
    dev = torch.device(f"gaudirt:{_C.current_device()}")
    backend = pg._get_backend(dev)
    if not isinstance(backend, _C.ProcessGroupGaudiRT):
        raise RuntimeError(
            f"GaudiRT FX: group {group_name!r} uses unsupported backend {type(backend).__name__}"
        )
    backend.ensure_initialized()
    return int(backend.comm_id()), world_size


def _overloads(ns, name):
    if ns is None or not hasattr(ns, name):
        return ()
    pkt = getattr(ns, name)
    default = getattr(pkt, "default", None)
    return (pkt, default) if default is not None else (pkt,)


def _normalize_collectives(graph: torch.fx.Graph, extra_impure=()) -> None:
    c10d_ns = getattr(torch.ops, "_c10d_functional", None)
    wait_targets = _overloads(c10d_ns, "wait_tensor")
    c10d_ar = _overloads(c10d_ns, "all_reduce")
    c10d_ag = _overloads(c10d_ns, "all_gather_into_tensor")
    c10d_rs = _overloads(c10d_ns, "reduce_scatter_tensor")
    c10d_a2a = _overloads(c10d_ns, "all_to_all_single")
    empty_targets = (torch.empty, torch.ops.aten.empty.memory_format)

    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in wait_targets:
            node.replace_all_uses_with(node.args[0])
            graph.erase_node(node)

    ordered = list(graph.nodes)
    pos = {n: i for i, n in enumerate(ordered)}

    def _replace_uses_after(target_tensor, replacement, pivot_idx):
        for user in list(target_tensor.users):
            if pos.get(user, -1) > pivot_idx:
                user.replace_input_with(target_tensor, replacement)

    def _should_fuse_rank_sum(src, world_size: int) -> bool:
        if world_size <= 2 or world_size > 8 or not isinstance(src, torch.fx.Node):
            return False
        ex = src.meta.get("example_value")
        if not (isinstance(ex, torch.Tensor) and ex.dtype in (torch.bfloat16, torch.float32) and
                1 <= ex.ndim <= 5 and isinstance(ex.shape[0], torch.SymInt)):
            return False
        if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in ex.shape[1:]):
            return False
        row_bytes = math.prod(int(d) for d in ex.shape[1:]) * ex.element_size()
        return row_bytes * world_size * 4096 <= (256 << 20)

    def _should_fuse_reduce_scatter_rank_sum(src, world_size: int, out_meta) -> bool:
        if world_size not in (2, 4, 8) or not isinstance(src, torch.fx.Node):
            return False
        ex = src.meta.get("example_value")
        out_ex = out_meta.get("example_value") if isinstance(out_meta, dict) else None
        if not (isinstance(ex, torch.Tensor) and isinstance(out_ex, torch.Tensor) and
                ex.dtype in (torch.bfloat16, torch.float32) and ex.dtype == out_ex.dtype and
                1 <= ex.ndim <= 5 and ex.ndim == out_ex.ndim):
            return False
        if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in ex.shape[1:]):
            return False
        if tuple(int(d) for d in ex.shape[1:]) != tuple(int(d) for d in out_ex.shape[1:]):
            return False
        in_d0, out_d0 = ex.shape[0], out_ex.shape[0]
        if isinstance(in_d0, int) and not isinstance(in_d0, bool) and isinstance(out_d0, int) and not isinstance(out_d0, bool):
            return out_d0 > 0 and in_d0 == world_size * out_d0
        if isinstance(in_d0, torch.SymInt) and isinstance(out_d0, torch.SymInt):
            return (str(in_d0) == str(world_size * out_d0) or
                    str(out_d0) == str(in_d0 // world_size))
        return False

    def _emit_coll_or_gather_sum(anchor_node, src, comm_id, world_size, kind, out_meta):
        kind_id = int(kind)
        if kind_id == int(_C.CollectiveKind.AllReduce) and _should_fuse_rank_sum(src, world_size):
            src_ex = src.meta["example_value"]
            with graph.inserting_before(anchor_node):
                ag = graph.call_function(
                    _fx_collective, args=(src, comm_id, int(_C.CollectiveKind.AllGather))
                )
                ag.meta["example_value"] = src_ex.new_empty(
                    (world_size * src_ex.shape[0], *(int(d) for d in src_ex.shape[1:]))
                )
                rs = graph.call_function(
                    torch.ops.gaudirt._rank_sum_validated.default, args=(ag, int(world_size))
                )
            rs.meta.update(out_meta)
            return rs, (ag, rs)
        if kind_id == int(_C.CollectiveKind.ReduceScatter) and _should_fuse_reduce_scatter_rank_sum(
            src, world_size, out_meta
        ):
            src_ex = src.meta["example_value"]
            out_ex = out_meta["example_value"]
            with graph.inserting_before(anchor_node):
                a2a = graph.call_function(
                    _fx_collective, args=(src, comm_id, int(_C.CollectiveKind.AllToAll))
                )
                a2a.meta["example_value"] = src_ex.new_empty(
                    (world_size * out_ex.shape[0], *(int(d) for d in out_ex.shape[1:]))
                )
                rs = graph.call_function(
                    torch.ops.gaudirt._rank_sum_validated.default, args=(a2a, int(world_size))
                )
            rs.meta.update(out_meta)
            return rs, (a2a, rs)
        with graph.inserting_before(anchor_node):
            coll = graph.call_function(_fx_collective, args=(src, comm_id, kind_id))
        coll.meta.update(out_meta)
        return coll, (coll,)

    def _emit_outplace(node, src, comm_id, world_size, kind):
        if world_size == 1:
            node.replace_all_uses_with(src)
        else:
            res, _ = _emit_coll_or_gather_sum(node, src, comm_id, world_size, kind, node.meta)
            node.replace_all_uses_with(res)
        graph.erase_node(node)

    def _emit_inplace_self(idx, node, src, comm_id, world_size, kind):
        if world_size > 1:
            res, created = _emit_coll_or_gather_sum(node, src, comm_id, world_size, kind, src.meta)
            for c in created:
                pos[c] = idx
            _replace_uses_after(src, res, idx)
            if node.users:
                node.replace_all_uses_with(res)
        elif node.users:
            node.replace_all_uses_with(src)
        graph.erase_node(node)

    def _emit_inplace_out(idx, node, out_buf, src, comm_id, world_size, kind):
        if world_size == 1:
            _replace_uses_after(out_buf, src, idx)
        else:
            res, created = _emit_coll_or_gather_sum(node, src, comm_id, world_size, kind, out_buf.meta)
            for c in created:
                pos[c] = idx
            _replace_uses_after(out_buf, res, idx)
        graph.erase_node(node)
        if (isinstance(out_buf, torch.fx.Node) and not out_buf.users and
                out_buf.op == "call_function" and out_buf.target in empty_targets):
            graph.erase_node(out_buf)

    for idx, node in enumerate(ordered):
        if node.op != "call_function":
            continue
        tgt = node.target

        if tgt in c10d_ar:
            src = node.args[0]
            reduce_op = node.args[1] if len(node.args) > 1 else node.kwargs.get("reduceOp", "sum")
            if str(reduce_op).lower() != "sum":
                raise RuntimeError(f"GaudiRT FX: unsupported all_reduce op {reduce_op!r}")
            group_name = node.args[2] if len(node.args) > 2 else node.kwargs["group_name"]
            comm_id, world_size = _resolve_comm_group(group_name)
            _emit_outplace(node, src, comm_id, world_size, _C.CollectiveKind.AllReduce)
            continue

        if tgt in c10d_ag:
            src = node.args[0]
            group_name = node.args[2] if len(node.args) > 2 else node.kwargs["group_name"]
            comm_id, world_size = _resolve_comm_group(group_name)
            _emit_outplace(node, src, comm_id, world_size, _C.CollectiveKind.AllGather)
            continue

        if tgt in c10d_rs:
            src = node.args[0]
            reduce_op = node.args[1] if len(node.args) > 1 else node.kwargs.get("reduceOp", "sum")
            if str(reduce_op).lower() != "sum":
                raise RuntimeError(f"GaudiRT FX: unsupported reduce_scatter op {reduce_op!r}")
            group_name = node.args[3] if len(node.args) > 3 else node.kwargs["group_name"]
            comm_id, world_size = _resolve_comm_group(group_name)
            _emit_outplace(node, src, comm_id, world_size, _C.CollectiveKind.ReduceScatter)
            continue

        if tgt in c10d_a2a:
            src = node.args[0]
            out_sp = node.args[1] if len(node.args) > 1 else node.kwargs.get("output_split_sizes", [])
            in_sp = node.args[2] if len(node.args) > 2 else node.kwargs.get("input_split_sizes", [])
            group_name = node.args[3] if len(node.args) > 3 else node.kwargs["group_name"]
            comm_id, world_size = _resolve_comm_group(group_name)
            for sp in (out_sp, in_sp):
                if sp and (len(sp) != world_size or any(s != sp[0] for s in sp)):
                    raise RuntimeError("GaudiRT FX: variable-split all_to_all is unsupported in compiled graphs")
            _emit_outplace(node, src, comm_id, world_size, _C.CollectiveKind.AllToAll)
            continue

        spec = _COLLECTIVE_OPS.get(tgt)
        if spec is None:
            continue
        kind, mode, src_index, out_index, group_index = spec
        group_name = node.args[group_index] if len(node.args) > group_index else node.kwargs["group_name"]
        comm_id, world_size = _resolve_comm_group(group_name)
        src = node.args[src_index]
        if mode == "outplace":
            _emit_outplace(node, src, comm_id, world_size, kind)
        elif mode == "inplace_self":
            _emit_inplace_self(idx, node, src, comm_id, world_size, kind)
        else:
            _emit_inplace_out(idx, node, node.args[out_index], src, comm_id, world_size, kind)

    reshape_fns = (torch.reshape, torch.ops.aten.view.default, torch.ops.aten.reshape.default)
    movedim_fns = (torch.movedim, torch.ops.aten.movedim.int, torch.transpose, torch.ops.aten.transpose.int)

    def _is_reshape(n):
        return ((n.op == "call_method" and n.target in ("reshape", "view")) or
                (n.op == "call_function" and n.target in reshape_fns))

    def _is_swap01(n):
        if ((n.op == "call_method" and n.target in ("movedim", "transpose")) or
                (n.op == "call_function" and n.target in movedim_fns)):
            if len(n.args) == 3 and not n.kwargs:
                ex = n.args[0].meta.get("example_value")
                ndim = ex.ndim if isinstance(ex, torch.Tensor) else 3
                d0, d1 = n.args[1] % ndim, n.args[2] % ndim
                return (d0, d1) in ((0, 1), (1, 0))
        if ((n.op == "call_method" and n.target == "permute") or
                (n.op == "call_function" and n.target in (torch.permute, torch.ops.aten.permute.default))):
            dims = n.args[1] if len(n.args) == 2 and isinstance(n.args[1], (tuple, list)) else n.args[1:]
            return tuple(dims) == (1, 0, 2)
        return False

    for coll in list(graph.nodes):
        if (coll.op != "call_function" or coll.target is not _fx_collective or
                coll.args[2] != int(_C.CollectiveKind.AllGather) or len(coll.users) != 1):
            continue
        r1 = next(iter(coll.users))
        if not _is_reshape(r1) or len(r1.users) != 1:
            continue
        m1 = next(iter(r1.users))
        if not _is_swap01(m1) or len(m1.users) != 1:
            continue
        r2 = next(iter(m1.users))
        if not _is_reshape(r2):
            continue
        src_ex = coll.args[0].meta.get("example_value")
        r1_ex = r1.meta.get("example_value")
        r2_ex = r2.meta.get("example_value")
        if not (isinstance(src_ex, torch.Tensor) and isinstance(r1_ex, torch.Tensor) and
                isinstance(r2_ex, torch.Tensor) and src_ex.ndim == 2 and r1_ex.ndim == 3 and r2_ex.ndim == 2):
            continue
        if (str(r1_ex.shape[1]) != str(src_ex.shape[0]) or
                str(r1_ex.shape[2]) != str(src_ex.shape[1]) or
                str(r2_ex.shape[0]) != str(src_ex.shape[0]) or
                not isinstance(r1_ex.shape[0], (int, torch.SymInt)) or
                not isinstance(src_ex.shape[1], (int, torch.SymInt)) or
                not isinstance(r2_ex.shape[1], (int, torch.SymInt)) or
                int(r2_ex.shape[1]) != int(r1_ex.shape[0]) * int(src_ex.shape[1])):
            continue
        with graph.inserting_before(r2):
            folded = graph.call_function(
                _fx_collective, args=(coll.args[0], coll.args[1], int(_C.CollectiveKind.AllGatherDimLast))
            )
        folded.meta.update(r2.meta)
        r2.replace_all_uses_with(folded)
        graph.erase_node(r2)
        graph.erase_node(m1)
        graph.erase_node(r1)
        graph.erase_node(coll)

    graph.eliminate_dead_code(is_impure_node=lambda n: _is_impure_fx_node(n, extra_impure))
