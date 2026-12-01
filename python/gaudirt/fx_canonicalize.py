"""Generic Core ATen canonicalization, constant folding, and shape passes."""

import math
import operator

import torch

from .fx_collectives import _fx_collective, _is_impure_fx_node


def _fx_softcap(source, cap):
    raise RuntimeError("GaudiRT FX: internal _fx_softcap must be lowered")


def _node_shape_and_dtype(node: torch.fx.Node):
    meta = node.meta.get("tensor_meta")
    if meta is not None and hasattr(meta, "shape"):
        return tuple(int(s) if isinstance(s, int) else s for s in meta.shape), getattr(meta, "dtype", None)
    val = node.meta.get("example_value", node.meta.get("val"))
    if isinstance(val, torch.Tensor):
        return tuple(int(s) if isinstance(s, int) else s for s in val.shape), val.dtype
    return None, None


def _resolve_scalar(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, torch.SymInt):
        return int(value)
    if isinstance(value, torch.SymFloat):
        return float(value)
    return None


def _coerce_scalar_dtype(value, dtype: torch.dtype | None):
    if dtype is None:
        return value
    if dtype == torch.bool:
        return bool(value)
    if dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64):
        return int(value)
    if dtype in (torch.bfloat16, torch.float16):
        return float(torch.tensor(float(value), dtype=dtype).item())
    if dtype.is_floating_point:
        return float(value)
    return value


def _get_attr_value(gm: torch.fx.GraphModule, target: str):
    obj = gm
    for part in target.split("."):
        obj = getattr(obj, part)
    return obj


def _fold_scalar_tensors(gm: torch.fx.GraphModule) -> None:
    graph = gm.graph
    aten = torch.ops.aten
    const_vals: dict[torch.fx.Node, int | float | bool] = {}

    scalar_ctor_targets = {
        torch.tensor,
        torch.scalar_tensor,
        aten.scalar_tensor.default,
        aten.lift_fresh_copy.default,
        aten.lift_fresh.default,
    }
    if hasattr(aten, "tensor"):
        scalar_ctor_targets.add(aten.tensor.default)
    full_targets = {torch.full, aten.full.default}
    passthrough_targets = {
        torch.clone,
        aten.clone.default,
        aten.detach.default,
        aten.alias.default,
        aten._to_copy.default,
        aten.to.dtype,
        aten.to.dtype_layout,
        aten.to.device,
    }
    unary_scalar_fns = {
        operator.neg: lambda x: -x,
        torch.neg: lambda x: -x,
        aten.neg.default: lambda x: -x,
        operator.abs: abs,
        torch.abs: abs,
        aten.abs.default: abs,
        math.sqrt: math.sqrt,
        torch.sqrt: math.sqrt,
        aten.sqrt.default: math.sqrt,
        torch.rsqrt: lambda x: 1.0 / math.sqrt(float(x)),
        aten.rsqrt.default: lambda x: 1.0 / math.sqrt(float(x)),
        math.exp: math.exp,
        torch.exp: math.exp,
        aten.exp.default: math.exp,
        math.tanh: math.tanh,
        torch.tanh: math.tanh,
        aten.tanh.default: math.tanh,
        torch.sigmoid: lambda x: 1.0 / (1.0 + math.exp(-float(x))),
        aten.sigmoid.default: lambda x: 1.0 / (1.0 + math.exp(-float(x))),
        operator.not_: lambda x: not x,
        torch.logical_not: lambda x: not x,
        aten.logical_not.default: lambda x: not x,
    }
    binary_scalar_fns = {
        operator.add: lambda a, b: a + b,
        torch.add: lambda a, b: a + b,
        aten.add.Tensor: lambda a, b: a + b,
        aten.add.Scalar: lambda a, b: a + b,
        operator.sub: lambda a, b: a - b,
        torch.sub: lambda a, b: a - b,
        aten.sub.Tensor: lambda a, b: a - b,
        aten.sub.Scalar: lambda a, b: a - b,
        operator.mul: lambda a, b: a * b,
        torch.mul: lambda a, b: a * b,
        aten.mul.Tensor: lambda a, b: a * b,
        aten.mul.Scalar: lambda a, b: a * b,
        operator.truediv: lambda a, b: a / b,
        torch.div: lambda a, b: a / b,
        aten.div.Tensor: lambda a, b: a / b,
        aten.div.Scalar: lambda a, b: a / b,
        operator.eq: lambda a, b: a == b,
        torch.eq: lambda a, b: a == b,
        aten.eq.Tensor: lambda a, b: a == b,
        aten.eq.Scalar: lambda a, b: a == b,
        operator.ne: lambda a, b: a != b,
        torch.ne: lambda a, b: a != b,
        aten.ne.Tensor: lambda a, b: a != b,
        aten.ne.Scalar: lambda a, b: a != b,
        operator.lt: lambda a, b: a < b,
        torch.lt: lambda a, b: a < b,
        aten.lt.Tensor: lambda a, b: a < b,
        aten.lt.Scalar: lambda a, b: a < b,
        operator.le: lambda a, b: a <= b,
        torch.le: lambda a, b: a <= b,
        aten.le.Tensor: lambda a, b: a <= b,
        aten.le.Scalar: lambda a, b: a <= b,
        operator.gt: lambda a, b: a > b,
        torch.gt: lambda a, b: a > b,
        aten.gt.Tensor: lambda a, b: a > b,
        aten.gt.Scalar: lambda a, b: a > b,
        operator.ge: lambda a, b: a >= b,
        torch.ge: lambda a, b: a >= b,
        aten.ge.Tensor: lambda a, b: a >= b,
        aten.ge.Scalar: lambda a, b: a >= b,
    }
    if hasattr(aten, "item"):
        unary_scalar_fns[aten.item.default] = lambda x: x

    def _folded(arg):
        if isinstance(arg, torch.fx.Node):
            return const_vals.get(arg)
        return _resolve_scalar(arg)

    for node in graph.nodes:
        if node.op == "get_attr":
            try:
                val = _get_attr_value(gm, str(node.target))
            except AttributeError:
                continue
            if isinstance(val, torch.Tensor) and val.ndim == 0:
                const_vals[node] = _coerce_scalar_dtype(val.item(), val.dtype)
            continue

        if node.op == "call_method":
            if node.target in ("to", "detach", "clone", "contiguous") and len(node.args) >= 1:
                base = _folded(node.args[0])
                if base is not None:
                    _, out_dtype = _node_shape_and_dtype(node)
                    for a in node.args[1:]:
                        if isinstance(a, torch.dtype):
                            out_dtype = a
                    if isinstance(node.kwargs.get("dtype"), torch.dtype):
                        out_dtype = node.kwargs["dtype"]
                    const_vals[node] = _coerce_scalar_dtype(base, out_dtype)
            elif node.target == "item" and len(node.args) == 1:
                base = _folded(node.args[0])
                if base is not None:
                    const_vals[node] = base
            continue

        if node.op != "call_function":
            continue
        tgt = node.target

        if tgt in scalar_ctor_targets and len(node.args) >= 1:
            base = _folded(node.args[0])
            if base is not None:
                dtype = node.kwargs.get("dtype")
                const_vals[node] = _coerce_scalar_dtype(base, dtype if isinstance(dtype, torch.dtype) else None)
            continue

        if tgt in full_targets and len(node.args) >= 2 and isinstance(node.args[0], (list, tuple)) and len(node.args[0]) == 0:
            base = _folded(node.args[1])
            if base is not None:
                dtype = node.kwargs.get("dtype")
                const_vals[node] = _coerce_scalar_dtype(base, dtype if isinstance(dtype, torch.dtype) else None)
            continue

        if tgt in passthrough_targets and len(node.args) >= 1:
            base = _folded(node.args[0])
            if base is not None:
                _, out_dtype = _node_shape_and_dtype(node)
                if isinstance(node.kwargs.get("dtype"), torch.dtype):
                    out_dtype = node.kwargs["dtype"]
                for a in node.args[1:]:
                    if isinstance(a, torch.dtype):
                        out_dtype = a
                const_vals[node] = _coerce_scalar_dtype(base, out_dtype)
            continue

        if tgt in unary_scalar_fns and len(node.args) == 1 and not node.kwargs:
            base = _folded(node.args[0])
            if base is not None:
                const_vals[node] = unary_scalar_fns[tgt](base)
            continue

        if tgt in binary_scalar_fns and len(node.args) == 2 and not node.kwargs:
            lhs = _folded(node.args[0])
            rhs = _folded(node.args[1])
            if lhs is not None and rhs is not None:
                if tgt in (operator.truediv, torch.div, aten.div.Tensor, aten.div.Scalar) and rhs == 0:
                    continue
                const_vals[node] = binary_scalar_fns[tgt](lhs, rhs)
            continue

        if tgt is getattr(aten, "type_as", None) or tgt is getattr(getattr(aten, "type_as", None), "default", None):
            if len(node.args) == 2:
                base = _folded(node.args[0])
                if base is not None and isinstance(node.args[1], torch.fx.Node):
                    _, peer_dtype = _node_shape_and_dtype(node.args[1])
                    const_vals[node] = _coerce_scalar_dtype(base, peer_dtype)

    if not const_vals:
        return

    scalar_binary_targets = set(binary_scalar_fns.keys()) | {
        torch.minimum, aten.minimum.default,
        torch.maximum, aten.maximum.default,
    }
    for node in list(graph.nodes):
        if node in const_vals:
            continue
        if node.op == "call_function" and node.target in scalar_binary_targets and len(node.args) == 2:
            new_args = [const_vals[a] if isinstance(a, torch.fx.Node) and a in const_vals else a for a in node.args]
            if new_args != list(node.args):
                node.args = tuple(new_args)
        elif node.op == "call_function" and node.target in (
            torch.clamp, aten.clamp.default, aten.clamp_min.default, aten.clamp_max.default
        ):
            new_args = [const_vals[a] if isinstance(a, torch.fx.Node) and a in const_vals else a for a in node.args]
            new_kwargs = {
                k: (const_vals[v] if isinstance(v, torch.fx.Node) and v in const_vals else v)
                for k, v in node.kwargs.items()
            }
            if new_args != list(node.args) or new_kwargs != dict(node.kwargs):
                node.args = tuple(new_args)
                node.kwargs = new_kwargs
        elif node.op == "call_function" and node.target in (
            aten.masked_fill.Scalar, aten.masked_fill_.Scalar,
            aten.masked_fill.Tensor, aten.masked_fill_.Tensor,
        ):
            if len(node.args) == 3 and isinstance(node.args[2], torch.fx.Node) and node.args[2] in const_vals:
                node.args = (node.args[0], node.args[1], const_vals[node.args[2]])
        elif node.op == "call_method" and node.target in ("masked_fill", "masked_fill_"):
            if len(node.args) == 3 and isinstance(node.args[2], torch.fx.Node) and node.args[2] in const_vals:
                node.args = (node.args[0], node.args[1], const_vals[node.args[2]])
        elif node.op == "call_function" and node.target in (torch.where, aten.where.self) and len(node.args) == 3:
            c, x, y = node.args
            nx = const_vals[x] if isinstance(x, torch.fx.Node) and x in const_vals else x
            ny = const_vals[y] if isinstance(y, torch.fx.Node) and y in const_vals else y
            if nx is not x or ny is not y:
                node.args = (c, nx, ny)


def _finish_inplace_replacement(
    graph: torch.fx.Graph,
    src: torch.fx.Node,
    node: torch.fx.Node,
    rep: torch.fx.Node,
    pos: dict[torch.fx.Node, int],
) -> None:
    pivot = pos[node]
    rep.meta.update(src.meta)
    rep.meta.update(node.meta)
    pos[rep] = pivot
    for user in list(src.users):
        if user is not rep and pos.get(user, -1) > pivot:
            user.replace_input_with(src, rep)
    if node.users:
        node.replace_all_uses_with(rep)
    graph.erase_node(node)


def _functionalize_inplace_arith(graph: torch.fx.Graph) -> None:
    aten = torch.ops.aten
    inplace_fn_map = {
        operator.iadd: operator.add,
        operator.isub: operator.sub,
        operator.imul: operator.mul,
        operator.itruediv: operator.truediv,
        aten.add_.Tensor: operator.add,
        aten.add_.Scalar: operator.add,
        aten.sub_.Tensor: operator.sub,
        aten.sub_.Scalar: operator.sub,
        aten.mul_.Tensor: operator.mul,
        aten.mul_.Scalar: operator.mul,
        aten.div_.Tensor: operator.truediv,
        aten.div_.Scalar: operator.truediv,
    }
    inplace_method_map = {
        "add_": operator.add,
        "sub_": operator.sub,
        "mul_": operator.mul,
        "div_": operator.truediv,
    }
    ordered = list(graph.nodes)
    pos = {n: i for i, n in enumerate(ordered)}
    for node in ordered:
        if node.op == "call_function" and node.target in inplace_fn_map:
            out_op = inplace_fn_map[node.target]
        elif node.op == "call_method" and node.target in inplace_method_map:
            out_op = inplace_method_map[node.target]
        else:
            continue
        if len(node.args) != 2:
            raise RuntimeError("GaudiRT FX: unsupported in-place arithmetic arguments")
        if node.kwargs:
            if set(node.kwargs) != {"alpha"} or node.kwargs.get("alpha") != 1:
                continue
        x, rhs = node.args
        if not isinstance(x, torch.fx.Node):
            raise RuntimeError("GaudiRT FX: in-place arithmetic target must be a tensor node")
        if x.op == "placeholder":
            raise RuntimeError("GaudiRT FX: in-place arithmetic on a graph placeholder input is unsupported")
        with graph.inserting_before(node):
            rep = graph.call_function(out_op, args=(x, rhs))
        _finish_inplace_replacement(graph, x, node, rep, pos)


def _outer_dyn_tokens(graph: torch.fx.Graph) -> set[str]:
    tokens: set[str] = set()
    for n in graph.nodes:
        if n.op == "placeholder":
            ex = n.meta.get("example_value", n.meta.get("val"))
            if isinstance(ex, torch.Tensor) and ex.ndim >= 1:
                if isinstance(ex.shape[0], torch.SymInt):
                    tokens.add(str(ex.shape[0]))
                elif isinstance(ex.shape[0], int) and ex.shape[0] == 1:
                    # When Dynamo specializes a B=1 decode batch (e.g. via contiguous/reshape
                    # on a strided slice), outer token placeholders have concrete dim 1 while
                    # downstream partitioned segments are still bucketed dynamically on dim 0.
                    tokens.add("1")
    return tokens


def _is_concrete_positive_int(d) -> bool:
    return isinstance(d, int) and not isinstance(d, (bool, torch.SymInt)) and d > 0


def _unfold_head_flattening_reshapes(graph: torch.fx.Graph) -> None:
    aten = torch.ops.aten
    reshape_targets = {torch.reshape, aten.view.default, aten.reshape.default}
    outer_tokens = _outer_dyn_tokens(graph)
    if not outer_tokens:
        return

    norm_targets = set()
    pkt = getattr(torch.ops.gaudirt, "rms_norm", None)
    if pkt is not None:
        norm_targets.add(pkt)
        if hasattr(pkt, "default"):
            norm_targets.add(pkt.default)
    gated_norm_targets = set()
    gpkt = getattr(torch.ops.gaudirt, "rms_norm_gated", None)
    if gpkt is not None:
        gated_norm_targets.add(gpkt)
        if hasattr(gpkt, "default"):
            gated_norm_targets.add(gpkt.default)
    ln_targets = {torch.nn.functional.layer_norm, aten.layer_norm.default}
    unary_fn_targets = {
        _fx_softcap,
        aten.clamp.default, aten.clamp_min.default, aten.clamp_max.default, torch.clamp,
        aten.exp.default, aten.tanh.default, aten.sigmoid.default,
        aten.silu.default, aten.gelu.default, aten.rsqrt.default, aten.sqrt.default,
        aten.neg.default, aten.abs.default, aten._to_copy.default, aten.to.dtype,
        torch.exp, torch.tanh, torch.sigmoid, torch.rsqrt, torch.sqrt, torch.neg, torch.abs,
        torch.nn.functional.silu, torch.nn.functional.gelu,
        operator.neg, operator.abs,
    }
    binary_fn_targets = {
        operator.add, operator.sub, operator.mul, operator.truediv,
        torch.add, torch.sub, torch.mul, torch.div,
        aten.add.Tensor, aten.add.Scalar,
        aten.sub.Tensor, aten.sub.Scalar,
        aten.mul.Tensor, aten.mul.Scalar,
        aten.div.Tensor, aten.div.Scalar,
    }

    def _uses_region(node: torch.fx.Node, region: set[torch.fx.Node]) -> bool:
        for a in node.args:
            if isinstance(a, torch.fx.Node) and a in region:
                return True
            if isinstance(a, (list, tuple)) and any(isinstance(x, torch.fx.Node) and x in region for x in a):
                return True
        for v in node.kwargs.values():
            if isinstance(v, torch.fx.Node) and v in region:
                return True
        return False

    ordered = list(graph.nodes)
    node_order = {n: idx for idx, n in enumerate(ordered)}
    for r_idx, r_in in enumerate(ordered):
        if r_in.graph is None or r_in.op != "call_function" or r_in.target not in reshape_targets or len(r_in.args) != 2:
            continue
        src = r_in.args[0]
        if not isinstance(src, torch.fx.Node):
            continue
        src_ex = src.meta.get("example_value", src.meta.get("val"))
        ex_in = r_in.meta.get("example_value", r_in.meta.get("val"))
        if not (isinstance(src_ex, torch.Tensor) and isinstance(ex_in, torch.Tensor)):
            continue
        if src_ex.ndim < 2 or ex_in.ndim < 2:
            continue
        tok_sym = str(src_ex.shape[0])
        if tok_sym not in outer_tokens or str(ex_in.shape[0]) == tok_sym:
            continue
        if not all(_is_concrete_positive_int(d) for d in src_ex.shape[1:]):
            continue
        if not all(_is_concrete_positive_int(d) for d in ex_in.shape[1:]):
            continue
        width = math.prod(int(d) for d in src_ex.shape[1:])
        sub_dims = [int(d) for d in ex_in.shape[1:]]
        sub_w = math.prod(sub_dims)
        if not (width > sub_w and width % sub_w == 0):
            continue
        heads = width // sub_w
        if heads <= 1 or 2 + len(sub_dims) > 5 or not ex_in.is_contiguous():
            continue
        if tok_sym == "1" and (not _is_concrete_positive_int(ex_in.shape[0]) or int(ex_in.shape[0]) != heads):
            continue

        def _is_compatible_sibling_entry(cand, cur_idx: int) -> bool:
            if (not isinstance(cand, torch.fx.Node) or cand.graph is None or
                    cand.op != "call_function" or cand.target not in reshape_targets or len(cand.args) != 2):
                return False
            cand_src = cand.args[0]
            if not isinstance(cand_src, torch.fx.Node):
                return False
            cand_src_ex = cand_src.meta.get("example_value", cand_src.meta.get("val"))
            cand_ex = cand.meta.get("example_value", cand.meta.get("val"))
            if not (isinstance(cand_src_ex, torch.Tensor) and isinstance(cand_ex, torch.Tensor)):
                return False
            if cand_src_ex.ndim < 2 or str(cand_src_ex.shape[0]) != tok_sym:
                return False
            if not all(_is_concrete_positive_int(d) for d in cand_src_ex.shape[1:]):
                return False
            if math.prod(int(d) for d in cand_src_ex.shape[1:]) != width:
                return False
            if not cand_ex.is_contiguous() or tuple(cand_ex.shape) != tuple(ex_in.shape):
                return False
            return all(node_order.get(u, -1) >= cur_idx for u in cand.users)

        entry_reshapes = [r_in]
        region = {r_in}
        interior = []
        valid = True
        has_closing = False
        for cur_idx in range(r_idx + 1, len(ordered)):
            node = ordered[cur_idx]
            if node.graph is None or not _uses_region(node, region):
                continue
            if node.op == "call_function" and node.target in reshape_targets and len(node.args) == 2 and node.args[0] in region:
                ex_u = node.meta.get("example_value", node.meta.get("val"))
                if (isinstance(ex_u, torch.Tensor) and ex_u.ndim >= 2 and
                        str(ex_u.shape[0]) == tok_sym and
                        all(_is_concrete_positive_int(d) for d in ex_u.shape[1:]) and
                        math.prod(int(d) for d in ex_u.shape[1:]) == width):
                    has_closing = True
                    continue
                valid = False
                break

            ex_u = node.meta.get("example_value", node.meta.get("val"))
            if not (isinstance(ex_u, torch.Tensor) and tuple(ex_u.shape) == tuple(ex_in.shape) and ex_u.is_contiguous()):
                valid = False
                break

            node_ok = False
            if node.op == "call_function" and node.target in norm_targets and len(node.args) >= 2 and node.args[0] in region:
                w_sh, _ = _node_shape_and_dtype(node.args[1]) if isinstance(node.args[1], torch.fx.Node) else (None, None)
                if w_sh == (sub_dims[-1],) and not any(isinstance(a, torch.fx.Node) and a not in region for a in node.args[2:]):
                    node_ok = True
            elif node.op == "call_function" and node.target in gated_norm_targets and len(node.args) == 6 and not node.kwargs:
                x_arg, g_arg, w_arg = node.args[0], node.args[1], node.args[2]
                w_sh, _ = _node_shape_and_dtype(w_arg) if isinstance(w_arg, torch.fx.Node) else (None, None)
                if (w_sh == (sub_dims[-1],) and
                        not any(isinstance(a, torch.fx.Node) for a in node.args[3:]) and
                        isinstance(x_arg, torch.fx.Node) and isinstance(g_arg, torch.fx.Node) and
                        (x_arg in region or _is_compatible_sibling_entry(x_arg, cur_idx)) and
                        (g_arg in region or _is_compatible_sibling_entry(g_arg, cur_idx))):
                    for sib in (x_arg, g_arg):
                        if sib not in region:
                            region.add(sib)
                            entry_reshapes.append(sib)
                    node_ok = True
            elif node.op == "call_function" and node.target in ln_targets and len(node.args) >= 2 and node.args[0] in region:
                norm_shape = node.args[1]
                if (isinstance(norm_shape, (list, tuple)) and len(norm_shape) == 1 and
                        int(norm_shape[0]) == sub_dims[-1]):
                    other_nodes = [a for a in node.args[2:] if isinstance(a, torch.fx.Node)]
                    if all((_node_shape_and_dtype(w)[0] == (sub_dims[-1],)) for w in other_nodes):
                        node_ok = True
            elif ((node.op == "call_function" and node.target in unary_fn_targets) or
                  (node.op == "call_method" and node.target in ("to", "float", "bfloat16"))):
                if len(node.args) >= 1 and node.args[0] in region and not any(
                    isinstance(a, torch.fx.Node) for a in node.args[1:]
                ) and not any(isinstance(v, torch.fx.Node) for v in node.kwargs.values()):
                    node_ok = True
            elif node.op == "call_function" and node.target in binary_fn_targets and len(node.args) == 2 and not node.kwargs:
                arg_ok = True
                for a in node.args:
                    if isinstance(a, torch.fx.Node) and a not in region:
                        ash, _ = _node_shape_and_dtype(a)
                        if ash is None or len(ash) > len(sub_dims) or not all(_is_concrete_positive_int(d) for d in ash):
                            arg_ok = False
                            break
                node_ok = arg_ok

            if not node_ok:
                valid = False
                break
            region.add(node)
            interior.append(node)

        if valid and has_closing:
            target_shape = (src_ex.shape[0], heads, *sub_dims)
            for er in entry_reshapes:
                er_src = er.args[0]
                er_src_ex = er_src.meta.get("example_value", er_src.meta.get("val"))
                if (isinstance(er_src_ex, torch.Tensor) and er_src_ex.is_contiguous() and
                        tuple(er_src_ex.shape) == tuple(target_shape)):
                    er.replace_all_uses_with(er_src)
                    graph.erase_node(er)
                    continue
                er.args = (er_src, [-1, heads, *sub_dims])
                for key in ("example_value", "val"):
                    t = er.meta.get(key)
                    if isinstance(t, torch.Tensor):
                        er.meta[key] = t.view(target_shape)
                er.meta.pop("tensor_meta", None)
            for n in interior:
                for key in ("example_value", "val"):
                    t = n.meta.get(key)
                    if isinstance(t, torch.Tensor):
                        n.meta[key] = t.view(target_shape)
                n.meta.pop("tensor_meta", None)


def _canonicalize_methods_and_core_ops(gm: torch.fx.GraphModule) -> None:
    graph = gm.graph
    aten = torch.ops.aten

    def _pack_reshape_args(a):
        src = a[0]
        rest = a[1:]
        if len(rest) == 1:
            if isinstance(rest[0], (list, tuple, torch.Size)):
                return (src, list(rest[0]))
            if isinstance(rest[0], torch.fx.Node):
                v = rest[0].meta.get("example_value", rest[0].meta.get("val"))
                if isinstance(v, (list, tuple, torch.Size)):
                    return (src, rest[0])
                return (src, [rest[0]])
            return (src, [rest[0]])
        return (src, list(rest))

    method_to_fn = {
        "view": lambda a: (aten.view.default, _pack_reshape_args(a)),
        "reshape": lambda a: (aten.reshape.default, _pack_reshape_args(a)),
        "transpose": lambda a: (torch.transpose, a),
        "permute": lambda a: (aten.permute.default, a),
        "unsqueeze": lambda a: (aten.unsqueeze.default, a),
        "squeeze": lambda a: (aten.squeeze.dim if len(a) == 2 else aten.squeeze.default, a),
        "expand": lambda a: (aten.expand.default, a),
        "split": lambda a: (torch.split, a),
        "chunk": lambda a: (torch.chunk, a),
        "unflatten": lambda a: (torch.unflatten, a),
        "flatten": lambda a: (torch.flatten, a),
        "unbind": lambda a: (torch.unbind, a),
        "index_select": lambda a: (torch.index_select, a),
        "bfloat16": lambda a: (aten.to.dtype, (a[0], torch.bfloat16)),
        "clone": lambda a: (aten.to.dtype, (a[0],)),
        "tanh": lambda a: (aten.tanh.default, a),
        "sigmoid": lambda a: (aten.sigmoid.default, a),
        "exp": lambda a: (aten.exp.default, a),
        "rsqrt": lambda a: (aten.rsqrt.default, a),
        "sqrt": lambda a: (aten.sqrt.default, a),
        "neg": lambda a: (aten.neg.default, a),
        "abs": lambda a: (aten.abs.default, a),
        "isnan": lambda a: (aten.isnan.default, a),
        "clamp": lambda a: (aten.clamp.default, a),
        "clamp_min": lambda a: (aten.clamp_min.default, a),
        "clamp_max": lambda a: (aten.clamp_max.default, a),
        "softmax": lambda a: (torch.softmax, a),
        "log_softmax": lambda a: (torch.log_softmax, a),
        "sum": lambda a: (torch.sum, a),
        "mean": lambda a: (torch.mean, a),
        "amax": lambda a: (torch.amax, a),
        "logical_not": lambda a: (aten.logical_not.default, a),
        "logical_and": lambda a: (aten.logical_and.default, a),
        "logical_or": lambda a: (aten.logical_or.default, a),
        "bitwise_and": lambda a: (aten.bitwise_and.Tensor, a),
        "bitwise_or": lambda a: (aten.bitwise_or.Tensor, a),
        "masked_fill": lambda a: (
            aten.masked_fill.Tensor if len(a) == 3 and isinstance(a[2], torch.fx.Node) else aten.masked_fill.Scalar,
            a,
        ),
        "masked_fill_": lambda a: (
            aten.masked_fill_.Tensor if len(a) == 3 and isinstance(a[2], torch.fx.Node) else aten.masked_fill_.Scalar,
            a,
        ),
        "relu": lambda a: (aten.relu.default, a),
        "relu_": lambda a: (aten.relu_.default, a),
        "type_as": lambda a: (aten.type_as.default if hasattr(aten, "type_as") else torch.Tensor.type_as, a),
        "pow": lambda a: (operator.pow, a),
        "square": lambda a: (operator.mul, (a[0], a[0])),
        "repeat": lambda a: (
            aten.repeat.default,
            (
                a[0],
                list(a[1]) if len(a) == 2 and isinstance(a[1], (list, tuple, torch.Size)) else list(a[1:]),
            ),
        ),
        "sign": lambda a: (aten.sign.default, a),
    }

    for node in list(graph.nodes):
        if node.op == "call_method" and node.target in method_to_fn:
            new_tgt, new_args = method_to_fn[node.target](node.args)
            kw = dict(node.kwargs)
            if node.target == "clone":
                kw.pop("memory_format", None)
            with graph.inserting_before(node):
                rep = graph.call_function(new_tgt, args=new_args, kwargs=kw)
            rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    view_as_targets = {torch.Tensor.view_as}
    if hasattr(aten, "view_as"):
        view_as_targets.add(aten.view_as.default)
    for node in list(graph.nodes):
        if ((node.op == "call_method" and node.target == "view_as") or
                (node.op == "call_function" and node.target in view_as_targets)) and len(node.args) == 2 and not node.kwargs:
            src, other = node.args
            if isinstance(src, torch.fx.Node) and isinstance(other, torch.fx.Node):
                other_shape, _ = _node_shape_and_dtype(other)
                if other_shape is not None:
                    target_shape = []
                    sym_count = 0
                    valid = True
                    for d in other_shape:
                        if _is_concrete_positive_int(d):
                            target_shape.append(int(d))
                        elif isinstance(d, torch.SymInt):
                            sym_count += 1
                            target_shape.append(-1)
                        else:
                            valid = False
                            break
                    if valid and sym_count <= 1:
                        with graph.inserting_before(node):
                            rep = graph.call_function(aten.view.default, args=(src, target_shape))
                        rep.meta.update(node.meta)
                        node.replace_all_uses_with(rep)
                        graph.erase_node(node)

    clone_targets = {torch.clone, aten.clone.default}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in clone_targets and len(node.args) == 1:
            kw = dict(node.kwargs)
            kw.pop("memory_format", None)
            with graph.inserting_before(node):
                rep = graph.call_function(aten.to.dtype, args=(node.args[0],), kwargs=kw)
            rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    sym_size_targets = set()
    if hasattr(aten, "sym_size"):
        sym_size_targets.add(aten.sym_size)
        if hasattr(aten.sym_size, "int"):
            sym_size_targets.add(aten.sym_size.int)
    for node in list(graph.nodes):
        is_size = (node.op == "call_method" and node.target == "size" and len(node.args) == 2 and not node.kwargs) or (
            node.op == "call_function" and node.target in sym_size_targets and len(node.args) == 2 and not node.kwargs
        )
        if is_size and isinstance(node.args[0], torch.fx.Node):
            src_shape, _ = _node_shape_and_dtype(node.args[0])
            dim_arg = node.args[1]
            if src_shape is not None and isinstance(dim_arg, int) and not isinstance(dim_arg, bool):
                wdim = dim_arg % len(src_shape)
                if 0 <= wdim < len(src_shape) and _is_concrete_positive_int(src_shape[wdim]):
                    node.replace_all_uses_with(int(src_shape[wdim]))
                    graph.erase_node(node)

    reshape_targets = {torch.reshape, aten.view.default, aten.reshape.default}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in reshape_targets and len(node.args) == 2:
            sh_arg = node.args[1]
            has_sym_shape = isinstance(sh_arg, torch.fx.Node) or (
                isinstance(sh_arg, (list, tuple)) and any(isinstance(d, (torch.fx.Node, torch.SymInt)) for d in sh_arg)
            )
            if has_sym_shape:
                ex_out = node.meta.get("example_value", node.meta.get("val"))
                if (isinstance(ex_out, torch.Tensor) and ex_out.ndim >= 1 and
                        all(_is_concrete_positive_int(d) for d in ex_out.shape[1:])):
                    trailing = [int(d) for d in ex_out.shape[1:]]
                    d0 = ex_out.shape[0]
                    if _is_concrete_positive_int(d0):
                        node.args = (node.args[0], [int(d0), *trailing])
                    elif isinstance(d0, torch.SymInt):
                        node.args = (node.args[0], [-1, *trailing])

    noop_targets = {aten.detach.default, aten.alias.default, aten.contiguous.default}
    for node in list(graph.nodes):
        if (node.op == "call_function" and node.target in noop_targets and len(node.args) >= 1) or (
            node.op == "call_method" and node.target in ("detach", "contiguous")
        ):
            src = node.args[0]
            if isinstance(src, torch.fx.Node):
                node.replace_all_uses_with(src)
                graph.erase_node(node)

    relu_targets = {torch.relu, torch.nn.functional.relu, aten.relu.default, aten.relu_.default}
    ordered_relu = list(graph.nodes)
    pos_relu = {n: i for i, n in enumerate(ordered_relu)}
    for node in ordered_relu:
        if node.op == "call_function" and node.target in relu_targets and len(node.args) >= 1:
            src = node.args[0]
            if node.target == aten.relu_.default:
                if not isinstance(src, torch.fx.Node):
                    raise RuntimeError("GaudiRT FX: in-place relu_ target must be a tensor node")
                if src.op == "placeholder":
                    raise RuntimeError("GaudiRT FX: in-place relu_ on a graph placeholder input is unsupported")
                with graph.inserting_before(node):
                    clamped = graph.call_function(aten.clamp_min.default, args=(src, 0.0))
                _finish_inplace_replacement(graph, src, node, clamped, pos_relu)
            else:
                with graph.inserting_before(node):
                    clamped = graph.call_function(aten.clamp_min.default, args=(src, 0.0))
                clamped.meta.update(node.meta)
                node.replace_all_uses_with(clamped)
                graph.erase_node(node)

    pow_targets = {operator.pow, torch.pow, aten.pow.Tensor_Scalar}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in pow_targets and len(node.args) == 2 and not node.kwargs:
            src, raw_exp = node.args
            exp_val = _resolve_scalar(raw_exp)
            if exp_val is None or isinstance(exp_val, bool):
                continue
            p = float(exp_val)
            with graph.inserting_before(node):
                if p == 2.0:
                    rep = graph.call_function(operator.mul, args=(src, src))
                elif p == 1.0:
                    rep = src
                elif p == 0.5:
                    rep = graph.call_function(aten.sqrt.default, args=(src,))
                elif p == -0.5:
                    rep = graph.call_function(aten.rsqrt.default, args=(src,))
                elif p == -1.0:
                    rep = graph.call_function(operator.truediv, args=(1.0, src))
                else:
                    continue
            if rep is not src:
                rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    square_targets = {torch.square, aten.square.default}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in square_targets and len(node.args) == 1 and not node.kwargs:
            src = node.args[0]
            with graph.inserting_before(node):
                rep = graph.call_function(operator.mul, args=(src, src))
            rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    repeat_targets = {aten.repeat.default}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in repeat_targets and len(node.args) == 2 and not node.kwargs:
            src, raw_reps = node.args
            src_shape, _ = _node_shape_and_dtype(src) if isinstance(src, torch.fx.Node) else (None, None)
            if src_shape is None or not isinstance(raw_reps, (list, tuple)):
                continue
            reps = []
            valid = True
            for r in raw_reps:
                rv = _resolve_scalar(r)
                if rv is None or isinstance(rv, bool) or int(rv) <= 0:
                    valid = False
                    break
                reps.append(int(rv))
            if not valid or len(reps) < len(src_shape):
                continue
            pad = len(reps) - len(src_shape)
            cur = src
            expand_sizes = []
            needs_expand = pad > 0
            cat_dims = []
            for i, r in enumerate(reps):
                if i < pad:
                    expand_sizes.append(r)
                else:
                    sd = src_shape[i - pad]
                    if isinstance(sd, int) and sd == 1 and r > 1:
                        expand_sizes.append(r)
                        needs_expand = True
                    else:
                        expand_sizes.append(-1)
                        if r > 1:
                            cat_dims.append((i, r))
            with graph.inserting_before(node):
                if needs_expand:
                    cur = graph.call_function(aten.expand.default, args=(cur, expand_sizes))
                for cdim, crep in cat_dims:
                    cur = graph.call_function(torch.cat, args=([cur] * crep, cdim))
            if cur is not src:
                cur.meta.update(node.meta)
            node.replace_all_uses_with(cur)
            graph.erase_node(node)

    unsqueeze_targets = {torch.unsqueeze, aten.unsqueeze.default}
    squeeze_targets = {torch.squeeze, aten.squeeze.dim}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in squeeze_targets and len(node.args) == 2 and not node.kwargs:
            src, s_raw = node.args
            if (isinstance(src, torch.fx.Node) and src.op == "call_function" and
                    src.target in unsqueeze_targets and len(src.args) == 2 and not src.kwargs):
                orig, u_raw = src.args
                orig_shape, _ = _node_shape_and_dtype(orig) if isinstance(orig, torch.fx.Node) else (None, None)
                if (orig_shape is not None and isinstance(s_raw, int) and not isinstance(s_raw, bool) and
                        isinstance(u_raw, int) and not isinstance(u_raw, bool)):
                    out_rank = len(orig_shape) + 1
                    if (s_raw % out_rank) == (u_raw % out_rank):
                        node.replace_all_uses_with(orig)
                        graph.erase_node(node)
                        if not src.users:
                            graph.erase_node(src)
        elif node.op == "call_function" and node.target in reshape_targets and len(node.args) == 2 and not node.kwargs:
            src = node.args[0]
            if (isinstance(src, torch.fx.Node) and src.op == "call_function" and
                    src.target in unsqueeze_targets and len(src.args) == 2 and not src.kwargs):
                orig = src.args[0]
                if isinstance(orig, torch.fx.Node):
                    node.args = (orig, node.args[1])
                    if not src.users:
                        graph.erase_node(src)

    sign_targets = {torch.sign, aten.sign.default}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in sign_targets and len(node.args) == 1 and not node.kwargs:
            src = node.args[0]
            with graph.inserting_before(node):
                gt0 = graph.call_function(aten.gt.Scalar, args=(src, 0.0))
                lt0 = graph.call_function(aten.lt.Scalar, args=(src, 0.0))
                zero = graph.call_function(aten.full_like.default, args=(src, 0.0))
                neg1 = graph.call_function(aten.full_like.default, args=(src, -1.0))
                pos1 = graph.call_function(aten.full_like.default, args=(src, 1.0))
                neg_or_zero = graph.call_function(aten.where.self, args=(lt0, neg1, zero))
                rep = graph.call_function(aten.where.self, args=(gt0, pos1, neg_or_zero))
            rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    mf_targets = {
        aten.masked_fill.Scalar,
        aten.masked_fill_.Scalar,
        aten.masked_fill.Tensor,
        aten.masked_fill_.Tensor,
    }
    ordered_mf = list(graph.nodes)
    pos_mf = {n: i for i, n in enumerate(ordered_mf)}
    for node in ordered_mf:
        if node.op == "call_function" and node.target in mf_targets and len(node.args) == 3:
            src, mask, value = node.args
            if node.target in (aten.masked_fill_.Scalar, aten.masked_fill_.Tensor):
                if not isinstance(src, torch.fx.Node):
                    raise RuntimeError("GaudiRT FX: in-place masked_fill_ target must be a tensor node")
                if src.op == "placeholder":
                    raise RuntimeError("GaudiRT FX: in-place masked_fill_ on a graph placeholder input is unsupported")
                with graph.inserting_before(node):
                    replaced = graph.call_function(aten.where.self, args=(mask, value, src))
                _finish_inplace_replacement(graph, src, node, replaced, pos_mf)
            else:
                with graph.inserting_before(node):
                    replaced = graph.call_function(aten.where.self, args=(mask, value, src))
                replaced.meta.update(node.meta)
                node.replace_all_uses_with(replaced)
                graph.erase_node(node)

    like_fill = {
        torch.zeros_like: 0,
        aten.zeros_like.default: 0,
        torch.ones_like: 1,
        aten.ones_like.default: 1,
    }
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in like_fill and len(node.args) >= 1:
            val = like_fill[node.target]
            kwargs = {}
            if "dtype" in node.kwargs and node.kwargs["dtype"] is not None:
                kwargs["dtype"] = node.kwargs["dtype"]
            with graph.inserting_before(node):
                full_node = graph.call_function(aten.full_like.default, args=(node.args[0], val), kwargs=kwargs)
            full_node.meta.update(node.meta)
            node.replace_all_uses_with(full_node)
            graph.erase_node(node)

    permute_targets = {torch.permute, aten.permute.default}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in permute_targets and len(node.args) >= 2:
            src = node.args[0]
            if len(node.args) == 2 and isinstance(node.args[1], (list, tuple)):
                raw_dims = node.args[1]
            else:
                raw_dims = node.args[1:]
            perm = [int(d) for d in raw_dims]
            rank = len(perm)
            perm = [d + rank if d < 0 else d for d in perm]
            if perm == list(range(rank)):
                node.replace_all_uses_with(src)
                graph.erase_node(node)
                continue
            cur_order = list(range(rank))
            cur_node = src
            with graph.inserting_before(node):
                for i in range(rank):
                    if cur_order[i] != perm[i]:
                        j = cur_order.index(perm[i])
                        cur_order[i], cur_order[j] = cur_order[j], cur_order[i]
                        cur_node = graph.call_function(torch.transpose, args=(cur_node, i, j))
            cur_node.meta.update(node.meta)
            node.replace_all_uses_with(cur_node)
            graph.erase_node(node)

    chunk_targets = {torch.chunk, aten.chunk.default}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in chunk_targets and len(node.args) >= 2:
            src = node.args[0]
            chunks = int(node.args[1])
            dim = int(node.args[2]) if len(node.args) > 2 else int(node.kwargs.get("dim", 0))
            if isinstance(src, torch.fx.Node):
                src_shape, _ = _node_shape_and_dtype(src)
                if src_shape is not None:
                    wdim = dim if dim >= 0 else len(src_shape) + dim
                    if 0 <= wdim < len(src_shape) and isinstance(src_shape[wdim], int):
                        dim_size = src_shape[wdim]
                        split_size = (dim_size + chunks - 1) // chunks
                        sizes = []
                        rem = dim_size
                        while rem > 0:
                            take = min(split_size, rem)
                            sizes.append(take)
                            rem -= take
                        with graph.inserting_before(node):
                            sp = graph.call_function(torch.split, args=(src, sizes, wdim))
                        sp.meta.update(node.meta)
                        node.replace_all_uses_with(sp)
                        graph.erase_node(node)

    unflatten_targets = {torch.unflatten, aten.unflatten.int}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in unflatten_targets and len(node.args) >= 3:
            src = node.args[0]
            dim = int(node.args[1])
            sizes = node.args[2]
            if isinstance(src, torch.fx.Node) and isinstance(sizes, (list, tuple)):
                src_shape, _ = _node_shape_and_dtype(src)
                ex_out = node.meta.get("example_value", node.meta.get("val"))
                if src_shape is not None:
                    wdim = dim % len(src_shape)
                    if (isinstance(ex_out, torch.Tensor) and ex_out.ndim >= 1 and
                            all(_is_concrete_positive_int(d) for d in ex_out.shape[1:])):
                        d0 = -1 if isinstance(ex_out.shape[0], torch.SymInt) else int(ex_out.shape[0])
                        target_shape = [d0, *(int(d) for d in ex_out.shape[1:])]
                    else:
                        sz_list = [-1 if isinstance(s, torch.SymInt) else int(s) for s in sizes]
                        if sz_list.count(-1) == 1 and _is_concrete_positive_int(src_shape[wdim]):
                            known = math.prod(s for s in sz_list if s != -1)
                            if known > 0 and int(src_shape[wdim]) % known == 0:
                                sz_list[sz_list.index(-1)] = int(src_shape[wdim]) // known
                        target_shape = [
                            -1 if isinstance(d, torch.SymInt) else int(d)
                            for d in (*src_shape[:wdim], *sz_list, *src_shape[wdim + 1:])
                        ]
                    with graph.inserting_before(node):
                        rep = graph.call_function(aten.reshape.default, args=(src, target_shape))
                    rep.meta.update(node.meta)
                    node.replace_all_uses_with(rep)
                    graph.erase_node(node)

    flatten_targets = {torch.flatten, aten.flatten.using_ints}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in flatten_targets and len(node.args) >= 1:
            src = node.args[0]
            start_dim = int(node.args[1]) if len(node.args) > 1 else int(node.kwargs.get("start_dim", 0))
            end_dim = int(node.args[2]) if len(node.args) > 2 else int(node.kwargs.get("end_dim", -1))
            if isinstance(src, torch.fx.Node):
                src_shape, _ = _node_shape_and_dtype(src)
                ex_out = node.meta.get("example_value", node.meta.get("val"))
                if src_shape is not None:
                    ndim = len(src_shape)
                    ws, we = start_dim % ndim, end_dim % ndim
                    if (isinstance(ex_out, torch.Tensor) and ex_out.ndim >= 1 and
                            all(_is_concrete_positive_int(d) for d in ex_out.shape[1:])):
                        d0 = -1 if isinstance(ex_out.shape[0], torch.SymInt) else int(ex_out.shape[0])
                        target_shape = [d0, *(int(d) for d in ex_out.shape[1:])]
                    elif all(_is_concrete_positive_int(d) for d in src_shape[ws:we + 1]):
                        flat_w = math.prod(int(d) for d in src_shape[ws:we + 1])
                        target_shape = [
                            -1 if isinstance(d, torch.SymInt) else int(d)
                            for d in (*src_shape[:ws], flat_w, *src_shape[we + 1:])
                        ]
                    else:
                        continue
                    with graph.inserting_before(node):
                        rep = graph.call_function(aten.reshape.default, args=(src, target_shape))
                    rep.meta.update(node.meta)
                    node.replace_all_uses_with(rep)
                    graph.erase_node(node)

    # Decompose bmm(transpose(x[T, B, K], 0, 1), w[B, K, N]) into per-branch 2D linear/mm ops
    # so dynamic token dim T stays on axis 0 with zero transpose traffic across T.
    bmm_targets = {torch.bmm, aten.bmm.default}
    transpose_targets = {torch.transpose, aten.transpose.int}
    unbind_targets = {torch.unbind, aten.unbind.int}
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in bmm_targets or len(node.args) != 2 or node.kwargs:
            continue
        lhs, rhs = node.args
        if not (isinstance(lhs, torch.fx.Node) and lhs.op == "call_function" and
                lhs.target in transpose_targets and len(lhs.args) == 3 and not lhs.kwargs):
            continue
        x_src, d0, d1 = lhs.args
        if not (isinstance(x_src, torch.fx.Node) and isinstance(d0, int) and isinstance(d1, int)):
            continue
        x_shape, _ = _node_shape_and_dtype(x_src)
        rhs_shape, _ = _node_shape_and_dtype(rhs) if isinstance(rhs, torch.fx.Node) else (None, None)
        if x_shape is None or rhs_shape is None or len(x_shape) != 3 or len(rhs_shape) != 3:
            continue
        if {d0 % 3, d1 % 3} != {0, 1}:
            continue
        if not (_is_concrete_positive_int(x_shape[1]) and _is_concrete_positive_int(x_shape[2]) and
                all(_is_concrete_positive_int(d) for d in rhs_shape)):
            continue
        b_cnt = int(x_shape[1])
        if not (1 <= b_cnt <= 16 and int(rhs_shape[0]) == b_cnt and int(rhs_shape[1]) == int(x_shape[2])):
            continue
        users = list(node.users)
        if not users:
            continue
        supported_users = True
        need_all = False
        needed_branches = set()
        for u in users:
            if u.op == "call_function" and u.target is operator.getitem and len(u.args) == 2 and isinstance(u.args[1], int):
                needed_branches.add(u.args[1] % b_cnt)
            elif (u.op == "call_function" and u.target in unbind_targets and len(u.args) >= 1 and
                    (int(u.args[1]) if len(u.args) > 1 else int(u.kwargs.get("dim", 0))) % 3 == 0 and
                    all(uu.op == "call_function" and uu.target is operator.getitem and
                        len(uu.args) == 2 and isinstance(uu.args[1], int) for uu in u.users)):
                for uu in u.users:
                    needed_branches.add(uu.args[1] % b_cnt)
            elif (u.op == "call_function" and u.target in transpose_targets and
                    len(u.args) == 3 and not u.kwargs and
                    isinstance(u.args[1], int) and isinstance(u.args[2], int) and
                    {u.args[1] % 3, u.args[2] % 3} == {0, 1}):
                need_all = True
            else:
                supported_users = False
                break
        if not supported_users:
            continue
        if need_all:
            needed_branches = set(range(b_cnt))
        use_linear = False
        w_src = rhs
        if (isinstance(rhs, torch.fx.Node) and rhs.op == "call_function" and
                rhs.target in transpose_targets and len(rhs.args) == 3 and not rhs.kwargs and
                isinstance(rhs.args[1], int) and isinstance(rhs.args[2], int) and
                {rhs.args[1] % 3, rhs.args[2] % 3} == {1, 2}):
            use_linear = True
            w_src = rhs.args[0]
        ex_x = x_src.meta.get("example_value", x_src.meta.get("val"))
        ex_w = w_src.meta.get("example_value", w_src.meta.get("val"))
        ex_y = node.meta.get("example_value", node.meta.get("val"))
        y_branches = {}
        with graph.inserting_before(node):
            for b in sorted(needed_branches):
                xb = graph.call_function(operator.getitem, args=(x_src, (slice(None), b, slice(None))))
                if isinstance(ex_x, torch.Tensor):
                    xb.meta["example_value"] = ex_x[:, b, :]
                wb = graph.call_function(operator.getitem, args=(w_src, b))
                if isinstance(ex_w, torch.Tensor):
                    wb.meta["example_value"] = ex_w[b]
                if use_linear:
                    yb = graph.call_function(torch.nn.functional.linear, args=(xb, wb))
                else:
                    yb = graph.call_function(torch.mm, args=(xb, wb))
                if isinstance(ex_y, torch.Tensor):
                    yb.meta["example_value"] = ex_y[b]
                y_branches[b] = yb
        for u in users:
            if u.op == "call_function" and u.target is operator.getitem:
                u.replace_all_uses_with(y_branches[u.args[1] % b_cnt])
                graph.erase_node(u)
            elif u.op == "call_function" and u.target in unbind_targets:
                for uu in list(u.users):
                    uu.replace_all_uses_with(y_branches[uu.args[1] % b_cnt])
                    graph.erase_node(uu)
                graph.erase_node(u)
            elif u.op == "call_function" and u.target in transpose_targets:
                with graph.inserting_before(u):
                    unsqueezed = []
                    for b in range(b_cnt):
                        ub = graph.call_function(aten.unsqueeze.default, args=(y_branches[b], 1))
                        if isinstance(ex_y, torch.Tensor):
                            ub.meta["example_value"] = ex_y[b].unsqueeze(1)
                        unsqueezed.append(ub)
                    rep = graph.call_function(torch.cat, args=(unsqueezed, 1))
                rep.meta.update(u.meta)
                u.replace_all_uses_with(rep)
                graph.erase_node(u)
        graph.erase_node(node)
        if not lhs.users:
            graph.erase_node(lhs)
        if use_linear and not rhs.users:
            graph.erase_node(rhs)

    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in unbind_targets and len(node.args) >= 1:
            src = node.args[0]
            dim = int(node.args[1]) if len(node.args) > 1 else int(node.kwargs.get("dim", 0))
            if isinstance(src, torch.fx.Node) and node.users and all(
                u.op == "call_function" and u.target is operator.getitem and len(u.args) == 2 and
                isinstance(u.args[1], int)
                for u in node.users
            ):
                src_shape, _ = _node_shape_and_dtype(src)
                if src_shape is not None:
                    wdim = dim % len(src_shape)
                    if _is_concrete_positive_int(src_shape[wdim]):
                        sizes = [1] * int(src_shape[wdim])
                        with graph.inserting_before(node):
                            sp = graph.call_function(torch.split, args=(src, sizes, wdim))
                        sp.meta.update(node.meta)
                        for u in list(node.users):
                            idx = u.args[1]
                            with graph.inserting_before(u):
                                gi = graph.call_function(operator.getitem, args=(sp, idx))
                                sq = graph.call_function(aten.squeeze.dim, args=(gi, wdim))
                            sq.meta.update(u.meta)
                            u.replace_all_uses_with(sq)
                            graph.erase_node(u)
                        graph.erase_node(node)

    mul_targets = {operator.mul, torch.mul, aten.mul.Tensor, aten.mul.Scalar}
    div_targets = {operator.truediv, torch.div, aten.div.Tensor, aten.div.Scalar}
    tanh_targets = {torch.tanh, aten.tanh.default}
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in mul_targets or len(node.args) != 2:
            continue
        a, b = node.args
        cap = _resolve_scalar(b)
        tanh_node = a
        if cap is None:
            cap = _resolve_scalar(a)
            tanh_node = b
        if cap is None or isinstance(cap, bool) or float(cap) <= 0.0:
            continue
        cap_f = float(cap)
        if not (isinstance(tanh_node, torch.fx.Node) and tanh_node.op == "call_function" and
                tanh_node.target in tanh_targets and len(tanh_node.args) == 1 and
                len(tanh_node.users) == 1):
            continue
        scaled = tanh_node.args[0]
        if not (isinstance(scaled, torch.fx.Node) and scaled.op == "call_function" and
                len(scaled.args) == 2 and len(scaled.users) == 1):
            continue
        src = None
        if scaled.target in div_targets:
            denom = _resolve_scalar(scaled.args[1])
            if denom is not None and not isinstance(denom, bool) and abs(float(denom) - cap_f) <= 1e-5 * cap_f:
                src = scaled.args[0]
        elif scaled.target in mul_targets:
            inv_l = _resolve_scalar(scaled.args[0])
            inv_r = _resolve_scalar(scaled.args[1])
            if inv_r is not None and not isinstance(inv_r, bool) and abs(float(inv_r) * cap_f - 1.0) <= 1e-5:
                src = scaled.args[0]
            elif inv_l is not None and not isinstance(inv_l, bool) and abs(float(inv_l) * cap_f - 1.0) <= 1e-5:
                src = scaled.args[1]
        if src is None:
            continue
        with graph.inserting_before(node):
            fused = graph.call_function(_fx_softcap, args=(src, cap_f))
        fused.meta.update(node.meta)
        node.replace_all_uses_with(fused)
        graph.erase_node(node)
        graph.erase_node(tanh_node)
        graph.erase_node(scaled)

    softcap_pkt = getattr(torch.ops.gaudirt, "softcap_", None)
    softcap_inplace_targets = tuple(
        t for t in (softcap_pkt, getattr(softcap_pkt, "default", None)) if t is not None
    )
    if softcap_inplace_targets:
        ordered = list(graph.nodes)
        pos = {n: i for i, n in enumerate(ordered)}
        for node in ordered:
            if node.op != "call_function" or node.target not in softcap_inplace_targets:
                continue
            if len(node.args) < 1 or len(node.args) > 2:
                raise RuntimeError("GaudiRT FX: unsupported softcap_ arguments")
            x = node.args[0]
            raw_cap = node.args[1] if len(node.args) == 2 else node.kwargs.get("cap")
            cap_val = _resolve_scalar(raw_cap)
            if not isinstance(x, torch.fx.Node):
                raise RuntimeError("GaudiRT FX: softcap_ target must be a tensor node")
            if x.op == "placeholder":
                raise RuntimeError("GaudiRT FX: in-place softcap_ on a graph placeholder input is unsupported")
            if cap_val is None or isinstance(cap_val, bool) or not math.isfinite(float(cap_val)) or float(cap_val) <= 0.0:
                raise RuntimeError("GaudiRT FX: softcap_ cap must be finite and positive")
            with graph.inserting_before(node):
                fused = graph.call_function(_fx_softcap, args=(x, float(cap_val)))
            _finish_inplace_replacement(graph, x, node, fused, pos)

    _unfold_head_flattening_reshapes(graph)

    # Generic SwiGLU [gate; up] pattern fusion:
    #   g, u = split(src, [W, W], dim=-1); silu(g) * u  ->  gaudirt.silu_and_mul(src)
    silu_mul_op = getattr(torch.ops.gaudirt, "silu_and_mul", None)
    silu_mul_tgt = getattr(silu_mul_op, "default", silu_mul_op) if silu_mul_op is not None else None
    silu_targets = {torch.nn.functional.silu, aten.silu.default}
    split_fn_targets = {torch.split, aten.split.Tensor, aten.split_with_sizes.default}
    if silu_mul_tgt is not None:
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in mul_targets or len(node.args) != 2:
                continue
            a, b = node.args
            silu_n, other_n = None, None
            if (isinstance(a, torch.fx.Node) and a.op == "call_function" and
                    a.target in silu_targets and len(a.args) == 1 and isinstance(b, torch.fx.Node)):
                silu_n, other_n = a, b
            elif (isinstance(b, torch.fx.Node) and b.op == "call_function" and
                    b.target in silu_targets and len(b.args) == 1 and isinstance(a, torch.fx.Node)):
                silu_n, other_n = b, a
            if silu_n is None:
                continue
            g_n = silu_n.args[0]
            if not (isinstance(g_n, torch.fx.Node) and g_n.op == "call_function" and
                    g_n.target is operator.getitem and len(g_n.args) == 2 and g_n.args[1] == 0 and
                    other_n.op == "call_function" and other_n.target is operator.getitem and
                    len(other_n.args) == 2 and other_n.args[1] == 1 and g_n.args[0] is other_n.args[0]):
                continue
            sp_n = g_n.args[0]
            if not (isinstance(sp_n, torch.fx.Node) and sp_n.op == "call_function" and
                    sp_n.target in split_fn_targets and len(sp_n.args) >= 2):
                continue
            src = sp_n.args[0]
            sizes = sp_n.args[1]
            dim = int(sp_n.args[2]) if len(sp_n.args) > 2 else int(sp_n.kwargs.get("dim", 0))
            if not isinstance(src, torch.fx.Node):
                continue
            src_sh, src_dt = _node_shape_and_dtype(src)
            if src_sh is None or src_dt != torch.bfloat16 or len(src_sh) < 2:
                continue
            wdim = dim % len(src_sh)
            if wdim != len(src_sh) - 1 or not _is_concrete_positive_int(src_sh[-1]):
                continue
            half = int(src_sh[-1]) // 2
            ok_sizes = (
                (isinstance(sizes, (list, tuple)) and len(sizes) == 2 and
                 sizes[0] == half and sizes[1] == half) or
                (isinstance(sizes, int) and sizes == half and int(src_sh[-1]) == 2 * half)
            )
            if not ok_sizes or (half % 64) != 0:
                continue
            with graph.inserting_before(node):
                rep = graph.call_function(silu_mul_tgt, args=(src,))
            rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    # Generic AdaLN modulate and gated residual add pattern fusion:
    #   rms_norm(x, D, gamma, eps) * (1 + scale_table[idx]) + shift_table[idx] -> gaudirt.adaln_modulate
    #   residual + gate_table[idx] * sub -> gaudirt.gated_residual_add
    adaln_op = getattr(torch.ops.gaudirt, "adaln_modulate", None)
    adaln_tgt = getattr(adaln_op, "default", adaln_op) if adaln_op is not None else None
    gres_op = getattr(torch.ops.gaudirt, "gated_residual_add", None)
    gres_tgt = getattr(gres_op, "default", gres_op) if gres_op is not None else None
    add_fn_targets = {operator.add, torch.add, aten.add.Tensor, aten.add.Scalar}
    idx_sel_targets = {torch.index_select, aten.index_select.default}
    rms_fn_targets = {torch.rms_norm, torch.nn.functional.rms_norm, aten.rms_norm.default}

    def _match_mod_table_select(n):
        """Return (mod_table, chunk_idx, adaln_idx, width) if n == split(mod_table, [D,...], -1)[c].index_select(0, idx)."""
        if not (isinstance(n, torch.fx.Node) and n.op == "call_function" and
                n.target in idx_sel_targets and len(n.args) == 3 and not n.kwargs and
                n.args[1] == 0):
            return None
        chunk_node, _, idx_node = n.args
        if not (isinstance(idx_node, torch.fx.Node) and idx_node.op == "placeholder"):
            return None
        idx_sh, idx_dt = _node_shape_and_dtype(idx_node)
        if idx_sh is None or len(idx_sh) != 1 or idx_dt not in (torch.int32, torch.int64):
            return None
        if not (isinstance(chunk_node, torch.fx.Node) and chunk_node.op == "call_function" and
                chunk_node.target is operator.getitem and len(chunk_node.args) == 2 and
                isinstance(chunk_node.args[1], int)):
            return None
        sp_node, chunk_idx = chunk_node.args
        if not (isinstance(sp_node, torch.fx.Node) and sp_node.op == "call_function" and
                sp_node.target in split_fn_targets and len(sp_node.args) >= 2):
            return None
        mod_table = sp_node.args[0]
        if not isinstance(mod_table, torch.fx.Node):
            return None
        mod_sh, mod_dt = _node_shape_and_dtype(mod_table)
        if mod_sh is None or mod_dt != torch.bfloat16 or len(mod_sh) != 2:
            return None
        if not (_is_concrete_positive_int(mod_sh[0]) and _is_concrete_positive_int(mod_sh[1])):
            return None
        dim = int(sp_node.args[2]) if len(sp_node.args) > 2 else int(sp_node.kwargs.get("dim", 0))
        if (dim % 2) != 1:
            return None
        sizes = sp_node.args[1]
        if isinstance(sizes, (list, tuple)) and len(sizes) >= 1 and all(
            isinstance(s, int) and s == sizes[0] for s in sizes
        ):
            width = int(sizes[0])
        elif isinstance(sizes, int) and sizes > 0 and (int(mod_sh[1]) % sizes) == 0:
            width = int(sizes)
        else:
            return None
        if width < 128 or width > 16384 or (width % 128) != 0 or (int(mod_sh[1]) % width) != 0:
            return None
        if not (0 <= chunk_idx < (int(mod_sh[1]) // width)):
            return None
        return mod_table, chunk_idx, idx_node, width

    def _ok_adaln_tensor(t_node, width: int) -> bool:
        sh, dt = _node_shape_and_dtype(t_node)
        if sh is None or dt != torch.bfloat16 or sh[-1] != width:
            return False
        return len(sh) == 2 or (len(sh) == 3 and isinstance(sh[0], int) and sh[0] == 1)

    if adaln_tgt is not None:
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in add_fn_targets or len(node.args) != 2:
                continue
            lhs, rhs = node.args
            mul_n, shift_info = None, None
            for cand_mul, cand_shift in ((lhs, rhs), (rhs, lhs)):
                if (isinstance(cand_mul, torch.fx.Node) and cand_mul.op == "call_function" and
                        cand_mul.target in mul_targets and len(cand_mul.args) == 2):
                    s_info = _match_mod_table_select(cand_shift)
                    if s_info is not None:
                        mul_n, shift_info = cand_mul, s_info
                        break
            if mul_n is None:
                continue
            mod_table, shift_chunk, idx_node, width = shift_info
            m_a, m_b = mul_n.args
            norm_n, scale_chunk = None, None
            for cand_norm, cand_scale_add in ((m_a, m_b), (m_b, m_a)):
                if not (isinstance(cand_norm, torch.fx.Node) and cand_norm.op == "call_function" and
                        cand_norm.target in rms_fn_targets and len(cand_norm.args) >= 2):
                    continue
                if not (isinstance(cand_scale_add, torch.fx.Node) and cand_scale_add.op == "call_function" and
                        cand_scale_add.target in add_fn_targets and len(cand_scale_add.args) == 2):
                    continue
                sa, sb = cand_scale_add.args
                sc_node = None
                if _resolve_scalar(sa) == 1.0:
                    sc_node = sb
                elif _resolve_scalar(sb) == 1.0:
                    sc_node = sa
                if sc_node is None:
                    continue
                sc_info = _match_mod_table_select(sc_node)
                if sc_info is not None and sc_info[0] is mod_table and sc_info[2] is idx_node and sc_info[3] == width:
                    norm_n, scale_chunk = cand_norm, sc_info[1]
                    break
            if norm_n is None:
                continue
            x_node = norm_n.args[0]
            if not (isinstance(x_node, torch.fx.Node) and _ok_adaln_tensor(x_node, width)):
                continue
            gamma_node = norm_n.args[2] if len(norm_n.args) > 2 else norm_n.kwargs.get("weight")
            eps_raw = norm_n.args[3] if len(norm_n.args) > 3 else norm_n.kwargs.get("eps")
            if eps_raw is None:
                eps_val = float(torch.finfo(torch.bfloat16).eps)
            else:
                ev = _resolve_scalar(eps_raw)
                if ev is None or isinstance(ev, bool) or not math.isfinite(float(ev)) or float(ev) < 0.0:
                    continue
                eps_val = float(ev)
            with graph.inserting_before(node):
                rep = graph.call_function(
                    adaln_tgt,
                    args=(x_node, mod_table, idx_node, gamma_node, eps_val, int(shift_chunk), int(scale_chunk)),
                )
            rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    if gres_tgt is not None:
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in add_fn_targets or len(node.args) != 2:
                continue
            lhs, rhs = node.args
            matched = None
            for cand_res, cand_mul in ((lhs, rhs), (rhs, lhs)):
                if not (isinstance(cand_res, torch.fx.Node) and isinstance(cand_mul, torch.fx.Node) and
                        cand_mul.op == "call_function" and cand_mul.target in mul_targets and
                        len(cand_mul.args) == 2):
                    continue
                ma, mb = cand_mul.args
                for cand_gate, cand_sub in ((ma, mb), (mb, ma)):
                    g_info = _match_mod_table_select(cand_gate)
                    if (g_info is not None and isinstance(cand_sub, torch.fx.Node) and
                            _ok_adaln_tensor(cand_res, g_info[3]) and _ok_adaln_tensor(cand_sub, g_info[3])):
                        matched = (cand_res, cand_sub, g_info[0], g_info[2], g_info[1])
                        break
                if matched is not None:
                    break
            if matched is None:
                continue
            res_n, sub_n, mod_table, idx_node, gate_chunk = matched
            with graph.inserting_before(node):
                rep = graph.call_function(
                    gres_tgt,
                    args=(res_n, sub_n, mod_table, idx_node, int(gate_chunk)),
                )
            rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    type_as_targets = {torch.Tensor.type_as}
    if hasattr(aten, "type_as"):
        type_as_targets.add(aten.type_as.default)
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in type_as_targets and len(node.args) == 2:
            src, peer = node.args
            if isinstance(src, torch.fx.Node) and isinstance(peer, torch.fx.Node):
                _, src_dt = _node_shape_and_dtype(src)
                _, peer_dt = _node_shape_and_dtype(peer)
                if src_dt is not None and peer_dt is not None:
                    if src_dt == peer_dt:
                        node.replace_all_uses_with(src)
                        graph.erase_node(node)
                    else:
                        with graph.inserting_before(node):
                            rep = graph.call_function(aten.to.dtype, args=(src, peer_dt))
                        rep.meta.update(node.meta)
                        node.replace_all_uses_with(rep)
                        graph.erase_node(node)

    sdpa_targets = {
        torch.nn.functional.scaled_dot_product_attention,
        torch._C._nn.scaled_dot_product_attention,
        aten.scaled_dot_product_attention.default,
    }
    transpose_fn_targets = {torch.transpose, aten.transpose.int}

    def _seq_head_transpose_pair(n):
        if not (isinstance(n, torch.fx.Node) and n.op == "call_function" and
                n.target in transpose_fn_targets and len(n.args) == 3 and not n.kwargs and
                isinstance(n.args[0], torch.fx.Node)):
            return None
        sh, _ = _node_shape_and_dtype(n.args[0])
        if sh is None or len(sh) not in (3, 4):
            return None
        ndim = len(sh)
        d0 = int(n.args[1]) % ndim
        d1 = int(n.args[2]) % ndim
        pair = (min(d0, d1), max(d0, d1))
        expected = (0, 1) if ndim == 3 else (1, 2)
        return (ndim, pair) if pair == expected else None

    sdpa_op = getattr(torch.ops.gaudirt, "_sdpa_validated", None)
    sdpa_target = getattr(sdpa_op, "default", sdpa_op) if sdpa_op is not None else None
    if sdpa_target is not None:
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in sdpa_targets:
                continue
            if len(node.args) < 3 or len(node.args) > 6:
                raise RuntimeError("GaudiRT FX: unsupported scaled_dot_product_attention arguments")
            q, k, v = node.args[:3]
            attn_mask = node.args[3] if len(node.args) > 3 else node.kwargs.get("attn_mask", None)
            dropout_p = node.args[4] if len(node.args) > 4 else node.kwargs.get("dropout_p", 0.0)
            is_causal = node.args[5] if len(node.args) > 5 else node.kwargs.get("is_causal", False)
            scale = node.kwargs.get("scale", None)
            enable_gqa = node.kwargs.get("enable_gqa", False)
            dp_val = _resolve_scalar(dropout_p)
            if dp_val is None or float(dp_val) != 0.0:
                raise RuntimeError("GaudiRT FX: scaled_dot_product_attention requires dropout_p == 0.0")
            causal_val = _resolve_scalar(is_causal)
            gqa_val = _resolve_scalar(enable_gqa)
            if causal_val is None or gqa_val is None:
                raise RuntimeError("GaudiRT FX: scaled_dot_product_attention flags must be static booleans")
            if scale is None:
                has_scale, scale_val = False, 0.0
            else:
                s_val = _resolve_scalar(scale)
                if s_val is None or isinstance(s_val, bool) or not math.isfinite(float(s_val)):
                    raise RuntimeError("GaudiRT FX: scaled_dot_product_attention scale must be a finite scalar")
                has_scale, scale_val = True, float(s_val)

            # Fold adjacent (L,H,D)<->(H,L,D) or (B,L,H,D)<->(B,H,L,D) transposes into SDPA.
            tp_q = _seq_head_transpose_pair(q)
            tp_k = _seq_head_transpose_pair(k)
            tp_v = _seq_head_transpose_pair(v)
            single_user = next(iter(node.users)) if len(node.users) == 1 else None
            tp_out = _seq_head_transpose_pair(single_user) if single_user is not None else None
            if (attn_mask is None and tp_q is not None and tp_q == tp_k == tp_v == tp_out and
                    len(q.users) == 1 and len(k.users) == 1 and len(v.users) == 1):
                with graph.inserting_before(single_user):
                    rep = graph.call_function(
                        sdpa_target,
                        args=(q.args[0], k.args[0], v.args[0], None, bool(causal_val),
                              bool(has_scale), float(scale_val), bool(gqa_val), True),
                    )
                rep.meta.update(single_user.meta)
                single_user.replace_all_uses_with(rep)
                graph.erase_node(single_user)
                graph.erase_node(node)
                for tn in (q, k, v):
                    if not tn.users:
                        graph.erase_node(tn)
            else:
                with graph.inserting_before(node):
                    rep = graph.call_function(
                        sdpa_target,
                        args=(q, k, v, attn_mask, bool(causal_val), bool(has_scale),
                              float(scale_val), bool(gqa_val), False),
                    )
                rep.meta.update(node.meta)
                node.replace_all_uses_with(rep)
                graph.erase_node(node)

    def _resolve_static_arg(value):
        direct = _resolve_scalar(value)
        if direct is not None:
            return direct
        if isinstance(value, torch.fx.Node):
            ex = value.meta.get("example_value", value.meta.get("val"))
            return _resolve_scalar(ex)
        return None

    sink_op = getattr(torch.ops.gaudirt, "sdpa_with_sink", None)
    sink_val_op = getattr(torch.ops.gaudirt, "_sdpa_with_sink_validated", None)
    sink_val_target = getattr(sink_val_op, "default", sink_val_op) if sink_val_op is not None else None
    if sink_op is not None and sink_val_target is not None:
        sink_targets = {sink_op}
        if hasattr(sink_op, "default"):
            sink_targets.add(sink_op.default)
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in sink_targets:
                continue
            if len(node.args) < 4 or len(node.args) > 9:
                raise RuntimeError("GaudiRT FX: unsupported sdpa_with_sink arguments")
            q, k, v, sinks = node.args[:4]
            attn_mask = node.args[4] if len(node.args) > 4 else node.kwargs.get("attn_mask", None)
            is_causal = node.args[5] if len(node.args) > 5 else node.kwargs.get("is_causal", False)
            scale = node.args[6] if len(node.args) > 6 else node.kwargs.get("scale", None)
            enable_gqa = node.args[7] if len(node.args) > 7 else node.kwargs.get("enable_gqa", False)
            is_seq_first = node.args[8] if len(node.args) > 8 else node.kwargs.get("is_seq_first", False)
            causal_val = _resolve_static_arg(is_causal)
            gqa_val = _resolve_static_arg(enable_gqa)
            sf_val = _resolve_static_arg(is_seq_first)
            if causal_val is None or gqa_val is None or sf_val is None:
                raise RuntimeError("GaudiRT FX: sdpa_with_sink flags must be static")
            if scale is None:
                has_scale, scale_val = False, 0.0
            else:
                s_val = _resolve_static_arg(scale)
                if s_val is None or isinstance(s_val, bool) or not math.isfinite(float(s_val)):
                    raise RuntimeError("GaudiRT FX: sdpa_with_sink scale must be a finite scalar")
                has_scale, scale_val = True, float(s_val)
            with graph.inserting_before(node):
                rep = graph.call_function(
                    sink_val_target,
                    args=(q, k, v, sinks, attn_mask, bool(causal_val), bool(has_scale),
                          float(scale_val), bool(gqa_val), bool(sf_val)),
                )
            rep.meta.update(node.meta)
            node.replace_all_uses_with(rep)
            graph.erase_node(node)

    bs_op = getattr(torch.ops.gaudirt, "block_sparse_sdpa", None)
    bs_val_op = getattr(torch.ops.gaudirt, "_block_sparse_sdpa_validated", None)
    bs_val_target = getattr(bs_val_op, "default", bs_val_op) if bs_val_op is not None else None
    if bs_op is not None and bs_val_target is not None:
        bs_targets = {bs_op}
        if hasattr(bs_op, "default"):
            bs_targets.add(bs_op.default)
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in bs_targets:
                continue
            if len(node.args) < 4 or len(node.args) > 7:
                raise RuntimeError("GaudiRT FX: unsupported block_sparse_sdpa arguments")
            q, k, v, block_indices = node.args[:4]
            block_size = node.args[4] if len(node.args) > 4 else node.kwargs.get("block_size", 128)
            scale = node.args[5] if len(node.args) > 5 else node.kwargs.get("scale", None)
            use_fp8 = node.args[6] if len(node.args) > 6 else node.kwargs.get("use_fp8", True)
            bs_val = _resolve_static_arg(block_size)
            fp8_val = _resolve_static_arg(use_fp8)
            if bs_val is None or isinstance(bs_val, bool) or fp8_val is None:
                raise RuntimeError("GaudiRT FX: block_sparse_sdpa block_size and use_fp8 must be static")
            if scale is None:
                has_scale, scale_val = False, 0.0
            else:
                s_val = _resolve_static_arg(scale)
                if s_val is None or isinstance(s_val, bool) or not math.isfinite(float(s_val)):
                    raise RuntimeError("GaudiRT FX: block_sparse_sdpa scale must be a finite scalar")
                has_scale, scale_val = True, float(s_val)

            tp_q = _seq_head_transpose_pair(q)
            tp_k = _seq_head_transpose_pair(k)
            tp_v = _seq_head_transpose_pair(v)
            single_user = next(iter(node.users)) if len(node.users) == 1 else None
            tp_out = _seq_head_transpose_pair(single_user) if single_user is not None else None
            if (tp_q is not None and tp_q == tp_k == tp_v == tp_out and
                    len(q.users) == 1 and len(k.users) == 1 and len(v.users) == 1):
                with graph.inserting_before(single_user):
                    rep = graph.call_function(
                        bs_val_target,
                        args=(q.args[0], k.args[0], v.args[0], block_indices, int(bs_val),
                              bool(has_scale), float(scale_val), bool(fp8_val), True),
                    )
                rep.meta.update(single_user.meta)
                single_user.replace_all_uses_with(rep)
                graph.erase_node(single_user)
                graph.erase_node(node)
                for tn in (q, k, v):
                    if not tn.users:
                        graph.erase_node(tn)
            else:
                with graph.inserting_before(node):
                    rep = graph.call_function(
                        bs_val_target,
                        args=(q, k, v, block_indices, int(bs_val), bool(has_scale),
                              float(scale_val), bool(fp8_val), False),
                    )
                rep.meta.update(node.meta)
                node.replace_all_uses_with(rep)
                graph.erase_node(node)

    btk_op = getattr(torch.ops.gaudirt, "block_topk", None)
    if btk_op is not None:
        btk_targets = {btk_op}
        if hasattr(btk_op, "default"):
            btk_targets.add(btk_op.default)
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in btk_targets:
                continue
            if len(node.args) < 1 or len(node.args) > 2:
                raise RuntimeError("GaudiRT FX: unsupported block_topk arguments")
            scores_arg = node.args[0]
            k_arg = node.args[1] if len(node.args) == 2 else node.kwargs.get("k", None)
            k_val = _resolve_static_arg(k_arg)
            if k_val is None or isinstance(k_val, bool):
                raise RuntimeError("GaudiRT FX: block_topk k must be a static integer")
            node.args = (scores_arg, int(k_val))
            node.kwargs = {}

    pkv_op = getattr(torch.ops.gaudirt, "pooled_kv_topk", None)
    if pkv_op is not None:
        pkv_targets = {pkv_op}
        if hasattr(pkv_op, "default"):
            pkv_targets.add(pkv_op.default)
        for node in list(graph.nodes):
            if node.op != "call_function" or node.target not in pkv_targets:
                continue
            if len(node.args) < 2 or len(node.args) > 7:
                raise RuntimeError("GaudiRT FX: unsupported pooled_kv_topk arguments")
            q_a, k_a = node.args[0], node.args[1]
            pb_a = node.args[2] if len(node.args) > 2 else node.kwargs.get("prior_bias", None)
            bs_a = node.args[3] if len(node.args) > 3 else node.kwargs.get("block_size", 128)
            ks_a = node.args[4] if len(node.args) > 4 else node.kwargs.get("k_sel", 0)
            kr_a = node.args[5] if len(node.args) > 5 else node.kwargs.get("keep_ratio", 0.2)
            sf_a = node.args[6] if len(node.args) > 6 else node.kwargs.get("is_seq_first", False)
            bs_v = _resolve_static_arg(bs_a)
            ks_v = _resolve_static_arg(ks_a)
            kr_v = _resolve_static_arg(kr_a)
            sf_v = _resolve_static_arg(sf_a)
            if (bs_v is None or isinstance(bs_v, bool) or ks_v is None or isinstance(ks_v, bool) or
                    kr_v is None or isinstance(kr_v, bool) or sf_v is None):
                raise RuntimeError("GaudiRT FX: pooled_kv_topk parameters must be static")
            node.args = (q_a, k_a, pb_a, int(bs_v), int(ks_v), float(kr_v), bool(sf_v))
            node.kwargs = {}

    from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in reshape_targets and len(node.args) == 2 and not node.kwargs:
            src = node.args[0]
            if not isinstance(src, torch.fx.Node):
                continue
            ex_src = src.meta.get("example_value", src.meta.get("val"))
            ex_out = node.meta.get("example_value", node.meta.get("val"))
            if (isinstance(ex_src, torch.Tensor) and isinstance(ex_out, torch.Tensor) and
                    not free_unbacked_symbols(ex_src) and not free_unbacked_symbols(ex_out) and
                    ex_src.dtype == ex_out.dtype and ex_src.is_contiguous() and ex_out.is_contiguous() and
                    len(ex_src.shape) == len(ex_out.shape) and all(
                        (a == b if isinstance(a, int) and isinstance(b, int) else str(a) == str(b))
                        for a, b in zip(ex_src.shape, ex_out.shape)
                    )):
                node.replace_all_uses_with(src)
                graph.erase_node(node)


def decompose_and_canonicalize_fx(
    graph_module: torch.fx.GraphModule, example_inputs=None, extra_impure=()
) -> torch.fx.GraphModule:
    if example_inputs is not None:
        placeholders = [n for n in graph_module.graph.nodes if n.op == "placeholder"]
        for node, ex in zip(placeholders, example_inputs):
            if "example_value" not in node.meta and "val" not in node.meta:
                node.meta["example_value"] = ex
    _functionalize_inplace_arith(graph_module.graph)
    _fold_scalar_tensors(graph_module)
    _canonicalize_methods_and_core_ops(graph_module)
    graph_module.graph.eliminate_dead_code(
        is_impure_node=lambda n: _is_impure_fx_node(n, extra_impure)
    )
    graph_module.recompile()
    return graph_module
