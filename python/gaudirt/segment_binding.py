"""Bind stable FX inputs once, retaining Dynamo's C++ guard checks."""

import builtins
import dataclasses
import enum
import functools
import types
import weakref

import torch

from . import _C


_IMMUTABLE_TYPES = (
    int,
    float,
    complex,
    str,
    bool,
    bytes,
    type(None),
    frozenset,
    tuple,
    enum.Enum,
    functools.partial,
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.CodeType,
    property,
)
_EVAL_BUILTINS = {"dict": dict, "list": list, "type": type, "getattr": getattr, "tuple": tuple}
_MIN_PROMOTED_SUBTREE_NODES = 32


def _has_nonempty_slots(cls):
    for base in cls.__mro__:
        if base is object:
            continue
        slots = base.__dict__.get("__slots__")
        if slots:
            return True
    return False


def _is_provably_immutable_type(cls):
    if issubclass(cls, _IMMUTABLE_TYPES):
        return True
    dc_params = getattr(cls, "__dataclass_params__", None)
    if dc_params is not None and getattr(dc_params, "frozen", False):
        return True
    struct_cfg = getattr(cls, "__struct_config__", None)
    if struct_cfg is not None and getattr(struct_cfg, "frozen", False):
        return True
    # Zero instance storage beyond PyObject_HEAD (e.g. stateless __slots__ = ()).
    if cls.__basicsize__ == object.__basicsize__ and cls.__itemsize__ == 0:
        return True
    return False


def _iter_children(node):
    children = list(node.get_child_managers())
    if hasattr(node, "get_key_value_managers"):
        for key_mgr, val_mgr in node.get_key_value_managers().values():
            if key_mgr is not None:
                children.append(key_mgr)
            if val_mgr is not None:
                children.append(val_mgr)
    return children


def _inspect_watchable_node(node, env, eval_globals):
    """Classify one GuardManager node for PEP 699 dict/type watching.

    Returns ``(ok, dicts_to_watch, types_to_watch)``.
    """
    cls = node.get_type_of_guarded_value()
    if issubclass(cls, torch.Tensor):
        return (node.has_no_accessors(), (), ())
    source = node.get_source()
    if issubclass(cls, torch.nn.Module):
        if _has_nonempty_slots(cls):
            return (False, (), ())
        try:
            obj = eval(builtins.compile(source, "<gaudirt-guard>", "eval"), eval_globals, env)
        except Exception:
            return (False, (), ())
        if not isinstance(obj, torch.nn.Module) or not isinstance(getattr(obj, "__dict__", None), dict):
            return (False, (), ())
        dicts = [obj.__dict__]
        for sub_dict in (obj._parameters, obj._buffers, obj._modules):
            if isinstance(sub_dict, dict):
                dicts.append(sub_dict)
        return (True, dicts, (type(obj),))
    if issubclass(cls, dict):
        if source.startswith("dict(") and source.endswith(".__dict__)"):
            inner = source[len("dict(") : -len(".__dict__)")]
            try:
                owner = eval(builtins.compile(inner, "<gaudirt-guard>", "eval"), eval_globals, env)
            except Exception:
                return (False, (), ())
            if isinstance(owner, type):
                return (True, (), (owner,))
        try:
            obj = eval(builtins.compile(source, "<gaudirt-guard>", "eval"), eval_globals, env)
        except Exception:
            return (False, (), ())
        if not isinstance(obj, dict):
            return (False, (), ())
        return (True, (obj,), ())
    if issubclass(cls, type):
        try:
            obj = eval(builtins.compile(source, "<gaudirt-guard>", "eval"), eval_globals, env)
        except Exception:
            return (False, (), ())
        if not isinstance(obj, type):
            return (False, (), ())
        return (True, (), (obj,))
    if _is_provably_immutable_type(cls):
        return (True, (), (cls,))
    if issubclass(cls, list) and source.startswith("list(dict.keys("):
        # Derived from a dict node whose dict is already watched in the same subtree.
        return (True, (), ())
    if issubclass(cls, (list, set, bytearray)) or _has_nonempty_slots(cls):
        return (False, (), ())
    try:
        obj = eval(builtins.compile(source, "<gaudirt-guard>", "eval"), eval_globals, env)
    except Exception:
        return (False, (), ())
    obj_dict = getattr(obj, "__dict__", None)
    if not isinstance(obj_dict, dict):
        return (False, (), ())
    return (True, (obj_dict,), (type(obj),))


def _promote_watched_module_roots(guard_manager, frame_locals, globals_):
    """Prune static nn.Module guard subtrees via C++ tag_safe_root + PEP 699 dict/type watchers.

    Performs a post-order traversal mirroring Dynamo's ``find_tag_safe_roots``.
    Every dict (nn.Module.__dict__, _parameters, _buffers, _modules, and helper
    dicts) and every class type inside each promoted nn.Module subtree is watched
    by CPython's ``PyDict_Watch`` / ``PyType_Watch``. Any mutation immediately
    invalidates the C++ lambda guard on ``guard_manager.root``. Branches with
    unwatchable mutable state (lists, sets, non-empty slots, symbolic tensors)
    remain checked by Dynamo's regular C++ guards while their watchable sibling
    and child nn.Module subtrees are still promoted.
    """
    watcher_cls = getattr(_C, "_ModelStateWatcher", None)
    if watcher_cls is None or not watcher_cls.supported():
        return None
    env = {"L": frame_locals, "G": globals_}
    eval_globals = {"__builtins__": _EVAL_BUILTINS}

    def visit(node):
        all_children_ok = True
        subtree_nodes = []
        subtree_dicts = []
        subtree_types = []
        roots = []
        for child in _iter_children(node):
            c_ok, c_nodes, c_dicts, c_types, c_roots = visit(child)
            roots.extend(c_roots)
            if c_ok and all_children_ok:
                subtree_nodes.extend(c_nodes)
                subtree_dicts.extend(c_dicts)
                subtree_types.extend(c_types)
            else:
                all_children_ok = False
        if not all_children_ok:
            return (False, (), (), (), roots)
        ok, n_dicts, n_types = _inspect_watchable_node(node, env, eval_globals)
        if not ok:
            return (False, (), (), (), roots)
        subtree_nodes.append(node)
        subtree_dicts.extend(n_dicts)
        subtree_types.extend(n_types)
        if issubclass(node.get_type_of_guarded_value(), torch.nn.Module):
            return (True, subtree_nodes, subtree_dicts, subtree_types,
                    [(node, subtree_nodes, subtree_dicts, subtree_types)])
        return (True, subtree_nodes, subtree_dicts, subtree_types, roots)

    candidates = []
    for top_child in _iter_children(guard_manager.root):
        _, _, _, _, child_roots = visit(top_child)
        candidates.extend(child_roots)

    watchers = []
    max_dicts = 0
    for mod_mgr, subtree_nodes, subtree_dicts, subtree_types in candidates:
        if mod_mgr.is_tag_safe_root() or len(subtree_nodes) < _MIN_PROMOTED_SUBTREE_NODES:
            continue
        watcher = watcher_cls()
        seen_dicts = set()
        seen_types = set()
        sound = True
        for d in subtree_dicts:
            did = id(d)
            if did in seen_dicts:
                continue
            seen_dicts.add(did)
            if not watcher.watch_dict(d):
                sound = False
                break
        if sound:
            for t in subtree_types:
                tid = id(t)
                if tid in seen_types:
                    continue
                seen_types.add(tid)
                if not watcher.watch_type(t):
                    sound = False
                    break
        if not sound or not watcher.valid():
            watcher.clear()
            continue
        for node in subtree_nodes:
            node.mark_tag_safe()
        mod_mgr.mark_tag_safe_root()
        guard_manager.root.add_lambda_guard(
            watcher._check_guard, ["GaudiRT static module state watcher"], None
        )
        watchers.append(watcher)
        max_dicts = max(max_dicts, len(seen_dicts))

    if watchers:
        patch_kwargs = {}
        if hasattr(torch._dynamo.config, "max_saved_pointers_for_recursive_dict_tags_check"):
            patch_kwargs["max_saved_pointers_for_recursive_dict_tags_check"] = max(8192, max_dicts * 4)
        with torch._dynamo.config.patch(**patch_kwargs):
            guard_manager.root.check(frame_locals)
    return watchers or None


def _result_template(value, outputs):
    if isinstance(value, torch.Tensor):
        for index, output in enumerate(outputs):
            if value is output:
                return ("tensor", index)
        raise ValueError("result tensor is not a segment output")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = dataclasses.fields(value)
        if any(not field.init for field in fields) or hasattr(type(value), "__post_init__"):
            raise ValueError("result dataclass needs custom initialization")
        return ("dataclass", (type(value), tuple((field.name, _result_template(getattr(value, field.name), outputs))
                                                for field in fields)))
    if isinstance(value, tuple):
        return ("tuple", (type(value) if hasattr(value, "_fields") else tuple,
                          tuple(_result_template(item, outputs) for item in value)))
    if isinstance(value, list):
        return ("list", tuple(_result_template(item, outputs) for item in value))
    if value is None:
        return ("literal", value)
    raise ValueError("unsupported result object")


def _restore(template, outputs):
    kind, value = template
    if kind == "tensor":
        return outputs[value]
    if kind == "dataclass":
        cls, fields = value
        return cls(**{name: _restore(item, outputs) for name, item in fields})
    if kind == "tuple":
        cls, items = value
        values = tuple(_restore(item, outputs) for item in items)
        return values if cls is tuple else cls(*values)
    if kind == "list":
        return [_restore(item, outputs) for item in value]
    if kind == "dict":
        return {key: _restore(item, outputs) for key, item in value}
    return value


def bind(execution, guard_manager, frame_locals, globals_, outer_result):
    """Return a guarded runner when all lifted tensor sources are available."""
    args, outputs = execution._first_args, execution._first_outputs
    if args is None:
        return None
    indices = execution.input_indices
    sources = execution.input_sources
    if any(not isinstance(sources[index], str) for index in indices):
        return None
    managers = {}
    pending = [guard_manager.root]
    while pending:
        manager = pending.pop()
        managers[manager.get_source()] = manager
        pending.extend(manager.get_child_managers())
        if hasattr(manager, "get_key_value_managers"):
            for key_mgr, val_mgr in manager.get_key_value_managers().values():
                if key_mgr is not None:
                    pending.append(key_mgr)
                if val_mgr is not None:
                    pending.append(val_mgr)
    static = [index for index in indices if
              "._parameters[" in sources[index] or "._buffers[" in sources[index] or
              (isinstance(args[index], torch.nn.Parameter) and sources[index] in managers) or
              getattr(args[index], "_gaudirt_static_binding", False)]
    dynamic = [index for index in indices if index not in static]
    extra = sorted({value for _, arguments, _, _ in execution.records for kind, value in arguments
                    if kind == "input" and value not in indices})
    if any(not isinstance(sources[index], str) for index in extra):
        return None
    try:
        template = _result_template(outer_result, outputs)
        expression = "lambda L, G: (" + ", ".join(sources[index] for index in dynamic) + ",)"
        getter = eval(builtins.compile(expression, "<gaudirt-segment-inputs>", "eval"), {"__builtins__": {}})
        extra_expression = "lambda L, G: (" + ", ".join(sources[index] for index in extra) + ",)" if extra else None
        extra_getter = (eval(builtins.compile(extra_expression, "<gaudirt-segment-host-inputs>", "eval"),
                             {"__builtins__": {}}) if extra else None)
        current = getter(frame_locals, globals_)
        if len(current) != len(dynamic) or any(a is not args[index] for a, index in zip(current, dynamic)):
            return None
    except (ValueError, SyntaxError, KeyError, AttributeError, TypeError, IndexError):
        return None

    if any(sources[index] not in managers for index in static):
        return None
    for index in static:
        managers[sources[index]].add_id_match_guard(id(args[index]), ["GaudiRT static tensor identity"], None)
    if not guard_manager.check(frame_locals):
        return None

    static_values = {index: weakref.ref(args[index]) for index in static}
    dynamic_positions = {index: pos for pos, index in enumerate(dynamic)}
    extra_positions = {index: pos for pos, index in enumerate(extra)}
    if (any(index not in static_values and index not in dynamic_positions
            for check in execution.token_checks for index in check[:2]) or
            any(index not in static_values and index not in dynamic_positions
                for check in execution.row_checks for index in check) or
            any(index not in static_values and index not in dynamic_positions
                for index, _ in getattr(execution, "static_row_checks", ()))):
        return None
    execution.runner.bind_static([indices.index(index) for index in static], [args[index] for index in static])

    def invoke(locals_):
        values = getter(locals_, globals_)

        def tensor_at(index):
            if index not in static_values:
                return values[dynamic_positions[index]]
            value = static_values[index]()
            if value is None:
                raise RuntimeError("GaudiRT FX: static tensor expired")
            return value

        for index, weight, is_sharded in execution.token_checks:
            vocabulary = getattr(tensor_at(index), "_gaudirt_validated_vocab", None)
            if not isinstance(vocabulary, int) or vocabulary <= 0 or (
                not is_sharded and vocabulary > tensor_at(weight).shape[0]
            ):
                raise RuntimeError("GaudiRT FX: embedding token IDs must pass batch metadata validation")
        for index, dynamic_index in execution.row_checks:
            if getattr(tensor_at(index), "_gaudirt_validated_rows", None) != tensor_at(dynamic_index).shape[0]:
                raise RuntimeError("GaudiRT FX: row indices must pass batch metadata validation")
        for index, expected_rows in getattr(execution, "static_row_checks", ()):
            if getattr(tensor_at(index), "_gaudirt_validated_rows", None) != expected_rows:
                raise RuntimeError("GaudiRT FX: row indices must pass batch metadata validation")
        if execution.tracing:
            result, traces = execution.runner.run_bound_traced(values, list(range(len(execution.records))))
            extras = extra_getter(locals_, globals_) if extra_getter is not None else ()
            execution.consume_trace(traces, lambda index: extras[extra_positions[index]] if index in extra_positions
                                    else tensor_at(index))
        elif execution.profile_events is not None:
            result, execution.profile_host_ms = execution.runner.run_bound_profiled(values, execution.profile_events)
        else:
            result = execution.runner.run_bound(values)
        return _restore(template, result)

    return invoke
