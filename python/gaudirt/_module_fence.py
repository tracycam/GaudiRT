"""Native hardware module fence for GaudiRT (AIHUB_ALLOWED_MODULES / GAUDIRT_ALLOWED_MODULES)."""

from __future__ import annotations

import os
from collections.abc import Mapping

_ALLOWED_ENV_KEYS = ("AIHUB_ALLOWED_MODULES", "GAUDIRT_ALLOWED_MODULES")


def _parse_single_module(raw: str, env_name: str) -> int:
    token = raw.strip()
    if not token or not token.isdigit():
        raise ValueError(f"GaudiRT: invalid module ID {raw!r} in {env_name}")
    value = int(token)
    if value < 0 or value > 7:
        raise ValueError(f"GaudiRT: module ID {value} in {env_name} is outside 0..7")
    return value


def _parse_module_list(raw: str, env_name: str) -> list[int]:
    modules: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"GaudiRT: malformed module list {raw!r} in {env_name}")
        modules.append(_parse_single_module(token, env_name))
    if not modules:
        raise ValueError(f"GaudiRT: empty module list in {env_name}")
    return modules


def _parse_allowed_modules(env: Mapping[str, str] | None = None) -> frozenset[int] | None:
    """Return the effective allowed module ID set, or None when no fence is configured."""
    target = os.environ if env is None else env
    allowed: frozenset[int] | None = None
    for key in _ALLOWED_ENV_KEYS:
        raw = target.get(key)
        if raw is None or not raw.strip():
            continue
        parsed = frozenset(_parse_module_list(raw, key))
        allowed = parsed if allowed is None else (allowed & parsed)
    return allowed


def _assert_allowed_visible_modules(
    env: Mapping[str, str] | None = None,
    *,
    require_explicit_visible: bool = False,
) -> frozenset[int] | None:
    """Enforce allowed module fence against HABANA_VISIBLE_MODULES and GAUDIRT_MODULE_ID."""
    target = os.environ if env is None else env
    allowed = _parse_allowed_modules(target)
    if allowed is None:
        return None
    if not allowed:
        raise PermissionError(
            "GaudiRT: effective allowed module set is empty "
            "(conflicting AIHUB_ALLOWED_MODULES / GAUDIRT_ALLOWED_MODULES)"
        )
    allowed_str = ",".join(str(m) for m in sorted(allowed))

    raw_mod = target.get("GAUDIRT_MODULE_ID")
    if raw_mod is not None and raw_mod.strip():
        mod = _parse_single_module(raw_mod, "GAUDIRT_MODULE_ID")
        if mod not in allowed:
            raise PermissionError(
                f"GaudiRT: GAUDIRT_MODULE_ID={mod} is outside allowed modules {{{allowed_str}}}"
            )

    raw_visible = target.get("HABANA_VISIBLE_MODULES")
    if raw_visible is not None and raw_visible.strip():
        visible = _parse_module_list(raw_visible, "HABANA_VISIBLE_MODULES")
        disallowed = [m for m in visible if m not in allowed]
        if disallowed:
            raise PermissionError(
                f"GaudiRT: HABANA_VISIBLE_MODULES={raw_visible.strip()!r} includes disallowed "
                f"module(s) {disallowed} outside allowed modules {{{allowed_str}}}"
            )
    elif require_explicit_visible and 0 not in allowed:
        raise PermissionError(
            "GaudiRT: HABANA_VISIBLE_MODULES is unset (defaults to module 0), "
            f"which is outside allowed modules {{{allowed_str}}}"
        )

    return allowed


def _resolve_fenced_module_id(
    module_id: int | None = None,
    env: Mapping[str, str] | None = None,
) -> int | None:
    """Validate explicit or env-selected module_id against the active module fence."""
    target = os.environ if env is None else env
    allowed = _assert_allowed_visible_modules(target, require_explicit_visible=False)

    if module_id is not None:
        if isinstance(module_id, bool) or not isinstance(module_id, int) or module_id < 0 or module_id > 7:
            raise ValueError(f"GaudiRT: invalid module_id {module_id!r} (expected int in 0..7)")
        if allowed is not None and module_id not in allowed:
            allowed_str = ",".join(str(m) for m in sorted(allowed))
            raise PermissionError(
                f"GaudiRT: module_id={module_id} is outside allowed modules {{{allowed_str}}}"
            )
        return module_id

    raw_visible = target.get("HABANA_VISIBLE_MODULES")
    raw_mod = target.get("GAUDIRT_MODULE_ID")
    if raw_visible is None or not raw_visible.strip():
        if raw_mod is not None and raw_mod.strip():
            return _parse_single_module(raw_mod, "GAUDIRT_MODULE_ID")
        if allowed is not None and 0 not in allowed:
            allowed_str = ",".join(str(m) for m in sorted(allowed))
            raise PermissionError(
                "GaudiRT: HABANA_VISIBLE_MODULES is unset (defaults to module 0), "
                f"which is outside allowed modules {{{allowed_str}}}"
            )
    return None
