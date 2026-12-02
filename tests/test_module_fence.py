"""Host-only unit tests for GaudiRT native hardware module fence (no hardware required)."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

_FENCE_PATH = Path(__file__).resolve().parent.parent / "python" / "gaudirt" / "_module_fence.py"
_SPEC = importlib.util.spec_from_file_location("gaudirt_module_fence", _FENCE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_FENCE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_FENCE)

_parse_allowed_modules = _FENCE._parse_allowed_modules
_assert_allowed_visible_modules = _FENCE._assert_allowed_visible_modules
_resolve_fenced_module_id = _FENCE._resolve_fenced_module_id


class ModuleFenceTests(unittest.TestCase):
    def test_unrestricted_when_unset_or_blank(self):
        self.assertIsNone(_parse_allowed_modules({}))
        self.assertIsNone(_parse_allowed_modules({"AIHUB_ALLOWED_MODULES": "  ", "GAUDIRT_ALLOWED_MODULES": ""}))
        self.assertIsNone(_assert_allowed_visible_modules({"HABANA_VISIBLE_MODULES": "0,1"}))
        self.assertEqual(_resolve_fenced_module_id(3, {}), 3)
        self.assertIsNone(_resolve_fenced_module_id(None, {"HABANA_VISIBLE_MODULES": "2,3"}))

    def test_parse_aihub_and_gaudirt_intersection(self):
        self.assertEqual(_parse_allowed_modules({"AIHUB_ALLOWED_MODULES": "7"}), frozenset({7}))
        self.assertEqual(_parse_allowed_modules({"GAUDIRT_ALLOWED_MODULES": " 0, 2 , 5 "}), frozenset({0, 2, 5}))
        self.assertEqual(
            _parse_allowed_modules({"AIHUB_ALLOWED_MODULES": "0,1,2,3", "GAUDIRT_ALLOWED_MODULES": "2,3,4"}),
            frozenset({2, 3}),
        )
        # Disjoint fences yield empty allowed set and reject all access.
        self.assertEqual(
            _parse_allowed_modules({"AIHUB_ALLOWED_MODULES": "0,1", "GAUDIRT_ALLOWED_MODULES": "6,7"}),
            frozenset(),
        )
        with self.assertRaises(PermissionError):
            _assert_allowed_visible_modules({
                "AIHUB_ALLOWED_MODULES": "0,1",
                "GAUDIRT_ALLOWED_MODULES": "6,7",
                "HABANA_VISIBLE_MODULES": "0",
            })

    def test_malformed_specs_fail_fast(self):
        for bad in ("abc", "-1", "8", "0,,1", "0,", ",1"):
            with self.assertRaises(ValueError):
                _parse_allowed_modules({"AIHUB_ALLOWED_MODULES": bad})
            with self.assertRaises(ValueError):
                _parse_allowed_modules({"GAUDIRT_ALLOWED_MODULES": bad})
        for bad_id in (True, False, -1, 8, "7"):
            with self.assertRaises(ValueError):
                _resolve_fenced_module_id(bad_id, {"AIHUB_ALLOWED_MODULES": "7"})

    def test_visible_modules_and_module_id_enforcement(self):
        env_ok = {"AIHUB_ALLOWED_MODULES": "4,5,6,7", "HABANA_VISIBLE_MODULES": "4,5"}
        self.assertEqual(_assert_allowed_visible_modules(env_ok, require_explicit_visible=True), frozenset({4, 5, 6, 7}))
        self.assertIsNone(_resolve_fenced_module_id(None, env_ok))
        self.assertEqual(_resolve_fenced_module_id(7, env_ok), 7)

        # Explicit module_id outside allowed set raises PermissionError.
        with self.assertRaises(PermissionError):
            _resolve_fenced_module_id(0, env_ok)

        # HABANA_VISIBLE_MODULES containing any disallowed module raises PermissionError.
        with self.assertRaises(PermissionError):
            _assert_allowed_visible_modules({"AIHUB_ALLOWED_MODULES": "7", "HABANA_VISIBLE_MODULES": "0,7"})
        with self.assertRaises(PermissionError):
            _assert_allowed_visible_modules({"GAUDIRT_ALLOWED_MODULES": "2,3", "HABANA_VISIBLE_MODULES": "1"})

        # GAUDIRT_MODULE_ID outside allowed set raises PermissionError.
        with self.assertRaises(PermissionError):
            _assert_allowed_visible_modules({"AIHUB_ALLOWED_MODULES": "7", "GAUDIRT_MODULE_ID": "0"})

    def test_unset_visible_defaults_to_module_zero_guarded(self):
        # When HABANA_VISIBLE_MODULES is unset and 0 is disallowed:
        # - import-time check passes so explicit initialize(7) can still succeed
        # - initialize_current_device / configure_default_runtime (require_explicit_visible=True) fails
        # - initialize(None) with GAUDIRT_MODULE_ID=7 resolves to 7
        # - initialize(None) without GAUDIRT_MODULE_ID fails because implicit default is module 0
        env_no_vis = {"AIHUB_ALLOWED_MODULES": "7"}
        self.assertEqual(_assert_allowed_visible_modules(env_no_vis), frozenset({7}))
        self.assertEqual(_resolve_fenced_module_id(7, env_no_vis), 7)
        with self.assertRaises(PermissionError):
            _resolve_fenced_module_id(0, env_no_vis)
        with self.assertRaises(PermissionError):
            _assert_allowed_visible_modules(env_no_vis, require_explicit_visible=True)
        with self.assertRaises(PermissionError):
            _resolve_fenced_module_id(None, env_no_vis)

        env_with_mod = {"AIHUB_ALLOWED_MODULES": "7", "GAUDIRT_MODULE_ID": "7"}
        self.assertEqual(_resolve_fenced_module_id(None, env_with_mod), 7)
        with self.assertRaises(PermissionError):
            _assert_allowed_visible_modules(env_with_mod, require_explicit_visible=True)

        # When 0 IS allowed, unset HABANA_VISIBLE_MODULES is permitted.
        env_zero_ok = {"AIHUB_ALLOWED_MODULES": "0,1"}
        self.assertEqual(_assert_allowed_visible_modules(env_zero_ok, require_explicit_visible=True), frozenset({0, 1}))
        self.assertIsNone(_resolve_fenced_module_id(None, env_zero_ok))

    def test_init_py_wires_fence_at_import_and_init_entrypoints(self):
        init_src = (_FENCE_PATH.parent / "__init__.py").read_text(encoding="utf-8")
        self.assertIn("_assert_allowed_visible_modules()", init_src)
        self.assertIn("_assert_allowed_visible_modules(require_explicit_visible=True)", init_src)
        self.assertIn("_resolve_fenced_module_id(module_id)", init_src)


if __name__ == "__main__":
    unittest.main()
