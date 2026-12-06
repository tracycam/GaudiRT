"""Host-runnable CI architectural boundary guards for GaudiRT.

Enforces that core GaudiRT remains a model-agnostic hardware runtime with zero
model-specific overstepping ops (dsv4_*, mhc_*, engram_gate, standalone swiglu_oai)
registered on the PyTorch PrivateUse1 / FX lowering surface.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Model-specific symbols that must live in external engine/model extensions
# (via gaudirt.register_fx_lowering / gaudirt.register_tpc_library), never core GaudiRT.
FORBIDDEN_PATTERNS = [
    (r"\bdsv4_[a-z0-9_]+\b", "DeepSeek-V4 model-specific op"),
    (r"\bmhc_(?:pre|post|mix_stats|combine|pre_res|pre_post|mix_post|mix_comb)\b", "DeepSeek-V4 mHC op"),
    (r"\bengram_gate\b", "DeepSeek-V4 Engram op"),
    (r"(?:FxOp::|gaudirt::|\"|')swiglu_oai\b", "OpenAI-specific standalone swiglu_oai op"),
]


def test_gaudirt_core_has_no_model_specific_ops() -> None:
    violations: list[str] = []
    scan_roots = [ROOT / "python" / "gaudirt", ROOT / "src" / "bridge"]
    for scan_root in scan_roots:
        for path in sorted(scan_root.rglob("*")):
            if not path.is_file() or path.suffix not in {".py", ".cpp", ".hpp", ".h"}:
                continue
            text = path.read_text(encoding="utf-8")
            for pat, desc in FORBIDDEN_PATTERNS:
                for m in re.finditer(pat, text):
                    line_no = text.count("\n", 0, m.start()) + 1
                    violations.append(f"{path.relative_to(ROOT)}:{line_no} ({desc}: {m.group(0)})")
    assert not violations, "GaudiRT runtime boundary violations:\n" + "\n".join(violations)


def main() -> int:
    test_gaudirt_core_has_no_model_specific_ops()
    print("[PASS] GaudiRT core runtime boundary guard (zero model-specific ops)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
