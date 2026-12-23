"""No float literal may live in a .py file under src/ (same rule as NWEBasisModel).

0.0, 1.0 and -1.0 stay allowed: identity and sign, not assumptions. Anything
calibrated - a confidence level, a boil-off rate, a conversion factor - goes
in config/ where it is reviewed.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SOURCE_DIR = Path(__file__).resolve().parents[1] / "src" / "varengine"
ALLOWED = {0.0, 1.0, -1.0, 2.0}   # 2.0 only as the central-difference denominator


@pytest.mark.parametrize("path", sorted(SOURCE_DIR.rglob("*.py")), ids=lambda p: p.name)
def test_no_float_literals(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders = [(n.lineno, n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Constant) and isinstance(n.value, float)
                 and not isinstance(n.value, bool) and n.value not in ALLOWED]
    assert not offenders, f"{path.name} carries float literals {offenders}; move them to config/"
