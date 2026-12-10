"""Expression-tree complexity used by paper evaluation and the subplot builder."""

from __future__ import annotations

from pathlib import Path
import re

import sympy as sp


STATE_CALL_PATTERN = re.compile(r"(?<![A-Za-z0-9_])x\(\s*(\d+)\s*\)")


def normalize_rhs(rhs: str) -> str:
    normalized = rhs.strip().rstrip(";")
    normalized = normalized.replace("·", "*").replace("−", "-").replace("^", "**")
    normalized = re.sub(r"\b(?:np|numpy|math)\.", "", normalized)
    return STATE_CALL_PATTERN.sub(r"x\1", normalized)


def total_complexity(path: str | Path) -> int:
    total = 0
    found = False
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ValueError(f"{path}:{line_number} is not an equation")
        _, rhs = stripped.split("=", maxsplit=1)
        expression = sp.sympify(normalize_rhs(rhs))
        total += sum(1 for _ in sp.preorder_traversal(expression))
        found = True
    if not found:
        raise ValueError(f"No equations found in {path}")
    return total
