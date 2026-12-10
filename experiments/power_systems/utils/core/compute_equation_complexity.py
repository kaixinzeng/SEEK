import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0,str(_Path(__file__).resolve().parent))
from equation_tools import parse_and_prepare_equations as _strict_parse
#!/usr/bin/env python3
"""Calculate equation complexity with MDBench's SymPy node-count definition."""


import argparse
import json
import re
from pathlib import Path
from typing import Any

import sympy as sp


STATE_CALL_PATTERN = re.compile(r"(?<![A-Za-z0-9_])x\(\s*(\d+)\s*\)")


def normalize_rhs(rhs: str) -> str:
    """Normalize repository equation-file syntax before SymPy parsing."""
    normalized = rhs.strip().rstrip(";")
    normalized = normalized.replace("·", "*").replace("−", "-")
    normalized = normalized.replace("^", "**")
    normalized = re.sub(r"\b(?:np|numpy|math)\.", "", normalized)
    return STATE_CALL_PATTERN.sub(r"x\1", normalized)


def mdbench_complexity(expression: sp.Expr) -> int:
    """MDBench complexity: number of nodes in SymPy preorder traversal."""
    return sum(1 for _ in sp.preorder_traversal(expression))


def read_equations(path: Path) -> list[tuple[str, str, sp.Expr]]:
    """Read one ``lhs = rhs`` ODE equation per non-empty, non-comment line."""
    if not path.is_file():
        raise FileNotFoundError(f"Equation file not found: {path}")

    equations: list[tuple[str, str, sp.Expr]] = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if "=" not in stripped:
            raise ValueError(
                f"{path}:{line_number} must use the format 'left_hand_side = right_hand_side'."
            )
        lhs, rhs = stripped.split("=", maxsplit=1)
        normalized_rhs = normalize_rhs(rhs)
        if not lhs.strip() or not normalized_rhs:
            raise ValueError(f"{path}:{line_number} has an empty equation side.")
        try:
            expression = sp.sympify(normalized_rhs)
        except (sp.SympifyError, SyntaxError, TypeError, ValueError) as error:
            raise ValueError(
                f"Could not parse the right-hand side at {path}:{line_number}: "
                f"{rhs.strip()!r}"
            ) from error
        equations.append((lhs.strip(), rhs.strip(), expression))

    if not equations:
        raise ValueError(f"No equations were found in {path}.")
    _strict_parse(path, len(equations))
    return equations


def build_summary(path: Path) -> dict[str, Any]:
    equations = read_equations(path)
    per_equation = [
        {
            "left_hand_side": lhs,
            "right_hand_side": rhs,
            "complexity": mdbench_complexity(expression),
        }
        for lhs, rhs, expression in equations
    ]
    return {
        "source_equations": str(path),
        "complexity_definition": (
            "MDBench complexity: total SymPy preorder-traversal node count "
            "across all right-hand-side equations."
        ),
        "n_equations": len(per_equation),
        "per_equation": per_equation,
        "total_complexity": sum(item["complexity"] for item in per_equation),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate MDBench complexity from a saved ODE equation file."
    )
    parser.add_argument(
        "--equations",
        type=Path,
        required=True,
        help="Input equation file with one 'left_hand_side = right_hand_side' equation per line.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path. Defaults to equation_complexity.json beside --equations.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = args.equations.resolve()
    output_path = (
        args.output.resolve()
        if args.output is not None
        else source_path.parent / "equation_complexity.json"
    )
    summary = build_summary(source_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )

    for item in summary["per_equation"]:
        print(f"[complexity] {item['left_hand_side']}: {item['complexity']}")
    print(f"[complexity] total: {summary['total_complexity']}")
    print(f"[done] results written to {output_path}")


if __name__ == "__main__":
    main()
