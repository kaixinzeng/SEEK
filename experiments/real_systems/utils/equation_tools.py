"""Minimal equation parser used by evaluation and the subplot scripts.

This is intentionally independent of the benchmark CSV/reporting code and
therefore does not require pandas.
"""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np


def normalize_equation_expression(equation: str) -> str:
    equation = equation.strip().replace("·", "*").replace("^", "**")
    equation = re.sub(
        r"\bx\((\d+)\)", lambda match: f"x[{int(match.group(1)) - 1}]", equation
    )
    equation = re.sub(
        r"\bx(\d+)\b", lambda match: f"x[{int(match.group(1)) - 1}]", equation
    )
    equation = re.sub(
        r"\bu(\d+)\b", lambda match: f"x[{int(match.group(1))}]", equation
    )
    return equation


def parse_and_prepare_equations(path: str | Path, dimension: int) -> list[str]:
    """Read a complete ODE without guessing missing state derivatives.

    Parenthesized ``dx(i)/dt`` and ``xi_t`` are one-based; ``ui_t`` is
    zero-based. Bare ``dxi/dt`` must contain either the complete 0..d-1 or
    1..d index set so its convention can be inferred unambiguously.
    """
    if (isinstance(dimension, (bool, np.bool_))
            or not isinstance(dimension, (int, np.integer)) or dimension < 1):
        raise ValueError("dimension must be a positive integer")
    path = Path(path)
    content = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    header_pattern = re.compile(
        r"^[ \t]*(?:dx\((?P<parenthesized>\d+)\)/dt"
        r"|dx(?P<bare>\d+)/dt|x(?P<x>\d+)_t|u(?P<u>\d+)_t)[ \t]*=[ \t]*",
        flags=re.MULTILINE,
    )
    headers = list(header_pattern.finditer(content))
    if not headers:
        raise ValueError(f"No supported ODE equations found in {path}")
    entries: list[tuple[str, int, str]] = []
    for number, header in enumerate(headers):
        style = next(name for name in ("parenthesized", "bare", "x", "u")
                     if header.group(name) is not None)
        end = headers[number + 1].start() if number + 1 < len(headers) else len(content)
        entries.append((style, int(header.group(style)), content[header.end():end].strip()))

    bare_indices = [index for style, index, _ in entries if style == "bare"]
    bare_offset = 0
    if bare_indices:
        if len(bare_indices) != len(entries):
            raise ValueError(f"Cannot mix bare dxi/dt with other ODE numbering styles in {path}")
        if len(set(bare_indices)) != len(bare_indices):
            raise ValueError(f"Duplicate bare ODE indices in {path}: {bare_indices}")
        if set(bare_indices) == set(range(dimension)):
            bare_offset = 0
        elif set(bare_indices) == set(range(1, dimension + 1)):
            bare_offset = 1
        else:
            raise ValueError(
                f"Bare dxi/dt indices in {path} must form a complete 0..{dimension-1} "
                f"or 1..{dimension} set; found {bare_indices}"
            )

    equations: dict[int, str] = {}
    for style, raw_index, equation in entries:
        offset = bare_offset if style == "bare" else 0 if style == "u" else 1
        variable_index = raw_index - offset
        if not 0 <= variable_index < dimension:
            raise ValueError(f"ODE index {raw_index} ({style}) out of range in {path}")
        if variable_index in equations:
            raise ValueError(f"Duplicate equation for state dimension {variable_index+1} in {path}")
        if not equation:
            raise ValueError(f"Empty right-hand side for state dimension {variable_index+1} in {path}")
        equations[variable_index] = normalize_equation_expression(equation)
    missing = [index + 1 for index in range(dimension) if index not in equations]
    if missing:
        raise ValueError(f"Missing dimensions {missing} in {path}; write zero derivatives explicitly")
    return [equations[index] for index in range(dimension)]


def create_learned_model(equations: list[str]):
    def logabs(value):
        return np.log(np.sqrt(value * value + 1e-8) + 1e-4)

    def sqrtabs(value):
        return np.sqrt(np.sqrt(value * value + 1e-8) + 1e-8)

    safe_namespace = {
        "np": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "tanh": np.tanh,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "logabs": logabs,
        "sqrtabs": sqrtabs,
        "abs": np.abs,
        "Abs": np.abs,
        "power": np.power,
        "pi": np.pi,
    }

    def model(time, state):
        derivative = np.zeros(len(equations), dtype=float)
        local_namespace = {"t": time, "x": state}
        for index, equation in enumerate(equations):
            try:
                value = eval(
                    equation,
                    {"__builtins__": {}},
                    {**safe_namespace, **local_namespace},
                )
                derivative[index] = float(value) if np.isfinite(value) else np.nan
            except Exception:
                derivative[index] = np.nan
        return derivative

    return model
