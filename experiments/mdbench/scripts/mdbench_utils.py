"""Utilities shared by the MDBench analysis and figure scripts.

The checked-in CSV and equation registry are the default inputs. The historical
ZIP is supported only when explicitly supplied.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp


METHOD_LABELS = {
    "sindy": "SINDy",
    "esindy": "ESINDy",
    "pysr": "PySR",
    "operon": "Operon",
    "eql": "EQL",
    "odeformer": "ODEFormer",
    "e2e": "End2end",
    "dso": "uDSR",
    "SEEK": "SEEK",
}

SNR_ORDER = ["Clean", "40", "30", "20", "10"]


def default_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_source_root() -> Path:
    """Return the supplied material directory next to the paper folder."""
    return default_project_root().parent


def default_combined_csv() -> Path:
    return default_project_root() / "results" / "mdbench_combined.csv"


def default_registry() -> Path:
    return default_project_root() / "scripts" / "strogatz_ode.py"


def default_mdbench_zip(source_root: Path | None = None) -> Path:
    root = default_source_root() if source_root is None else Path(source_root)
    return root / "mdbench" / "mdbench.zip"


def read_zip_text(zip_path: Path, member: str) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        return zf.read(member).decode("utf-8")


def load_combined(source_path: Path | None = None) -> pd.DataFrame:
    """Load the checked-in combined CSV, with the historical ZIP as fallback."""
    source = default_combined_csv() if source_path is None else Path(source_path)
    if source.suffix.lower() == ".zip":
        text = read_zip_text(source, "result-fresh/combined.csv")
        frame = pd.read_csv(io.StringIO(text))
    else:
        frame = pd.read_csv(source)
    frame["snr"] = frame["snr"].astype(str)
    frame["method_label"] = frame["method"].map(METHOD_LABELS).fillna(frame["method"])
    return frame


def load_jsonl(zip_path: Path, member: str) -> list[dict]:
    return [json.loads(line) for line in read_zip_text(zip_path, member).splitlines() if line.strip()]


def load_ground_truth(source_path: Path | None = None) -> list[dict]:
    """Load the local equation registry, with the historical ZIP as fallback."""
    source_file = default_registry() if source_path is None else Path(source_path)
    if source_file.suffix.lower() == ".zip":
        source = read_zip_text(source_file, "scripts/strogatz_ode.py")
    else:
        source = source_file.read_text(encoding="utf-8")
    namespace: dict = {}
    exec(compile(source, "strogatz_ode.py", "exec"), {"__builtins__": {}}, namespace)
    return namespace["equations"]


def dataset_slug(name: str) -> str:
    return name.lower().replace(" ", "-")


def clean_dataset_name(name: str) -> str:
    return re.sub(r"_snr_(40|30|20|10)$", "", name)


def ground_truth_expressions(record: dict) -> list[sp.Expr]:
    dim = int(record["dim"])
    vars_ = sp.symbols(f"x_0:{dim}")
    constants = sp.symbols(f"c_0:{len(record['consts'][0])}")
    local = {str(x): x for x in vars_}
    local.update({str(c): c for c in constants})
    local.update({"exp": sp.exp, "log": sp.log, "sin": sp.sin, "cos": sp.cos,
                  "tanh": sp.tanh, "sqrt": sp.sqrt, "pi": sp.pi})
    substitutions = dict(zip(constants, record["consts"][0]))
    return [
        sp.sympify(part.replace("^", "**"), locals=local).subs(substitutions)
        for part in record["eq"].split("|")
    ]


def _logabs(x):
    return sp.log(sp.Abs(x))


def _sqrtabs(x):
    return sp.sqrt(sp.Abs(x))


def parse_discovered_equations(text: str, dim: int) -> list[sp.Expr]:
    vars_ = sp.symbols(f"x_0:{dim}")
    local = {f"u{i}": vars_[i] for i in range(dim)}
    local.update({f"x_{i}": vars_[i] for i in range(dim)})
    local.update({"exp": sp.exp, "log": sp.log, "logabs": _logabs,
                  "sqrtabs": _sqrtabs, "sqrt": sp.sqrt, "sin": sp.sin,
                  "cos": sp.cos, "tanh": sp.tanh, "abs": sp.Abs,
                  "Abs": sp.Abs, "pi": sp.pi})
    # MDBench methods use either `` | `` or one equation per line.
    parts = [p.strip() for p in re.split(r"\s*\|\s*|\r?\n+", text) if p.strip()]
    parsed: list[sp.Expr] = []
    for part in parts:
        rhs = part.split("=", 1)[1] if "=" in part else part
        parsed.append(sp.sympify(rhs.replace("^", "**"), locals=local))
    if len(parsed) != dim:
        raise ValueError(f"Expected {dim} equations, found {len(parsed)}: {text}")
    return parsed


def _polynomial_terms(expr: sp.Expr, vars_: tuple[sp.Symbol, ...]) -> dict[tuple[int, ...], float] | None:
    try:
        poly = sp.Poly(sp.expand(expr), *vars_)
    except sp.PolynomialError:
        return None
    out: dict[tuple[int, ...], float] = {}
    for powers, coeff in poly.terms():
        if not coeff.is_number:
            return None
        out[tuple(int(p) for p in powers)] = float(coeff)
    return out


def polynomial_recovery(
    truth: list[sp.Expr],
    pred: list[sp.Expr],
    coefficient_tolerance: float = 0.05,
    zero_tolerance: float = 1e-8,
) -> tuple[bool, float | None, str]:
    """Strict support match and coefficient comparison for polynomial systems."""
    vars_ = tuple(sorted(set().union(*(e.free_symbols for e in truth + pred)), key=str))
    worst = 0.0
    for eq_idx, (gt, fit) in enumerate(zip(truth, pred)):
        gt_terms = _polynomial_terms(gt, vars_)
        fit_terms = _polynomial_terms(fit, vars_)
        if gt_terms is None or fit_terms is None:
            return False, None, "non-polynomial"
        gt_terms = {k: v for k, v in gt_terms.items() if abs(v) > zero_tolerance}
        fit_terms = {k: v for k, v in fit_terms.items() if abs(v) > zero_tolerance}
        if set(gt_terms) != set(fit_terms):
            return False, None, f"equation {eq_idx + 1}: term support differs"
        for key, expected in gt_terms.items():
            observed = fit_terms[key]
            rel = abs(observed - expected) / max(abs(expected), zero_tolerance)
            worst = max(worst, rel)
            if rel > coefficient_tolerance:
                return False, worst, f"equation {eq_idx + 1}: coefficient error {rel:.3g}"
    return True, worst, "all terms and coefficients match"


def numerical_equivalence_score(
    truth: list[sp.Expr],
    pred: list[sp.Expr],
    seed: int = 20260924,
    n_samples: int = 4096,
) -> float:
    """Robust normalized function discrepancy used only for non-polynomial review.

    This is not used to award an automatic check mark; it prioritizes cases for
    manual algebraic review when a strict term-by-term polynomial comparison is
    unavailable.
    """
    vars_ = tuple(sorted(set().union(*(e.free_symbols for e in truth + pred)), key=str))
    if not vars_:
        vars_ = (sp.Symbol("x_0"),)
    rng = np.random.default_rng(seed)
    samples = rng.uniform(-2.0, 2.0, size=(n_samples, len(vars_)))
    errors = []
    for gt, fit in zip(truth, pred):
        gt_fn = sp.lambdify(vars_, gt, modules="numpy")
        fit_fn = sp.lambdify(vars_, fit, modules="numpy")
        with np.errstate(all="ignore"):
            y_true = np.asarray(gt_fn(*samples.T), dtype=float)
            y_fit = np.asarray(fit_fn(*samples.T), dtype=float)
        y_true = np.broadcast_to(y_true, (n_samples,))
        y_fit = np.broadcast_to(y_fit, (n_samples,))
        valid = np.isfinite(y_true) & np.isfinite(y_fit)
        if valid.sum() < n_samples // 4:
            return float("inf")
        scale = np.sqrt(np.mean(np.square(y_true[valid]))) + 1e-12
        errors.append(np.sqrt(np.mean(np.square(y_fit[valid] - y_true[valid]))) / scale)
    return float(max(errors))
