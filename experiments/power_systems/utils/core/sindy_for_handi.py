#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pysindy as ps
import sympy as sp
from findiff import Diff
from pysindy.feature_library import CustomLibrary, PolynomialLibrary


DEFAULT_THRESHOLDS = tuple(float(value) for value in np.logspace(-5, -1, 10))
MDBENCH_ALPHAS = (1e-5, 1e-4)
ALLOWED_LIBRARY_CANDIDATES = (
    ("polynomial",),
    ("polynomial", "sin", "cos"),
)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    """Seed process-wide RNGs for reproducible SINDy runs."""
    random.seed(seed)
    np.random.seed(seed)


def library_label(library_terms: Sequence[str]) -> str:
    if tuple(library_terms) == ("polynomial",):
        return "polynomial"
    if tuple(library_terms) == ("polynomial", "sin", "cos"):
        return "polynomial_sin_cos"
    return "_".join(library_terms)


def sin_feature(x: np.ndarray) -> np.ndarray:
    return np.sin(x)


def cos_feature(x: np.ndarray) -> np.ndarray:
    return np.cos(x)


def build_function_library(
    polyorder: int, library_terms: Sequence[str], include_bias: bool
):
    """Use the same cross-polynomial/operator candidates as WSINDy."""
    normalized_terms = tuple(library_terms)
    if normalized_terms not in ALLOWED_LIBRARY_CANDIDATES:
        raise ValueError(
            "Only polynomial and polynomial,sin,cos library candidates are supported."
        )

    polynomial = PolynomialLibrary(degree=polyorder, include_bias=include_bias)
    if normalized_terms == ("polynomial",):
        return polynomial

    trigonometric = CustomLibrary(
        library_functions=[sin_feature, cos_feature],
        function_names=[
            lambda name: f"sin({name})",
            lambda name: f"cos({name})",
        ],
        include_bias=False,
    )
    return polynomial + trigonometric


def normalize_feature_name(name: str) -> str:
    """Convert PySINDy feature names to x(1)-style comparison equations."""
    name = str(name).strip()
    if not name or name == "1":
        return "1"

    def normalize_variable(token: str) -> str:
        token = token.strip()
        if token.startswith("x(") and token.endswith(")"):
            return token
        if token.startswith("x") and token[1:].isdigit():
            return f"x({int(token[1:]) + 1})"
        return token

    terms: list[str] = []
    for token in name.replace("*", " ").split():
        token = token.strip()
        if not token:
            continue
        if token.startswith("sin(") and token.endswith(")"):
            terms.append(f"sin({normalize_variable(token[4:-1])})")
        elif token.startswith("cos(") and token.endswith(")"):
            terms.append(f"cos({normalize_variable(token[4:-1])})")
        elif token.startswith("x") and "^" in token:
            base, exponent = token.split("^", maxsplit=1)
            terms.extend([normalize_variable(base)] * int(exponent))
        else:
            terms.append(normalize_variable(token))
    return "*".join(terms) if terms else "1"


def coefficient_matrix_and_names(model: ps.SINDy, state_dim: int) -> tuple[np.ndarray, list[str]]:
    raw_coefficients = np.asarray(model.coefficients(), dtype=float)
    raw_names = model.get_feature_names()
    names = [normalize_feature_name(name) for name in raw_names]
    n_terms = len(names)
    expected_shape = (state_dim, n_terms)
    if raw_coefficients.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected coefficient shape {raw_coefficients.shape}; "
            f"expected PySINDy shape {expected_shape}."
        )

    return raw_coefficients.T, names


def format_equations(
    coefficients: np.ndarray,
    names: Sequence[str],
    coefficient_tolerance: float,
    coefficient_format: str,
) -> list[str]:
    lines: list[str] = []
    for output_index in range(coefficients.shape[1]):
        terms: list[str] = []
        for coefficient, name in zip(coefficients[:, output_index], names):
            if abs(coefficient) > coefficient_tolerance:
                terms.append(f"{coefficient:{coefficient_format}}*{name}")
        rhs = " ".join(terms) if terms else "0"
        lines.append(f"dx({output_index + 1})/dt = {rhs}")
    return lines


def feature_to_sympy_name(name: str) -> str:
    return re.sub(r"x\((\d+)\)", r"x\1", name)


def model_complexity(
    coefficients: np.ndarray, names: Sequence[str], coefficient_tolerance: float
) -> int:
    """Use MDBench's total SymPy preorder-node complexity definition."""
    complexity = 0
    for output_index in range(coefficients.shape[1]):
        active_terms = [
            f"{coefficient}*{feature_to_sympy_name(name)}"
            for coefficient, name in zip(coefficients[:, output_index], names)
            if abs(coefficient) > coefficient_tolerance
        ]
        expression = sp.sympify(" + ".join(active_terms)) if active_terms else sp.Integer(0)
        complexity += sum(1 for _ in sp.preorder_traversal(expression))
    return complexity


@dataclass(frozen=True)
class TrajectorySplit:
    train_trajectories: list[np.ndarray]
    train_derivatives: list[np.ndarray]
    validation_trajectories: list[np.ndarray]
    validation_derivatives: list[np.ndarray]
    full_derivatives: list[np.ndarray]
    train_indices: list[int]
    validation_indices: list[int]

    def summary(self) -> dict[str, int | list[int] | str]:
        return {
            "protocol": "random_trajectory_level",
            "n_trajectories": len(self.full_derivatives),
            "n_train_trajectories": len(self.train_trajectories),
            "n_validation_trajectories": len(self.validation_trajectories),
            "train_indices": self.train_indices,
            "validation_indices": self.validation_indices,
        }


def split_train_validation(
    trajectories: Sequence[np.ndarray], dt: float, validation_ratio: float, seed: int
) -> TrajectorySplit:
    if not trajectories:
        raise ValueError("At least one trajectory is required.")
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("--validation-ratio must lie strictly between zero and one.")

    derivative_operator = Diff(0, dt)
    full_derivatives = [np.asarray(derivative_operator(trajectory)) for trajectory in trajectories]

    # Keep this protocol aligned with WSINDy: shuffle trajectory indices with
    # RandomState(seed), then reserve the leading validation-ratio fraction.
    rng = np.random.RandomState(seed)
    indices = np.arange(len(trajectories))
    rng.shuffle(indices)
    n_validation = max(1, int(len(indices) * validation_ratio))
    validation_indices = indices[:n_validation].tolist()
    train_indices = indices[n_validation:].tolist()
    if not train_indices:
        train_indices = validation_indices.copy()

    return TrajectorySplit(
        train_trajectories=[trajectories[index] for index in train_indices],
        train_derivatives=[full_derivatives[index] for index in train_indices],
        validation_trajectories=[trajectories[index] for index in validation_indices],
        validation_derivatives=[full_derivatives[index] for index in validation_indices],
        full_derivatives=full_derivatives,
        train_indices=train_indices,
        validation_indices=validation_indices,
    )


def fit_sindy(
    trajectories: Sequence[np.ndarray],
    derivatives: Sequence[np.ndarray],
    dt: float,
    polyorder: int,
    library_terms: Sequence[str],
    threshold: float,
    alpha: float,
    max_iter: int,
    include_bias: bool,
) -> tuple[ps.SINDy, np.ndarray, list[str]]:
    if not trajectories or len(trajectories) != len(derivatives):
        raise ValueError("State and derivative trajectory lists must be non-empty and aligned.")
    n_time = trajectories[0].shape[0]
    if n_time < 2:
        raise ValueError("SINDy fitting needs at least two time points per trajectory.")
    if any(trajectory.shape != derivative.shape for trajectory, derivative in zip(trajectories, derivatives)):
        raise ValueError("Every derivative trajectory must match its state trajectory shape.")
    if any(trajectory.shape[0] != n_time for trajectory in trajectories):
        raise ValueError("All fitting trajectories must have the same number of time points.")

    model = ps.SINDy(
        feature_library=build_function_library(polyorder, library_terms, include_bias),
        optimizer=ps.STLSQ(threshold=threshold, alpha=alpha, max_iter=max_iter),
    )
    time_grid = np.arange(n_time, dtype=float) * dt
    model.fit(list(trajectories), x_dot=list(derivatives), t=time_grid)
    coefficients, names = coefficient_matrix_and_names(model, trajectories[0].shape[1])
    return model, coefficients, names


def rollout_substeps(observation_dt: float, rollout_dt: float) -> int:
    """Return the number of fixed RK4 steps between observations."""
    if observation_dt <= 0 or rollout_dt <= 0:
        raise ValueError("observation_dt and rollout_dt must be positive.")
    substeps = int(round(observation_dt / rollout_dt))
    if substeps < 1 or not np.isclose(
        substeps * rollout_dt, observation_dt, rtol=1e-9, atol=1e-12
    ):
        raise ValueError(
            "observation_dt must be an integer multiple of rollout_dt; "
            f"got observation_dt={observation_dt}, rollout_dt={rollout_dt}."
        )
    return substeps


def evaluate_basis(state: np.ndarray, names: Sequence[str]) -> np.ndarray:
    """Evaluate the fitted autonomous feature library at one state."""
    values = np.ones(len(names), dtype=float)
    for feature_index, raw_name in enumerate(names):
        name = raw_name.strip()
        if not name or name == "1":
            continue
        value = 1.0
        for factor in name.split("*"):
            factor = factor.strip()
            if factor.startswith("x(") and factor.endswith(")"):
                state_index = int(factor[2:-1]) - 1
                value *= state[state_index]
            elif factor.startswith("sin(x(") and factor.endswith("))"):
                state_index = int(factor[6:-2]) - 1
                value *= np.sin(state[state_index])
            elif factor.startswith("cos(x(") and factor.endswith("))"):
                state_index = int(factor[6:-2]) - 1
                value *= np.cos(state[state_index])
            else:
                raise ValueError(f"Unsupported basis term: {factor}")
        values[feature_index] = value
    return values


def evaluate_rhs(
    state: np.ndarray, names: Sequence[str], coefficients: np.ndarray
) -> np.ndarray:
    return evaluate_basis(state, names) @ coefficients


def rk4_step(
    state: np.ndarray,
    step_size: float,
    names: Sequence[str],
    coefficients: np.ndarray,
) -> np.ndarray:
    """Advance the discovered autonomous system by one classical RK4 step."""
    k1 = evaluate_rhs(state, names, coefficients)
    k2 = evaluate_rhs(state + 0.5 * step_size * k1, names, coefficients)
    k3 = evaluate_rhs(state + 0.5 * step_size * k2, names, coefficients)
    k4 = evaluate_rhs(state + step_size * k3, names, coefficients)
    return state + (step_size / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rollout_state_mse(
    coefficients: np.ndarray,
    names: Sequence[str],
    trajectories: Sequence[np.ndarray],
    observation_dt: float,
    rollout_dt: float,
    clip_state: float | None = 1e6,
) -> float:
    """Compute pooled state MSE after fine-grid RK4 rollout and resampling."""
    if not trajectories:
        return float("inf")

    substeps = rollout_substeps(observation_dt, rollout_dt)
    squared_error = 0.0
    n_compared_values = 0

    for trajectory in trajectories:
        trajectory = np.asarray(trajectory, dtype=float)
        if trajectory.ndim != 2 or trajectory.shape[0] < 2:
            continue

        n_fine_steps = (trajectory.shape[0] - 1) * substeps
        fine_rollout = np.empty(
            (n_fine_steps + 1, trajectory.shape[1]), dtype=float
        )
        state = trajectory[0].copy()
        fine_rollout[0] = state

        for fine_index in range(1, n_fine_steps + 1):
            with np.errstate(over="ignore", invalid="ignore"):
                state = rk4_step(state, rollout_dt, names, coefficients)
            if not np.all(np.isfinite(state)):
                return float("inf")
            if clip_state is not None:
                state = np.clip(state, -clip_state, clip_state)
            fine_rollout[fine_index] = state

        sampled_rollout = fine_rollout[::substeps]
        if sampled_rollout.shape != trajectory.shape:
            raise RuntimeError(
                f"Downsampled rollout shape {sampled_rollout.shape} does not "
                f"match observation shape {trajectory.shape}."
            )
        residual = sampled_rollout - trajectory
        squared_error += float(np.sum(residual * residual))
        n_compared_values += residual.size

    if n_compared_values == 0:
        return float("inf")
    return float(squared_error / n_compared_values)


def accuracy_complexity_fitness(
    mse: float, complexity: int, lam: float, scale: float
) -> float:
    return float(1.0 / (1.0 + mse) + lam * np.exp(-complexity / scale))


@dataclass
class CandidateResult:
    polyorder: int
    library: str
    library_terms: list[str]
    threshold: float
    alpha: float
    validation_state_mse: float | None = None
    complexity: int | None = None
    fitness: float | None = None
    fit_seconds: float | None = None
    elapsed_seconds: float | None = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pareto_front(candidates: Sequence[CandidateResult]) -> list[CandidateResult]:
    valid = [
        candidate
        for candidate in candidates
        if candidate.error == ""
        and candidate.validation_state_mse is not None
        and candidate.complexity is not None
        and np.isfinite(candidate.validation_state_mse)
    ]
    front: list[CandidateResult] = []
    for candidate in valid:
        dominated = any(
            other is not candidate
            and other.validation_state_mse <= candidate.validation_state_mse
            and other.complexity <= candidate.complexity
            and (
                other.validation_state_mse < candidate.validation_state_mse
                or other.complexity < candidate.complexity
            )
            for other in valid
        )
        if not dominated:
            front.append(candidate)
    return sorted(
        front,
        key=lambda candidate: (
            candidate.complexity if candidate.complexity is not None else np.inf,
            candidate.validation_state_mse
            if candidate.validation_state_mse is not None
            else np.inf,
        ),
    )


def parse_polyorders(value: str) -> list[int]:
    result = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not result or any(item < 1 for item in result):
        raise ValueError("--polyorders must contain one or more positive integers.")
    return result


def parse_float_list(value: str, flag: str) -> list[float]:
    result = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not result or any(not np.isfinite(item) for item in result):
        raise ValueError(f"{flag} must contain one or more finite numbers.")
    return result


def parse_library_candidates(value: str) -> list[list[str]]:
    candidates: list[list[str]] = []
    for raw_candidate in value.split(";"):
        terms = [item.strip() for item in raw_candidate.split(",") if item.strip()]
        if not terms:
            continue
        if tuple(terms) not in ALLOWED_LIBRARY_CANDIDATES:
            raise ValueError(
                "--libraries only supports 'polynomial' and 'polynomial,sin,cos'."
            )
        candidates.append(terms)
    if not candidates:
        raise ValueError("--libraries must contain at least one candidate.")
    return candidates


def load_trajectories(path: Path) -> list[np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    array = np.asarray(np.load(path), dtype=float)
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3 or array.shape[1] < 3:
        raise ValueError(
            "Expected a finite state array with shape (N, T, d) or (T, d), "
            f"where T >= 3; got {array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("Input trajectories contain non-finite values.")
    return [array[index] for index in range(array.shape[0])]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the MDBench-style ordinary SINDy baseline on real trajectories."
    )
    parser.add_argument("--data", type=Path, required=True, help="State trajectory .npy file.")
    parser.add_argument("--dt", type=float, required=True, help="Sampling interval.")
    parser.add_argument("--outdir", type=Path, required=True, help="Result directory.")
    parser.add_argument(
        "--polyorders",
        default="1,2,3,4",
        help="Comma-separated polynomial orders, matching the WSINDy interface.",
    )
    parser.add_argument(
        "--libraries",
        default="polynomial;polynomial,sin,cos",
        help="Semicolon-separated library candidates, matching WSINDy.",
    )
    parser.add_argument(
        "--thresholds",
        default=",".join(f"{value:.16g}" for value in DEFAULT_THRESHOLDS),
        help=(
            "Comma-separated STLSQ thresholds; default is logspace(-5, -1, 10) "
            "to match WSINDy's threshold range and 20-fit budget per operator library."
        ),
    )
    parser.add_argument(
        "--alphas",
        default=",".join(f"{value:.16g}" for value in MDBENCH_ALPHAS),
        help="Comma-separated STLSQ ridge parameters; MDBench defaults to 1e-5,1e-4.",
    )
    parser.add_argument("--optimizer-max-iter", type=int, default=300)
    parser.add_argument("--validation-ratio", type=float, default=0.3)
    parser.add_argument(
        "--rollout-dt",
        type=float,
        default=0.01,
        help="Fine RK4 integration interval used for validation state MSE.",
    )
    parser.add_argument("--complexity-lam", type=float, default=0.1)
    parser.add_argument("--complexity-scale", type=float, default=200.0)
    parser.add_argument("--coefficient-tolerance", type=float, default=1e-10)
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Random seed for the reproducible trajectory-level train/validation split.",
    )
    parser.add_argument(
        "--include-bias",
        action="store_true",
        help="Include a constant term in the WSINDy-style operator library.",
    )
    tune_group = parser.add_mutually_exclusive_group()
    tune_group.add_argument("--tune", dest="tune", action="store_true")
    tune_group.add_argument("--no-tune", dest="tune", action="store_false")
    parser.set_defaults(tune=True)
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> tuple[list[int], list[list[str]], list[float], list[float]]:
    if args.dt <= 0:
        raise ValueError("--dt must be positive.")
    rollout_substeps(args.dt, args.rollout_dt)
    if args.optimizer_max_iter < 1:
        raise ValueError("--optimizer-max-iter must be positive.")
    if not 0.0 < args.validation_ratio < 1.0:
        raise ValueError("--validation-ratio must lie strictly between zero and one.")
    if args.complexity_lam < 0 or args.complexity_scale <= 0:
        raise ValueError("--complexity-lam must be non-negative and --complexity-scale positive.")
    if args.coefficient_tolerance < 0:
        raise ValueError("--coefficient-tolerance cannot be negative.")

    polyorders = parse_polyorders(args.polyorders)
    libraries = parse_library_candidates(args.libraries)
    thresholds = parse_float_list(args.thresholds, "--thresholds")
    alphas = parse_float_list(args.alphas, "--alphas")
    if any(value < 0 for value in thresholds) or any(value < 0 for value in alphas):
        raise ValueError("--thresholds and --alphas cannot contain negative values.")
    if not args.tune and (
        len(polyorders) != 1
        or len(libraries) != 1
        or len(thresholds) != 1
        or len(alphas) != 1
    ):
        raise ValueError(
            "--no-tune requires exactly one polyorder, library, threshold, and alpha."
        )
    return polyorders, libraries, thresholds, alphas


def candidate_parameters(
    polyorders: Sequence[int],
    libraries: Sequence[Sequence[str]],
    thresholds: Sequence[float],
    alphas: Sequence[float],
) -> list[tuple[int, list[str], float, float]]:
    return [
        (polyorder, list(library_terms), threshold, alpha)
        for polyorder, library_terms, threshold, alpha in product(
            polyorders, libraries, thresholds, alphas
        )
    ]


def save_text(path: Path, lines: Sequence[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    polyorders, libraries, thresholds, alphas = validate_args(args)
    set_seed(args.seed)
    trajectories = load_trajectories(args.data)
    ensure_dir(args.outdir)
    started = time.perf_counter()

    split = split_train_validation(
        trajectories, args.dt, args.validation_ratio, seed=args.seed
    )
    candidates = candidate_parameters(polyorders, libraries, thresholds, alphas)
    records: list[CandidateResult] = []
    selected: CandidateResult | None = None

    print(
        f"[data] trajectories={len(trajectories)}, "
        f"samples_per_trajectory={trajectories[0].shape[0]}, "
        f"state_dim={trajectories[0].shape[1]}"
    )
    print(f"[data] split={split.summary()}")

    if args.tune:
        print(f"[tune] evaluating {len(candidates)} SINDy hyperparameter combinations")
        for index, (polyorder, library_terms, threshold, alpha) in enumerate(candidates, start=1):
            record = CandidateResult(
                polyorder=polyorder,
                library=library_label(library_terms),
                library_terms=list(library_terms),
                threshold=threshold,
                alpha=alpha,
            )
            print(
                f"[tune] {index}/{len(candidates)} polyorder={polyorder}, "
                f"library={record.library}, threshold={threshold:.6g}, alpha={alpha:.6g}",
                flush=True,
            )
            candidate_started = time.perf_counter()
            fit_started = candidate_started
            try:
                _, coefficients, names = fit_sindy(
                    split.train_trajectories,
                    split.train_derivatives,
                    args.dt,
                    polyorder,
                    library_terms,
                    threshold,
                    alpha,
                    args.optimizer_max_iter,
                    args.include_bias,
                )
                record.fit_seconds = time.perf_counter() - fit_started
                record.validation_state_mse = rollout_state_mse(
                    coefficients,
                    names,
                    split.validation_trajectories,
                    observation_dt=args.dt,
                    rollout_dt=args.rollout_dt,
                )
                record.complexity = model_complexity(
                    coefficients, names, args.coefficient_tolerance
                )
                record.fitness = accuracy_complexity_fitness(
                    record.validation_state_mse,
                    record.complexity,
                    args.complexity_lam,
                    args.complexity_scale,
                )
                print(
                    f"[tune] validation state MSE={record.validation_state_mse:.6g}, "
                    f"complexity={record.complexity}, fitness={record.fitness:.6g}",
                    flush=True,
                )
                if np.isfinite(record.fitness) and (
                    selected is None
                    or record.fitness > selected.fitness
                ):
                    selected = record
            except Exception as error:
                record.fit_seconds = time.perf_counter() - fit_started
                record.error = repr(error)
                print(f"[tune] failed: {record.error}", flush=True)
            finally:
                record.elapsed_seconds = time.perf_counter() - candidate_started
            records.append(record)

        if selected is None:
            raise RuntimeError("All SINDy candidates failed to produce a finite fitness.")
        selected_hyperparameters = {
            "polyorder": selected.polyorder,
            "library": selected.library,
            "library_terms": selected.library_terms,
            "threshold": selected.threshold,
            "alpha": selected.alpha,
            "optimizer_max_iter": args.optimizer_max_iter,
            "include_bias": args.include_bias,
        }
        print(f"[tune] selected {selected_hyperparameters}")
        refit_started = time.perf_counter()
        _, final_coefficients, final_names = fit_sindy(
            trajectories,
            split.full_derivatives,
            args.dt,
            selected.polyorder,
            selected.library_terms,
            selected.threshold,
            selected.alpha,
            args.optimizer_max_iter,
            args.include_bias,
        )
        final_refit_seconds = time.perf_counter() - refit_started
        selection_validation_mse = selected.validation_state_mse
        selection_fitness = selected.fitness
    else:
        polyorder, library_terms, threshold, alpha = candidates[0]
        selected_hyperparameters = {
            "polyorder": polyorder,
            "library": library_label(library_terms),
            "library_terms": library_terms,
            "threshold": threshold,
            "alpha": alpha,
            "optimizer_max_iter": args.optimizer_max_iter,
            "include_bias": args.include_bias,
        }
        print(f"[tune] skipped; using {selected_hyperparameters}")
        refit_started = time.perf_counter()
        _, final_coefficients, final_names = fit_sindy(
            trajectories,
            split.full_derivatives,
            args.dt,
            polyorder,
            library_terms,
            threshold,
            alpha,
            args.optimizer_max_iter,
            args.include_bias,
        )
        final_refit_seconds = time.perf_counter() - refit_started
        selection_validation_mse = None
        selection_fitness = None

    final_mse = rollout_state_mse(
        final_coefficients,
        final_names,
        split.validation_trajectories,
        observation_dt=args.dt,
        rollout_dt=args.rollout_dt,
    )
    final_complexity = model_complexity(
        final_coefficients, final_names, args.coefficient_tolerance
    )
    final_fitness = accuracy_complexity_fitness(
        final_mse, final_complexity, args.complexity_lam, args.complexity_scale
    )
    total_elapsed_seconds = time.perf_counter() - started

    save_text(
        args.outdir / "equations.txt",
        format_equations(
            final_coefficients,
            final_names,
            coefficient_tolerance=max(args.coefficient_tolerance, 5e-6),
            coefficient_format="+.5f",
        ),
    )
    save_text(
        args.outdir / "equations_canonical.txt",
        format_equations(
            final_coefficients,
            final_names,
            coefficient_tolerance=args.coefficient_tolerance,
            coefficient_format="+.11f",
        ),
    )
    np.save(args.outdir / "coeff_hat.npy", final_coefficients)
    save_text(args.outdir / "feature_names.txt", final_names)
    (args.outdir / "mse.txt").write_text(f"{final_mse:.17g}\n", encoding="utf-8")

    tuning_payload = {
        "enabled": args.tune,
        "selection_metric": (
            "1/(1+validation_state_mse)"
            f"+{args.complexity_lam:g}"
            f"*exp(-complexity/{args.complexity_scale:g})"
        ),
        "rollout_integrator": "RK4",
        "observation_dt": args.dt,
        "rollout_dt": args.rollout_dt,
        "rollout_substeps_per_observation": rollout_substeps(
            args.dt, args.rollout_dt
        ),
        "complexity_lam": args.complexity_lam,
        "complexity_scale": args.complexity_scale,
        "data_split": split.summary() if args.tune else None,
        "selected_hyperparameters": selected_hyperparameters,
        "threshold_candidates": thresholds,
        "alpha_candidates": alphas,
        "selected_candidate_elapsed_seconds": (
            None if selected is None else selected.elapsed_seconds
        ),
        "candidates": [record.to_dict() for record in records],
    }
    (args.outdir / "tuning.json").write_text(
        json.dumps(tuning_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    (args.outdir / "pareto_front.json").write_text(
        json.dumps(
            {
                "objective_1": "minimize validation_state_mse",
                "objective_2": "minimize complexity",
                "candidates": [record.to_dict() for record in pareto_front(records)],
            },
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )

    params_payload = {
        "method": "SINDy-STLSQ-rollout-MSE-complexity",
        "data": str(args.data),
        "dt": args.dt,
        "n_trajectories": len(trajectories),
        "n_samples": int(sum(len(trajectory) for trajectory in trajectories)),
        "tuned": args.tune,
        "val_ratio": args.validation_ratio,
        "data_split": split.summary() if args.tune else None,
        "selected_hyperparameters": selected_hyperparameters,
        "threshold_candidates": thresholds,
        "alpha_candidates": alphas,
        "polyorder": selected_hyperparameters["polyorder"],
        "library": selected_hyperparameters["library"],
        "threshold": selected_hyperparameters["threshold"],
        "alpha": selected_hyperparameters["alpha"],
        "optimizer_max_iter": args.optimizer_max_iter,
        "include_bias": args.include_bias,
        "complexity_lam": args.complexity_lam,
        "complexity_scale": args.complexity_scale,
        "best_mse": final_mse,
        "best_complexity": final_complexity,
        "best_fitness": final_fitness,
        "selection_validation_state_mse": selection_validation_mse,
        "selection_fitness": selection_fitness,
        "rollout_integrator": "RK4",
        "rollout_dt": args.rollout_dt,
        "rollout_substeps_per_observation": rollout_substeps(
            args.dt, args.rollout_dt
        ),
        "full_fit_seconds": final_refit_seconds,
        "final_refit_seconds": final_refit_seconds,
        "total_elapsed_seconds": total_elapsed_seconds,
        "selected_candidate_elapsed_seconds": (
            None if selected is None else selected.elapsed_seconds
        ),
        "selected_candidate_fit_seconds": (
            None if selected is None else selected.fit_seconds
        ),
        "seed": args.seed,
    }
    (args.outdir / "params.json").write_text(
        json.dumps(params_payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(
        f"[done] final state MSE={final_mse:.6g}, "
        f"complexity={final_complexity}, fitness={final_fitness:.6g}, "
        f"refit_seconds={final_refit_seconds:.6g}"
    )
    print(f"[done] results written to {args.outdir}")


if __name__ == "__main__":
    main()
