#!/usr/bin/env python3
"""PySR baseline with chronological 80/20 training and test data.

The first 80% of each trajectory is used for both fitting and model selection.
The untouched final 20% is evaluated only after the final refit.
"""

from __future__ import annotations

# BEGIN REAL-SYSTEM ENTRY
if __name__ == "__main__":
    from utils.run_experiment import dispatch as _dispatch_real_system
    _dispatch_real_system("PySR")
# END REAL-SYSTEM ENTRY


import argparse
import json
try:
    import resource
except ImportError:  # Windows; Linux servers provide resource.
    resource = None
import sys
import time
from dataclasses import dataclass
from itertools import product
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import sympy as sp

from utils.real_system_protocol import (
    add_protocol_arguments,
    prepare_real_system_data,
    save_test_metrics,
    test_rollout_step,
)

# ---------------------------------------------------------------------------
# Finite-difference derivatives: the same convention used by SINDy.
# ---------------------------------------------------------------------------


def estimate_time_derivative(time_grid: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Apply MDBench's second-order finite-difference derivative convention."""
    import findiff

    time_grid = np.asarray(time_grid)
    state = np.asarray(state)
    if time_grid.ndim != 1:
        raise ValueError(f"time_grid must be one-dimensional, got {time_grid.shape}.")
    if state.ndim < 1 or state.shape[0] != len(time_grid):
        raise ValueError(
            "state must have time as its first axis and match time_grid; "
            f"received {state.shape} and {time_grid.shape}."
        )
    if len(time_grid) < 3:
        raise ValueError("At least three time points are required for MDBench differences.")
    time_steps = np.diff(time_grid)
    if not np.allclose(time_steps, time_steps[0]) or time_steps[0] == 0:
        raise ValueError("MDBench finite differences require a uniform, nonzero time step.")
    return np.asarray(findiff.FinDiff(0, time_steps[0].item())(state))


# ---------------------------------------------------------------------------
# PySR equation extraction
# ---------------------------------------------------------------------------

COEFFICIENT_TOLERANCE = 1e-10


def expression_for_complexity(expression: Any) -> sp.Expr:
    """Discard negligible additive terms, as in SINDy/WSINDy complexity.

    PySR may place constants inside nonlinear operators. Only the coefficient
    of each top-level additive term is tested; internal constants are not
    changed. This filtering affects complexity, not the fitted equation.
    """
    symbolic = sp.sympify(expression)
    active_terms = [
        term
        for term in sp.Add.make_args(symbolic)
        if abs(term.as_coeff_Mul()[0]) > COEFFICIENT_TOLERANCE
    ]
    return sp.Add(*active_terms)


def expression_tree_complexity(expression: Any) -> int:
    """Count SymPy RHS nodes after the 1e-10 coefficient cutoff."""
    return sum(1 for _ in sp.preorder_traversal(expression_for_complexity(expression)))


def select_pysr_equation(equations):
    """Use PySR's lowest-training-loss equation, without a second fitness.

    The common rollout-MSE/complexity score is applied only after a complete
    system has been fitted, as in SINDy and WSINDy.
    """
    if "loss" not in equations or "sympy_format" not in equations:
        raise ValueError("PySR equations must include loss and sympy_format columns.")
    losses = np.asarray(equations["loss"], dtype=float)
    complexities = [
        expression_tree_complexity(expression)
        for expression in equations["sympy_format"]
    ]
    eligible = np.flatnonzero(np.isfinite(losses))
    if not len(eligible):
        raise RuntimeError("PySR returned no equation with finite training loss.")
    best = min(eligible, key=lambda index: (losses[index], complexities[index]))
    return equations.iloc[best]


# ---------------------------------------------------------------------------
# PySR estimator: fit equations first, then score complete-system rollouts.
# ---------------------------------------------------------------------------

class PySREstimator:
    """
    PySR symbolic regression estimator.

    Wraps pysr.PySRRegressor to provide the same fit/predict/complexity/to_str
    interface used by the MDBench EQL Estimator.
    """

    def __init__(
        self,
        symbol_names=None,
        target_names=None,
        random_state=None,
        **kwargs,
    ):
        import pysr

        self.symbol_names = symbol_names
        self.target_names = target_names
        self.random_state = random_state

        # ---- fixed defaults (not part of the hyperparameter grid) ----
        n_jobs = kwargs.pop("n_jobs", 4)
        n_jobs = cpu_count() if n_jobs == -1 else n_jobs

        defaults: Dict[str, Any] = dict(
            procs=n_jobs,
            niterations=100,
            ncycles_per_iteration=1_000,
            population_size=100,
            populations=n_jobs,
            maxsize=40,
            maxdepth=20,
            constraints={
                "sin": 9, "exp": 9, "log": 9, "sqrt": 9,
                "/": (-1, 9),
            },
            nested_constraints={
                "sin": {"sin": 0, "exp": 1, "log": 1, "sqrt": 1},
                "exp": {"exp": 0, "log": 0},
                "log": {"exp": 0, "log": 0},
                "sqrt": {"sqrt": 0},
            },
            parallelism="multiprocessing",
            batching=True,
            batch_size=128,
            weight_optimize=0.001,
            adaptive_parsimony_scaling=1_000.0,
            temp_equation_file=True,
        )
        defaults.update(kwargs)

        if random_state is not None:
            defaults["random_state"] = random_state

        self.model = pysr.PySRRegressor(**defaults)
        self.best_equations = None

    def fit(self, t_train, X_train, Y_train):
        """Fit on training data.  t_train is accepted for API compatibility."""
        self.model.fit(X_train, Y_train, variable_names=self.symbol_names)

        system_equations = self.model.equations_
        if not isinstance(system_equations, list):
            system_equations = [system_equations]

        if len(system_equations) != Y_train.shape[1]:
            raise RuntimeError(
                "PySR returned a different number of equations than state variables."
            )
        self.best_equations = [
            select_pysr_equation(equations) for equations in system_equations
        ]

    def predict(self, t_test, X_test):
        """Return predicted derivatives for X_test."""
        Y_predicted = [eq.lambda_format(X_test) for eq in self.best_equations]
        return np.array(Y_predicted).T

    def complexity(self) -> int:
        """Sum SymPy RHS preorder-node counts across state equations."""
        return sum(
            expression_tree_complexity(eq.sympy_format)
            for eq in self.best_equations
        )

    def to_str(self) -> str:
        """Return a readable equation string."""
        system_dim = len(self.best_equations)
        target_names = self.target_names or [f"u{i}" for i in range(system_dim)]
        lines = []
        for lhs, eq in zip(target_names, self.best_equations):
            rhs = str(eq.sympy_format)
            if self.symbol_names:
                for i, name in enumerate(self.symbol_names):
                    rhs = rhs.replace(f"x_{{{i}}}", name)
            lines.append(f"{lhs}_t = {rhs}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# MDBench PySR hyperparameter grid
# ---------------------------------------------------------------------------

# PySR candidate grid, retained from the original MDBench baseline.
# mdbench/algorithms/sr/pysr/regressor.py and the project tuning routine.
# maxdepth (=20) and ncycles_per_iteration (=1_000) are fixed MDBench
# defaults and are intentionally NOT searched.
PYSR_HYPERPARAMETER_GRID: Dict[str, tuple] = {
    "niterations":      (30, 60, 100),
    "populations":      (10, 20),
    "maxsize":          (30, 50),
    "binary_operators": (["+", "-", "*"], ["+", "-", "*", "/"]),
}

# Fixed PySR parameters shared by every tuning candidate.
# maxdepth, ncycles_per_iteration, unary_operators, and operator constraints are
# taken directly from mdbench/algorithms/sr/pysr/regressor.py.
FIXED_PARAMS: Dict[str, Any] = {
    "n_jobs": 4,
    "maxdepth": 20,
    "ncycles_per_iteration": 1_000,
    "unary_operators": ["sin", "exp", "log", "sqrt"],
    "batching": True,
    "batch_size": 128,
    "weight_optimize": 0.001,
    "adaptive_parsimony_scaling": 1_000.0,
    "temp_equation_file": True,
    "parallelism": "multiprocessing",
}

# ---------------------------------------------------------------------------
# Resource accounting for each candidate and the final refit.
# ---------------------------------------------------------------------------



@dataclass
class FitResources:
    """Wall time and process RSS snapshots observed while fitting one PySR model."""

    duration_seconds: float
    start_rss_bytes: int | None = None
    end_rss_bytes: int | None = None
    process_peak_rss_bytes: int | None = None

    def to_dict(self) -> dict:
        return {
            "duration_seconds": self.duration_seconds,
            "start_rss_bytes": self.start_rss_bytes,
            "end_rss_bytes": self.end_rss_bytes,
            "rss_delta_bytes": (
                None
                if self.start_rss_bytes is None or self.end_rss_bytes is None
                else self.end_rss_bytes - self.start_rss_bytes
            ),
            "process_peak_rss_bytes": self.process_peak_rss_bytes,
            "start_rss_mib": mib(self.start_rss_bytes),
            "end_rss_mib": mib(self.end_rss_bytes),
            "rss_delta_mib": (
                None
                if self.start_rss_bytes is None or self.end_rss_bytes is None
                else mib(self.end_rss_bytes - self.start_rss_bytes)
            ),
            "process_peak_rss_mib": mib(self.process_peak_rss_bytes),
        }




def current_rss_bytes() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def peak_rss_bytes() -> int | None:
    if resource is None:
        return None
    try:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except (AttributeError, OSError):
        return None
    return int(peak) * 1024 if sys.platform.startswith("linux") else int(peak)


def mib(value: int | None) -> float | None:
    return None if value is None else value / (1024 * 1024)


# ---------------------------------------------------------------------------
# Data loading and splitting
# ---------------------------------------------------------------------------

def load_trajectories(path: Path) -> np.ndarray:
    """Load canonical (N, T, d) state trajectories, accepting one (T, d) path."""
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    trajectories = np.asarray(np.load(path), dtype=np.float64)
    if trajectories.ndim == 2:
        trajectories = trajectories[None, ...]
    if trajectories.ndim != 3 or trajectories.shape[1] < 5:
        raise ValueError(
            "Expected at least five samples in canonical shape (N, T, d), or "
            f"one trajectory with shape (T, d); got {trajectories.shape}."
        )
    if not np.all(np.isfinite(trajectories)):
        raise ValueError("Input trajectories contain non-finite values.")
    return trajectories




def trajectory_derivatives(
    trajectories: Sequence[np.ndarray], dt: float
) -> list[np.ndarray]:
    return [
        estimate_time_derivative(
            np.arange(len(trajectory), dtype=np.float64) * dt, trajectory
        )
        for trajectory in trajectories
    ]




def fit_one_model(
    args: argparse.Namespace,
    model_kwargs: dict,
    X: np.ndarray,
    derivative: np.ndarray,
    symbol_names: list,
) -> tuple[PySREstimator, FitResources]:
    """Fit one PySR model and measure resources."""
    start_rss = current_rss_bytes()
    start = time.perf_counter()

    estimator = PySREstimator(
        symbol_names=symbol_names,
        target_names=symbol_names,
        random_state=args.seed,
        **{
            **FIXED_PARAMS,
            "n_jobs": args.n_jobs,
            "unary_operators": [
                value.strip()
                for value in args.unary_operators.split(",")
                if value.strip()
            ],
            **model_kwargs,
        },
    )
    estimator.fit(np.arange(len(X)) * args.dt, X, derivative)

    return estimator, FitResources(
        duration_seconds=time.perf_counter() - start,
        start_rss_bytes=start_rss,
        end_rss_bytes=current_rss_bytes(),
        process_peak_rss_bytes=peak_rss_bytes(),
    )




def model_kwargs_from_args(args: argparse.Namespace) -> dict:
    return {
        "niterations": args.niterations,
        "populations": args.populations,
        "maxsize": args.maxsize,
        "binary_operators": [
            op.strip() for op in args.binary_operators.split(",") if op.strip()
        ],
    }




@dataclass(frozen=True)
class TrajectoryValidationSplit:
    """Use the development trajectories for both fitting and selection."""

    train_trajectories: list[np.ndarray]
    train_derivatives: list[np.ndarray]
    validation_trajectories: list[np.ndarray]
    validation_derivatives: list[np.ndarray]
    full_derivatives: list[np.ndarray]
    train_indices: list[int]
    validation_indices: list[int]

    def summary(self) -> dict[str, Any]:
        return {
            "protocol": "training_equals_validation",
            "separate_validation_set": False,
            "n_trajectories": len(self.full_derivatives),
            "n_train_trajectories": len(self.train_trajectories),
            "n_validation_trajectories": len(self.validation_trajectories),
            "train_indices": self.train_indices,
            "validation_indices": self.validation_indices,
        }


@dataclass
class RolloutTuningResult:
    kwargs: dict[str, Any]
    validation_state_mse: float | None = None
    complexity: int | None = None
    fitness: float | None = None
    on_complexity_front: bool = False
    fit_resources: FitResources | None = None
    trial_duration_seconds: float | None = None
    equation: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "hyperparameters": self.kwargs,
            "validation_state_mse": self.validation_state_mse,
            "complexity": self.complexity,
            "fitness": self.fitness,
            "selection_metric_value": self.fitness,
            "on_complexity_front": self.on_complexity_front,
            "fit_resources": (
                None if self.fit_resources is None else self.fit_resources.to_dict()
            ),
            "trial_duration_seconds": self.trial_duration_seconds,
            "equation": self.equation,
            "error": self.error,
        }


def split_train_validation_trajectories(
    trajectories: np.ndarray, dt: float
) -> TrajectoryValidationSplit:
    full_derivatives = trajectory_derivatives(list(trajectories), dt)
    train_indices = list(range(len(trajectories)))
    validation_indices = train_indices.copy()
    return TrajectoryValidationSplit(
        train_trajectories=[np.asarray(trajectories[i]).copy() for i in train_indices],
        train_derivatives=[full_derivatives[i] for i in train_indices],
        validation_trajectories=[
            np.asarray(trajectories[i]).copy() for i in validation_indices
        ],
        validation_derivatives=[full_derivatives[i] for i in validation_indices],
        full_derivatives=full_derivatives,
        train_indices=train_indices,
        validation_indices=validation_indices,
    )


def rollout_step_schedule(observation_dt: float, rollout_dt: float) -> tuple[int, float]:
    """Use the same fixed RK4 step between observations as SINDy/WSINDy."""
    if observation_dt <= 0.0 or rollout_dt <= 0.0:
        raise ValueError("observation_dt and rollout_dt must be positive.")
    substeps = int(round(observation_dt / rollout_dt))
    if substeps < 1 or not np.isclose(
        substeps * rollout_dt, observation_dt, rtol=1e-9, atol=1e-12
    ):
        raise ValueError(
            "observation_dt must be an integer multiple of rollout_dt; "
            f"got observation_dt={observation_dt}, rollout_dt={rollout_dt}."
        )
    return substeps, float(rollout_dt)


def estimator_rhs(estimator: PySREstimator, state: np.ndarray) -> np.ndarray:
    prediction = estimator.predict(np.zeros(1, dtype=float), state[None, :])
    return np.asarray(prediction, dtype=float).reshape(-1)


def rollout_state_mse(
    estimator: PySREstimator,
    trajectories: Sequence[np.ndarray],
    observation_dt: float,
    rollout_dt: float,
    clip_state: float | None = 1e6,
) -> float:
    """Pooled state MSE from autonomous RK4 rollouts."""
    if not trajectories:
        return float("inf")
    substeps, step_size = rollout_step_schedule(observation_dt, rollout_dt)
    squared_error = 0.0
    n_values = 0
    for trajectory in trajectories:
        reference = np.asarray(trajectory, dtype=float)
        if reference.ndim != 2 or len(reference) < 2:
            continue
        prediction = np.empty_like(reference, dtype=float)
        state = reference[0].copy()
        prediction[0] = state
        for observation_index in range(1, len(reference)):
            for _ in range(substeps):
                with np.errstate(over="ignore", invalid="ignore"):
                    k1 = estimator_rhs(estimator, state)
                    k2 = estimator_rhs(estimator, state + 0.5 * step_size * k1)
                    k3 = estimator_rhs(estimator, state + 0.5 * step_size * k2)
                    k4 = estimator_rhs(estimator, state + step_size * k3)
                    state = state + (step_size / 6.0) * (
                        k1 + 2.0 * k2 + 2.0 * k3 + k4
                    )
                if not np.all(np.isfinite(state)):
                    return float("inf")
                if clip_state is not None:
                    state = np.clip(state, -clip_state, clip_state)
            prediction[observation_index] = state
        residual = prediction - reference
        squared_error += float(np.sum(residual * residual))
        n_values += residual.size
    return float(squared_error / n_values) if n_values else float("inf")


def rollout_complexity_fitness(
    mse: float, complexity: int, lam: float, scale: float
) -> float:
    return float(1.0 / (1.0 + mse) + lam * np.exp(-complexity / scale))


def tune_hyperparameters_rollout(
    args: argparse.Namespace,
    split: TrajectoryValidationSplit,
    symbol_names: list[str],
) -> tuple[RolloutTuningResult, list[RolloutTuningResult], list[RolloutTuningResult]]:
    keys = list(PYSR_HYPERPARAMETER_GRID)
    candidates = [
        dict(zip(keys, values))
        for values in product(*(PYSR_HYPERPARAMETER_GRID[key] for key in keys))
    ]
    train_x = np.concatenate(split.train_trajectories, axis=0)
    train_dx = np.concatenate(split.train_derivatives, axis=0)
    results: list[RolloutTuningResult] = []
    print(
        f"[tune] evaluating {len(candidates)} PySR combinations using "
        "validation rollout MSE plus symbolic complexity"
    )
    for index, kwargs in enumerate(candidates, start=1):
        print(f"[tune] {index}/{len(candidates)} {kwargs}", flush=True)
        record = RolloutTuningResult(kwargs=kwargs)
        started = time.perf_counter()
        try:
            estimator, record.fit_resources = fit_one_model(
                args, kwargs, train_x, train_dx, symbol_names
            )
            record.validation_state_mse = rollout_state_mse(
                estimator,
                split.validation_trajectories,
                observation_dt=args.dt,
                rollout_dt=args.rollout_dt,
            )
            record.complexity = int(estimator.complexity())
            record.equation = estimator.to_str()
            record.fitness = rollout_complexity_fitness(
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
        except Exception as error:
            record.error = repr(error)
            print(f"[tune] failed: {record.error}", flush=True)
        finally:
            record.trial_duration_seconds = time.perf_counter() - started
        results.append(record)

    # Match SINDy/WSINDy: only a non-finite fitness disqualifies a candidate.
    # A divergent rollout can still have finite fitness from the complexity term.
    valid = [
        record
        for record in results
        if record.validation_state_mse is not None
        and record.complexity is not None
        and record.fitness is not None
        and np.isfinite(record.fitness)
    ]
    if not valid:
        raise RuntimeError("All PySR candidates failed to produce finite rollout fitness.")
    selected = max(valid, key=lambda record: record.fitness)
    # The Pareto front is saved for inspection only; it does not filter selection.
    complexity_front: list[RolloutTuningResult] = []
    best_mse = float("inf")
    for record in sorted(valid, key=lambda item: (item.complexity, item.validation_state_mse)):
        if record.validation_state_mse < best_mse:
            record.on_complexity_front = True
            complexity_front.append(record)
            best_mse = record.validation_state_mse
    print(
        f"[tune] selected {selected.kwargs}: validation state MSE="
        f"{selected.validation_state_mse:.6g}, complexity={selected.complexity}, "
        f"fitness={selected.fitness:.6g}"
    )
    return selected, results, complexity_front


def parse_rollout_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PySR with training-set rollout model selection."
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    add_protocol_arguments(parser)
    parser.add_argument(
        "--rollout-dt",
        type=float,
        default=0.01,
        help="Fixed RK4 step; --dt must be an integer multiple of this value.",
    )
    parser.add_argument("--complexity-lam", type=float, default=0.1)
    parser.add_argument("--complexity-scale", type=float, default=200.0)
    parser.add_argument("--state-names", nargs="+", default=None)
    tune_group = parser.add_mutually_exclusive_group()
    tune_group.add_argument("--tune", dest="tune", action="store_true")
    tune_group.add_argument("--no-tune", dest="tune", action="store_false")
    parser.set_defaults(tune=True)
    parser.add_argument("--niterations", type=int, default=60)
    parser.add_argument("--populations", type=int, default=15)
    parser.add_argument("--maxsize", type=int, default=40)
    parser.add_argument("--binary-operators", default="+,-,*,/")
    parser.add_argument("--unary-operators", default="sin,exp,log,sqrt")
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def validate_rollout_args(args: argparse.Namespace) -> None:
    rollout_step_schedule(args.dt, args.rollout_dt)
    if not 0.0 < args.train_ratio < 1.0:
        raise ValueError("--train-ratio must lie strictly between zero and one.")
    if args.complexity_lam < 0.0 or args.complexity_scale <= 0.0:
        raise ValueError("Complexity weight must be nonnegative and scale positive.")
    if args.niterations < 1 or args.populations < 1 or args.maxsize < 1:
        raise ValueError("PySR iteration, population, and size limits must be positive.")


def main() -> None:
    args = parse_rollout_args()
    validate_rollout_args(args)
    data = prepare_real_system_data(
        args.data, args.train_ratio, args.dt,
        args.test_data, args.test_dt, args.test_trajectory_indices,
    )
    trajectories = data.development
    test_step = test_rollout_step(data.test_dt, args.test_rollout_dt)
    state_dim = trajectories.shape[-1]
    if args.state_names is None:
        args.state_names = [f"u{i}" for i in range(state_dim)]
    elif len(args.state_names) != state_dim:
        raise ValueError("--state-names must match the state dimension.")
    started = time.perf_counter()
    split = split_train_validation_trajectories(trajectories, args.dt)
    print(f"[data] shape={trajectories.shape}, split={data.summary()}")
    if args.tune:
        selected, records, complexity_front = tune_hyperparameters_rollout(
            args, split, args.state_names
        )
        selected_kwargs = selected.kwargs
    else:
        selected = None
        records = []
        complexity_front = []
        selected_kwargs = model_kwargs_from_args(args)
    # Refit only after selection, using all model-development trajectories.
    full_x = np.concatenate(list(trajectories), axis=0)
    full_dx = np.concatenate(split.full_derivatives, axis=0)
    estimator, refit_resources = fit_one_model(
        args, selected_kwargs, full_x, full_dx, args.state_names
    )
    # These trajectories participated in the refit; this is not a held-out test MSE.
    final_mse = rollout_state_mse(
        estimator,
        split.validation_trajectories,
        observation_dt=args.dt,
        rollout_dt=args.rollout_dt,
    )
    test_mse = rollout_state_mse(
        estimator, list(data.test), observation_dt=data.test_dt,
        rollout_dt=test_step,
    )
    final_complexity = int(estimator.complexity())
    final_fitness = rollout_complexity_fitness(
        final_mse, final_complexity, args.complexity_lam, args.complexity_scale
    )
    training_seconds = time.perf_counter() - started
    args.outdir.mkdir(parents=True, exist_ok=True)
    equations = estimator.to_str() + "\n"
    for filename in ("model_equations.txt", "pysr_equations.txt", "equations.txt"):
        (args.outdir / filename).write_text(equations, encoding="utf-8")
    np.save(args.outdir / "development_trajectories.npy", trajectories)
    np.save(args.outdir / "test_trajectories.npy", data.test)
    np.save(
        args.outdir / "training_trajectories.npy",
        np.stack(split.train_trajectories),
    )
    np.save(
        args.outdir / "validation_trajectories.npy",
        np.stack(split.validation_trajectories),
    )
    (args.outdir / "mse.txt").write_text(f"{final_mse:.17g}\n", encoding="utf-8")
    selection_formula = (
        "1/(1+validation_state_mse)"
        f"+{args.complexity_lam:g}*exp(-complexity/{args.complexity_scale:g})"
    )
    payload = {
        "method": "PySR-rollout-MSE-complexity",
        "data": str(args.data),
        "dt": args.dt,
        "seed": args.seed,
        "data_split": data.summary(),
        "validation_is_training": True,
        "test_rollout_mse": float(test_mse) if np.isfinite(test_mse) else None,
        "selection_metric": selection_formula,
        "inner_equation_rule": "minimum PySR training loss; complexity breaks ties",
        "selected_hyperparameters": selected_kwargs,
        "selection_validation_state_mse": (
            None if selected is None else selected.validation_state_mse
        ),
        "selection_fitness": None if selected is None else selected.fitness,
        "best_mse": final_mse,
        "final_mse_is_independent_test": False,
        "best_complexity": final_complexity,
        "complexity_definition": "sum of SymPy RHS preorder nodes after 1e-10 top-level coefficient cutoff",
        "best_fitness": final_fitness,
        "rollout_integrator": "RK4",
        "rollout_dt": args.rollout_dt,
        "rollout_substeps_per_observation": rollout_step_schedule(
            args.dt, args.rollout_dt
        )[0],
        "refit_time_seconds": refit_resources.duration_seconds,
        "total_elapsed_seconds": training_seconds,
        "hyperparameter_grid": PYSR_HYPERPARAMETER_GRID if args.tune else None,
    }
    (args.outdir / "params.json").write_text(
        json.dumps(payload, default=str, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    (args.outdir / "tuning.json").write_text(
        json.dumps(
            {
                "enabled": args.tune,
                "selection_metric": selection_formula,
                "inner_equation_rule": "minimum PySR training loss; complexity breaks ties",
                "complexity_definition": "sum of SymPy RHS preorder nodes after 1e-10 top-level coefficient cutoff",
                "rollout_integrator": "RK4",
                "observation_dt": args.dt,
                "rollout_dt": args.rollout_dt,
                "rollout_substeps_per_observation": rollout_step_schedule(
                    args.dt, args.rollout_dt
                )[0],
                "data_split": data.summary(),
                "selected_hyperparameters": selected_kwargs,
                "candidates": [record.to_dict() for record in records],
            },
            default=str,
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.outdir / "pareto_front.json").write_text(
        json.dumps(
            {
                "objective_1": "minimize validation_state_mse",
                "objective_2": "minimize complexity",
                "candidates": [record.to_dict() for record in complexity_front],
            },
            default=str,
            indent=2,
            ensure_ascii=True,
        )
        + "\n",
        encoding="utf-8",
    )
    save_test_metrics(args.outdir, data, test_mse, test_step)
    print(estimator.to_str())
    print(f"[done] results written to {args.outdir}")


if __name__ == "__main__":
    main()
