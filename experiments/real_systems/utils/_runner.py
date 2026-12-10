#!/usr/bin/env python3
"""Run the SEEK Koopman symbolic search on the repository real systems.

The search implementation remains in its supplied single-file module.  This
runner only standardizes data selection, result persistence, timing, and the
shared fixed-step RK4 rollout evaluation used by the other real-system runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_ROOT = ROOT / "real systems"
DEFAULT_SEARCH_SCRIPT = ROOT / "SEEK.py"

SYSTEM_DATA: dict[str, dict[str, Path]] = {
    "Pendulum": {
        "0.1": SYSTEM_ROOT / "Pendulum/data/train_dt0.1.npy",
        "0.2": SYSTEM_ROOT / "Pendulum/data/train_dt0.2.npy",
        "0.3": SYSTEM_ROOT / "Pendulum/data/train_dt0.3.npy",
    },
    "Inverted_Flag": {
        "0.1": SYSTEM_ROOT / "Inverted_Flag/data/train_dt0.1.npy",
        "0.1666": SYSTEM_ROOT / "Inverted_Flag/data/train_dt0.1666.npy",
        "0.2": SYSTEM_ROOT / "Inverted_Flag/data/train_dt0.2.npy",
    },
    "Neural_integration": {
        "0.01": SYSTEM_ROOT / "Neural_integration/data/train_dt0.01.npy",
        "0.015": SYSTEM_ROOT / "Neural_integration/data/train_dt0.015.npy",
        "0.020": SYSTEM_ROOT / "Neural_integration/data/train_dt0.020.npy",
    },
    "Wheel_shimmy": {
        "0.08": SYSTEM_ROOT / "Wheel_shimmy/data/train_dt0.08.npy",
        "0.095": SYSTEM_ROOT / "Wheel_shimmy/data/train_dt0.095.npy",
        "0.11": SYSTEM_ROOT / "Wheel_shimmy/data/train_dt0.11.npy",
    },
}

SYSTEM_TEST_CONFIG: dict[str, dict[str, Any]] = {
    "Pendulum": {
        "data": SYSTEM_ROOT / "Pendulum/data/reference_trajectory.npy",
        "dt": 1.0 / 120.0,
    },
    "Inverted_Flag": {
        "data": SYSTEM_ROOT / "Inverted_Flag/data/reference_trajectory.npy",
        "dt": 1.0 / 30.0,
    },
    "Neural_integration": {
        "data": SYSTEM_ROOT / "Neural_integration/data/train_dt0.01.npy",
        "dt": 0.01,
    },
    "Wheel_shimmy": {
        "data": SYSTEM_ROOT / "Wheel_shimmy/data/reference_trajectories.npy",
        "dt": 0.005,
    },
}


def load_search_module(search_script: Path) -> Any:
    """Import the supplied search file without changing its implementation."""
    spec = importlib.util.spec_from_file_location("seek_koopman_search", search_script)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import SEEK search script: {search_script}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(value, key=repr)
    return repr(value)


def load_trajectory_array(path: Path) -> np.ndarray:
    values = np.asarray(np.load(path), dtype=np.float64)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[1] < 3:
        raise ValueError(
            "Expected state trajectories with shape (n_trajectories, n_time, "
            f"n_state), got {values.shape} from {path}."
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Trajectories contain non-finite values: {path}")
    return values


def parse_trajectory_indices(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    indices = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not indices:
        raise ValueError("--test-trajectory-indices cannot be empty")
    return indices


def expand_common_subexpressions(lines: list[str]) -> list[str]:
    """Inline the optional ``s0 = ...`` aliases before writing equations.txt."""
    aliases: dict[str, str] = {}
    equations: list[tuple[str, str]] = []
    for line in lines:
        if "=" not in line:
            continue
        lhs, rhs = (part.strip() for part in line.split("=", maxsplit=1))
        if lhs.startswith("dx") and lhs.endswith("/dt"):
            equations.append((lhs, rhs))
        else:
            aliases[lhs] = rhs

    def expand(rhs: str, stack: tuple[str, ...] = ()) -> str:
        output = rhs
        for name, definition in aliases.items():
            if name in stack:
                continue
            token = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])"
            )
            output = token.sub(f"({expand(definition, stack + (name,))})", output)
        return output

    normalized: list[str] = []
    for lhs, rhs in equations:
        match = re.fullmatch(r"dx(\d+)/dt", lhs)
        canonical_lhs = f"dx({match.group(1)})/dt" if match else lhs
        normalized.append(f"{canonical_lhs} = {expand(rhs)}")
    return normalized


def exported_equation_complexity(module: Any, equations: list[str]) -> int:
    """Return the MDBench SymPy node count, including for V3/V4 modules."""
    module_complexity = getattr(module, "expression_complexity", None)
    if callable(module_complexity):
        return int(module_complexity(equations))

    import sympy as sp

    local_dict: dict[str, Any] = {
        "sin": sp.sin,
        "cos": sp.cos,
        "tanh": sp.tanh,
        "exp": sp.exp,
        "abs": sp.Abs,
        "Abs": sp.Abs,
        "logabs": sp.Function("logabs"),
        "sqrtabs": sp.Function("sqrtabs"),
    }
    total = 0
    for line in equations:
        rhs = line.split("=", maxsplit=1)[-1].strip().replace("^", "**")
        expression = sp.sympify(rhs, locals=local_dict)
        total += sum(1 for _ in sp.preorder_traversal(expression))
    return int(total)


def interval_steps(dt: float, maximum_step: float) -> list[float]:
    full_steps = int(math.floor(dt / maximum_step))
    remainder = dt - full_steps * maximum_step
    if np.isclose(remainder, 0.0, rtol=0.0, atol=1e-12):
        remainder = 0.0
    steps = [maximum_step] * full_steps
    if remainder > 0.0 or not steps:
        steps.append(remainder if remainder > 0.0 else dt)
    return steps


def rollout_trajectory(
    rhs: Callable[[np.ndarray], np.ndarray],
    trajectory: np.ndarray,
    dt: float,
    maximum_step: float,
    max_abs: float,
) -> np.ndarray | None:
    """Match the repository fixed-step RK4 policy while using the exact model."""
    predicted = np.empty_like(trajectory, dtype=np.float64)
    state = np.asarray(trajectory[0], dtype=np.float64).copy()
    predicted[0] = state
    substeps = interval_steps(dt, maximum_step)
    for sample_index in range(1, len(trajectory)):
        for step in substeps:
            k1 = rhs(state)
            k2 = rhs(state + step * k1 / 2.0)
            k3 = rhs(state + step * k2 / 2.0)
            k4 = rhs(state + step * k3)
            state = state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            if not np.all(np.isfinite(state)) or np.max(np.abs(state)) > max_abs:
                return None
        predicted[sample_index] = state
    return predicted


def evaluate_rollout(
    module: Any,
    result: Any,
    trajectories: np.ndarray,
    dt: float,
    maximum_step: float,
    max_abs: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    def rhs(state: np.ndarray) -> np.ndarray:
        return np.asarray(module.predict_derivatives(result, state[None, :])[0], float)

    predictions: list[np.ndarray] = []
    mse_per_trajectory: list[float] = []
    invalid_count = 0
    for trajectory in trajectories:
        predicted = rollout_trajectory(rhs, trajectory, dt, maximum_step, max_abs)
        if predicted is None:
            invalid_count += 1
            mse_per_trajectory.append(float("inf"))
            predictions.append(np.full_like(trajectory, np.nan, dtype=np.float64))
        else:
            mse_per_trajectory.append(float(np.mean((trajectory - predicted) ** 2)))
            predictions.append(predicted)

    prediction_array = np.stack(predictions, axis=0)
    if invalid_count:
        metrics = {
            "rollout_mse": float("inf"),
            "rollout_rmse": float("inf"),
            "rollout_rmse_per_component": [float("inf")] * trajectories.shape[-1],
        }
    else:
        squared_error = (trajectories - prediction_array) ** 2
        metrics = {
            "rollout_mse": float(np.mean(squared_error)),
            "rollout_rmse": float(np.sqrt(np.mean(squared_error))),
            "rollout_rmse_per_component": [
                float(np.sqrt(np.mean(squared_error[..., index])))
                for index in range(trajectories.shape[-1])
            ],
        }
    metrics.update(
        {
            "rollout_mse_per_trajectory": mse_per_trajectory,
            "rollout_valid_rate": float(1.0 - invalid_count / len(trajectories)),
            "rollout_invalid_trajectories": invalid_count,
            "rollout_integrator": "fixed-step classical RK4",
            "rollout_maximum_step": maximum_step,
            "rollout_max_abs": max_abs,
        }
    )
    return prediction_array, metrics


def output_directory(
    system: str, dt_label: str, explicit: Path | None, result_name: str
) -> Path:
    if explicit is not None:
        return explicit
    return SYSTEM_ROOT / system / "results" / result_name / f"dt{dt_label}"


def run_one(args: argparse.Namespace, module: Any, system: str, dt_label: str) -> Path:
    data_path = Path(args.data) if args.data is not None else SYSTEM_DATA[system][dt_label]
    if not data_path.is_file():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    trajectories = load_trajectory_array(data_path)
    development_split_index = int(np.floor(args.train_ratio * trajectories.shape[1]))
    if development_split_index < 3:
        raise ValueError("The first-80% development prefix needs at least three points")
    development = trajectories[:, :development_split_index].copy()

    default_test = SYSTEM_TEST_CONFIG[system]
    test_path = Path(args.test_data) if args.test_data is not None else Path(default_test["data"])
    test_dt = float(args.test_dt) if args.test_dt is not None else float(default_test["dt"])
    if not test_path.is_file():
        raise FileNotFoundError(f"Test data file not found: {test_path}")
    test_full = load_trajectory_array(test_path)
    test_indices = parse_trajectory_indices(args.test_trajectory_indices)
    if test_indices is None:
        test_indices = tuple(default_test.get("trajectory_indices", range(test_full.shape[0])))
    if min(test_indices) < 0 or max(test_indices) >= test_full.shape[0]:
        raise ValueError("--test-trajectory-indices contains an out-of-range index")
    test_full = test_full[list(test_indices)]

    mean_path = (
        Path(args.test_standardize_mean)
        if args.test_standardize_mean is not None
        else default_test.get("standardize_mean")
    )
    std_path = (
        Path(args.test_standardize_std)
        if args.test_standardize_std is not None
        else default_test.get("standardize_std")
    )
    if (mean_path is None) != (std_path is None):
        raise ValueError("Test standardization requires both mean and standard deviation")
    if mean_path is not None and std_path is not None:
        mean = np.asarray(np.load(mean_path), dtype=np.float64).reshape(-1)
        std = np.asarray(np.load(std_path), dtype=np.float64).reshape(-1)
        if mean.shape != (trajectories.shape[-1],) or std.shape != mean.shape:
            raise ValueError("Test standardization vectors do not match the state dimension")
        if np.any(~np.isfinite(std)) or np.any(std <= 0.0):
            raise ValueError("Test standard deviations must be positive and finite")
        test_full = (test_full - mean) / std

    if (
        test_full.shape[0] != development.shape[0]
        or test_full.shape[-1] != development.shape[-1]
    ):
        raise ValueError(
            "Development and selected test data must have matching trajectory "
            "counts and state dimensions"
        )
    test_split_index = int(np.floor(args.train_ratio * (test_full.shape[1] - 1))) + 1
    test = test_full[:, test_split_index:].copy()
    if test.shape[1] < 3:
        raise ValueError("The untouched test suffix needs at least three points")

    search_options: dict[str, Any] = {
        "max_windows": args.max_windows,
        "window_length": args.window_length,
    }
    # Only pass the optional compatibility flag when explicitly enabled so
    # supplied SEEK versions without that keyword keep their native API.
    if args.selection_on_training:
        search_options["selection_on_training"] = True
    if args.polynomial_degree is not None:
        search_options["polynomial_degree"] = args.polynomial_degree
    if args.max_active_per_dim is not None:
        search_options["max_active_per_dim"] = args.max_active_per_dim
    if args.common_dag_resource_tier is not None:
        search_options["common_dag_resource_tier"] = args.common_dag_resource_tier
    if args.mdl_complexity_weight is not None:
        search_options["mdl_complexity_weight"] = args.mdl_complexity_weight
    if args.structure_switch_delta_bic is not None:
        search_options["structure_switch_delta_bic"] = args.structure_switch_delta_bic
    if args.parallel_workers is not None:
        search_options["parallel_workers"] = args.parallel_workers

    dt = float(dt_label)
    print(
        f"[fit] system={system}, dt={dt_label}, data={data_path}, "
        f"development_shape={development.shape}, test_shape={test.shape}, "
        f"seed={args.seed}",
        flush=True,
    )
    started = time.perf_counter()
    result = module.discover_symbolic_dynamics(
        development,
        time_step=dt,
        random_seed=args.seed,
        validation_fraction=args.validation_fraction,
        **search_options,
    )
    train_time_seconds = time.perf_counter() - started
    predictions, rollout_metrics = evaluate_rollout(
        module,
        result,
        test,
        test_dt,
        args.rollout_sim_dt,
        args.rollout_max_abs,
    )

    result_dir = output_directory(system, dt_label, args.outdir, args.result_name)
    result_dir.mkdir(parents=True, exist_ok=True)
    raw_equations = list(result.equations)
    saved_equations = expand_common_subexpressions(raw_equations)
    (result_dir / "model_equations.txt").write_text(
        "\n".join(raw_equations) + "\n", encoding="utf-8"
    )
    (result_dir / "equations.txt").write_text(
        "\n".join(saved_equations) + "\n", encoding="utf-8"
    )
    np.save(result_dir / "development_trajectories.npy", development)
    np.save(result_dir / "test_trajectories.npy", test)
    np.save(result_dir / "rollout_predictions.npy", predictions)

    diagnostics = dict(result.diagnostics)
    metrics = {
        "experiment": system,
        "method": args.method_name,
        "implementation": str(args.search_script),
        "data": str(data_path),
        "dt": dt,
        "n_trajectories": int(development.shape[0]),
        "n_samples_per_trajectory": int(development.shape[1]),
        "n_state_variables": int(development.shape[2]),
        "train_and_selection_ratio": args.train_ratio,
        "development_split_index": development_split_index,
        "test_data": str(test_path),
        "test_dt": test_dt,
        "test_trajectory_indices": list(test_indices),
        "test_split_index": test_split_index,
        "test_samples_per_trajectory": int(test.shape[1]),
        "selection_on_training": args.selection_on_training,
        "random_seed": args.seed,
        "internal_validation_fraction": (
            None if args.selection_on_training else args.validation_fraction
        ),
        "selection_protocol": (
            "The chronological first 80% is used for both fitting and symbolic "
            "candidate selection; there is no separate validation set. The final "
            "20% of the common high-resolution reference is untouched until testing."
            if args.selection_on_training
            else "The chronological first 80% is model-development data and is "
            "internally split for fitting and symbolic candidate validation. The "
            "final 20% reference suffix remains an untouched test set."
        ),
        "train_time_seconds": train_time_seconds,
        "search_time_seconds": train_time_seconds,
        "equation_complexity": exported_equation_complexity(
            module, saved_equations
        ),
        "complexity_definition": "SEEK exported-equation SymPy preorder node count.",
        "search_diagnostics": diagnostics,
        **rollout_metrics,
    }
    config = {
        "system": system,
        "method": args.method_name,
        "implementation": str(args.search_script),
        "data": str(data_path),
        "dt": dt,
        "train_ratio": args.train_ratio,
        "development_split_index": development_split_index,
        "test_data": str(test_path),
        "test_dt": test_dt,
        "test_trajectory_indices": list(test_indices),
        "test_split_index": test_split_index,
        "seed": args.seed,
        "selection_on_training": args.selection_on_training,
        "validation_fraction": args.validation_fraction,
        "max_windows": args.max_windows,
        "window_length": args.window_length,
        "polynomial_degree": args.polynomial_degree,
        "max_active_per_dim": args.max_active_per_dim,
        "common_dag_resource_tier": args.common_dag_resource_tier,
        "mdl_complexity_weight": args.mdl_complexity_weight,
        "structure_switch_delta_bic": args.structure_switch_delta_bic,
        "rollout_sim_dt": args.rollout_sim_dt,
        "rollout_max_abs": args.rollout_max_abs,
    }
    if args.parallel_workers is not None:
        config["parallel_workers"] = args.parallel_workers
    (result_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    (result_dir / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=True, default=json_default) + "\n",
        encoding="utf-8",
    )
    (result_dir / "diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=True, default=json_default)
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[done] {system} dt={dt_label}: train={train_time_seconds:.2f}s, "
        f"rollout_MSE={rollout_metrics['rollout_mse']:.6g}, "
        f"complexity={metrics['equation_complexity']}; results={result_dir}",
        flush=True,
    )
    return result_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the supplied SEEK Koopman symbolic search on real systems."
    )
    parser.add_argument("--system", choices=(*SYSTEM_DATA, "all"), required=True)
    parser.add_argument(
        "--search-script",
        type=Path,
        default=DEFAULT_SEARCH_SCRIPT,
        help="SEEK single-file search implementation to import.",
    )
    parser.add_argument(
        "--result-name",
        default="SEEK",
        help="Result subdirectory name below each system's results directory.",
    )
    parser.add_argument(
        "--method-name",
        default="SEEK",
        help="Method label stored in metrics.json.",
    )
    parser.add_argument(
        "--dt",
        help="One sampling interval label, for example 0.3. Required unless --max-dt or --all-dts is used.",
    )
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument(
        "--max-dt",
        action="store_true",
        help="Run only the largest sampling interval for each selected system.",
    )
    selector.add_argument(
        "--all-dts",
        action="store_true",
        help="Run every configured sampling interval for each selected system.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Optional custom data file; only valid when one system and one dt are selected.",
    )
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--test-data", type=Path, default=None)
    parser.add_argument("--test-dt", type=float, default=None)
    parser.add_argument("--test-trajectory-indices", default=None)
    parser.add_argument("--test-standardize-mean", type=Path, default=None)
    parser.add_argument("--test-standardize-std", type=Path, default=None)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=None,
        help="Optional result directory; only valid when one system and one dt are selected.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parallel-workers", "--workers", type=int, default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    selection_group = parser.add_mutually_exclusive_group()
    selection_group.add_argument(
        "--selection-on-training",
        dest="selection_on_training",
        action="store_true",
        help="Use the complete first-80%% development data for both fitting and candidate selection.",
    )
    selection_group.add_argument(
        "--internal-validation",
        dest="selection_on_training",
        action="store_false",
        help="Use SEEK's original internal training/validation split within the development prefix.",
    )
    parser.set_defaults(selection_on_training=True)
    parser.add_argument("--polynomial-degree", type=int, default=None)
    parser.add_argument("--max-active-per-dim", type=int, default=None)
    parser.add_argument("--common-dag-resource-tier", type=int, default=None)
    parser.add_argument("--mdl-complexity-weight", type=float, default=None)
    parser.add_argument("--structure-switch-delta-bic", type=float, default=None)
    parser.add_argument("--max-windows", type=int, default=16)
    parser.add_argument("--window-length", type=int, default=48)
    parser.add_argument("--rollout-sim-dt", type=float, default=0.01)
    parser.add_argument("--rollout-max-abs", type=float, default=1e8)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip configurations whose metrics.json already exists in the result directory.",
    )
    args = parser.parse_args()
    args.search_script = args.search_script.resolve()
    if not args.search_script.is_file():
        parser.error(f"--search-script does not exist: {args.search_script}")
    if not args.result_name or Path(args.result_name).name != args.result_name:
        parser.error("--result-name must be one non-empty directory name.")
    if not 0.0 < args.train_ratio < 1.0:
        parser.error("--train-ratio must lie strictly between zero and one.")
    if not args.selection_on_training and not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must lie strictly between zero and one.")
    if args.test_dt is not None and args.test_dt <= 0.0:
        parser.error("--test-dt must be positive.")
    if (args.test_standardize_mean is None) != (args.test_standardize_std is None):
        parser.error("Supply --test-standardize-mean and --test-standardize-std together.")
    if args.rollout_sim_dt <= 0.0 or args.rollout_max_abs <= 0.0:
        parser.error("--rollout-sim-dt and --rollout-max-abs must be positive.")
    if args.max_windows < 2 or args.window_length < 3:
        parser.error("--max-windows must be >= 2 and --window-length must be >= 3.")
    if args.parallel_workers is not None and args.parallel_workers < 1:
        parser.error("--workers must be at least 1.")
    if args.common_dag_resource_tier is not None and args.common_dag_resource_tier < 1:
        parser.error("--common-dag-resource-tier must be positive.")
    if args.mdl_complexity_weight is not None and args.mdl_complexity_weight < 0.0:
        parser.error("--mdl-complexity-weight must be nonnegative.")
    if args.structure_switch_delta_bic is not None and args.structure_switch_delta_bic < 0.0:
        parser.error("--structure-switch-delta-bic must be nonnegative.")
    if args.dt is not None and (args.max_dt or args.all_dts):
        parser.error("Use either --dt, --max-dt, or --all-dts.")
    if args.dt is None and not args.max_dt and not args.all_dts:
        parser.error("Choose one of --dt, --max-dt, or --all-dts.")
    if args.dt is not None and args.system == "all":
        parser.error("--dt requires one named --system.")
    if (args.data is not None or args.outdir is not None) and (
        args.system == "all" or args.dt is None
    ):
        parser.error("--data and --outdir require one named --system with --dt.")
    return args


def selected_jobs(args: argparse.Namespace) -> list[tuple[str, str]]:
    systems = list(SYSTEM_DATA) if args.system == "all" else [args.system]
    jobs: list[tuple[str, str]] = []
    for system in systems:
        options = SYSTEM_DATA[system]
        if args.dt is not None:
            if args.dt not in options and args.data is None:
                raise ValueError(f"{system} has no configured dt={args.dt}; choices={list(options)}")
            labels = [args.dt]
        elif args.max_dt:
            labels = [max(options, key=float)]
        else:
            labels = sorted(options, key=float)
        jobs.extend((system, label) for label in labels)
    return jobs


def main() -> None:
    args = parse_args()
    module = load_search_module(args.search_script)
    for system, dt_label in selected_jobs(args):
        result_dir = output_directory(
            system, dt_label, args.outdir, args.result_name
        )
        if args.skip_existing and (result_dir / "metrics.json").is_file():
            print(f"[skip] existing results: {result_dir}", flush=True)
            continue
        run_one(args, module, system, dt_label)


if __name__ == "__main__":
    main()
