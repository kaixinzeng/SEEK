"""Collect publication test MSE, complexity, runtime, and physical quantities.

Run from the package root:
    python -m evaluation.run_evaluation --output-dir ../real_system_outputs/metrics
Or execute this file directly with the same arguments.
No fitting or figure generation is performed. Saved original-precision test
metrics take priority; missing values are recomputed from exported equations.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation import physical_quantities as physical
from utils import result_sources as sources
from evaluation import trajectories
from evaluation import rollout_rk4 as integration
from evaluation.complexity import total_complexity
from utils.equation_tools import create_learned_model, parse_and_prepare_equations

SYSTEMS = (
    ("pendulum", "Pendulum"),
    ("wheel", "Wheel_shimmy"),
    ("neural", "Neural_integration"),
    ("flag", "Inverted_Flag"),
)
METHODS = trajectories.METHODS


def result_dir(system: str, method: str, period: float) -> Path:
    return sources.result_directory(system, method, period)


def equation_file(system: str, method: str, period: float) -> Path:
    return sources.equation_path(system, method, period)


def training_seconds(system: str, method: str, period: float) -> float:
    directory = result_dir(system, method, period)
    if method == "PSE":
        return sources.artifacts(system, method, period).train_time_seconds
    filename = "metrics.json" if method == "SEEK" else "params.json"
    data = json.loads((directory / filename).read_text(encoding="utf-8"))
    key = "train_time_seconds" if method == "SEEK" else "total_elapsed_seconds"
    return float(data[key])




def evaluate_test_rollouts(path: Path, test: np.ndarray, test_dt: float) -> tuple[np.ndarray, dict]:
    """Evaluate a complete exported vector field using the publication RK4 rules."""
    test = np.asarray(test, dtype=float)
    if test.ndim != 3 or not len(test) or test.shape[1] < 2 or test_dt <= 0:
        raise ValueError("Test data must be nonempty (N,T,d) with a positive interval")
    model = create_learned_model(parse_and_prepare_equations(path, test.shape[-1]))
    predictions, errors, reasons = [], [], []
    for actual in test:
        predicted, valid, reason = integration.integrate_rk4(
            model, actual[0], len(actual), test_dt,
            maximum_step=0.01, divergence_threshold=1e3,
        )
        predictions.append(predicted)
        errors.append(float(np.mean((predicted - actual) ** 2)) if valid else math.inf)
        reasons.append(reason)
    mse = float(np.mean(errors))
    valid_rate = float(np.mean(np.isfinite(errors)))
    return np.stack(predictions), {
        "test_dt": float(test_dt),
        "rollout_mse": mse if math.isfinite(mse) else None,
        "rollout_mse_per_trajectory": [e if math.isfinite(e) else None for e in errors],
        "rollout_valid_rate": valid_rate,
        "rollout_all_trajectories_valid": valid_rate == 1.0,
        "rollout_invalid_trajectories": sum(not math.isfinite(e) for e in errors),
        "rollout_failure_reasons": reasons,
        "rollout_integrator": "fixed-step classical RK4",
        "rollout_maximum_step": 0.01,
        "rollout_divergence_threshold_used": 1000.0,
        "rollout_evaluation_status": "complete" if valid_rate == 1.0 else "divergent",
        "test_array_shape": list(test.shape),
    }


def save_pse_test_outputs(directory: Path, equation_path: Path, test: np.ndarray,
                          test_dt: float, training_dt: float, train_seconds: float,
                          system: str) -> dict:
    """Save trajectory-test metrics independently of PSE's derivative NMSE."""
    prediction, metrics = evaluate_test_rollouts(equation_path, test, test_dt)
    metrics.update(method="PSE", system=system, training_dt=float(training_dt),
        train_time_seconds=float(train_seconds), equation_complexity=total_complexity(equation_path),
        test_mse=metrics["rollout_mse"], prediction_file="rollout_predictions.npy",
        test_mse_provenance="exported_equations+test_trajectories.npy",
        test_used_for_selection=False)
    np.save(directory / "rollout_predictions.npy", prediction)
    (directory / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    value = math.inf if metrics["rollout_mse"] is None else metrics["rollout_mse"]
    (directory / "test_rollout_mse.txt").write_text(f"{value:.17g}\n", encoding="utf-8")
    return metrics


def collect_test_records() -> list[dict]:
    """Collect the SI test metric without reading full-trajectory diagnostics."""
    records = []
    for short_name, system in SYSTEMS:
        for period in trajectories.SYSTEMS[short_name].periods:
            for method in METHODS:
                directory = result_dir(system, method, period)
                path = equation_file(system, method, period)
                metrics_path = directory / "metrics.json"
                if method == "PSE" and not metrics_path.is_file():
                    # Native PSE runs retain test metadata in result.yaml.
                    metadata = {"test_dt": sources.artifacts(system, method, period).test_dt}
                else:
                    metadata = json.loads(metrics_path.read_text(encoding="utf-8"))
                test = np.asarray(np.load(directory / "test_trajectories.npy"), dtype=float)
                test_dt = float(metadata["test_dt"])
                mse = metadata.get("rollout_mse")
                provenance = "metrics.json:rollout_mse"
                if mse is None and metadata.get("rollout_evaluation_status") == "divergent":
                    mse = math.inf
                    valid_rate = float(metadata["rollout_valid_rate"])
                elif mse is None:
                    _, computed = evaluate_test_rollouts(path, test, test_dt)
                    mse = math.inf if computed["rollout_mse"] is None else computed["rollout_mse"]
                    valid_rate = computed["rollout_valid_rate"]
                    provenance = "recomputed:exported_equations+test_trajectories.npy"
                else:
                    mse = float(mse)
                    valid_rate = float(metadata.get("rollout_valid_rate", float(math.isfinite(mse))))
                records.append({
                    "system": system, "dt": f"{period:g}", "method": method,
                    "test_mse": mse,
                    # Compatibility key for the historical plotting helper;
                    # its value is always independent-test MSE in this build.
                    "rollout_mse": mse, "metric": "independent_final_20_percent_test_mse",
                    "valid_rate": valid_rate, "complexity": total_complexity(path),
                    "train_seconds": training_seconds(system, method, period),
                    "test_dt": test_dt, "test_points": test.shape[1],
                    "n_trajectories": test.shape[0], "test_mse_provenance": provenance,
                    "equation_file": sources.display_path(path, ROOT),
                    "result_dir": sources.display_path(directory, ROOT),
                })
    return records


def collect_physical_records() -> tuple[list[dict], list[dict]]:
    """Return all four systems' physical summaries and per-trajectory details."""
    summary: list[dict] = []
    detail: list[dict] = []
    for function in (
        physical.pendulum_records,
        physical.wheel_records,
        physical.neural_records,
        physical.flag_records,
    ):
        print(f"[physical] {function.__name__}", flush=True)
        rows, individual = function(trajectories.SIM_DT)
        summary.extend(rows)
        detail.extend(individual)
    return summary, detail


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Directory for three metric CSVs; existing files are overwritten")
    parser.add_argument("--test-only", action="store_true",
                        help="Only collect test MSE, complexity, and runtime")
    sources.add_source_arguments(parser)
    args = parser.parse_args()
    sources.configure_from_args(args)
    destination = args.output_dir.resolve()
    records = collect_test_records()
    write_csv(destination / "test_mse_summary.csv", records)
    if not args.test_only:
        summary, details = collect_physical_records()
        write_csv(destination / "physical_summary.csv", summary)
        write_csv(destination / "physical_per_trajectory.csv", details)
    print(f"[done] evaluation CSVs in {destination}", flush=True)


if __name__ == "__main__":
    main()
