#!/usr/bin/env python3
"""Run unmodified SEEK with the real-system 80/0/20 protocol."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

import _runner as common_runner


HERE = Path(__file__).resolve().parent
SEEK_SCRIPT = HERE.parent / "SEEK.py"


def paired_selection_windows(windows: np.ndarray, seed: int) -> np.ndarray:
    """Arrange identical copies on both sides of SEEK's seeded 50/50 split."""
    values = np.asarray(windows, dtype=float)
    if values.ndim != 3 or values.shape[0] < 2:
        raise ValueError("SEEK requires at least two development windows")
    if not np.all(np.isfinite(values)) or np.max(np.abs(values)) >= 900000.0:
        raise ValueError("Development windows must pass SEEK's finite-state filter")

    count = values.shape[0]
    permutation = np.arange(2 * count)
    np.random.default_rng(int(seed)).shuffle(permutation)
    paired = np.empty((2 * count, *values.shape[1:]), dtype=float)
    for index, window in enumerate(values):
        paired[permutation[index]] = window
        paired[permutation[count + index]] = window
    return paired


def adapt_for_training_selection(module: Any) -> Any:
    """Keep SEEK's source intact while making its fit and selection data equal."""
    native_fit = module.fit_koopman_dag
    native_discover = module.discover_symbolic_dynamics

    def fit_on_development(
        windows: np.ndarray,
        dt: float,
        seed: int = 11,
        val_split: float = 0.5,
        common_dag_resource_tier: int | None = None,
        flow_source: np.ndarray | None = None,
    ) -> Any:
        if val_split != 0.5:
            raise ValueError("SEEK adapter requires its internal 50/50 paired-window split")
        paired = paired_selection_windows(windows, seed)
        return native_fit(
            paired,
            dt,
            seed=seed,
            val_split=0.5,
            common_dag_resource_tier=common_dag_resource_tier,
            flow_source=flow_source,
        )

    def discover_on_development(
        trajectories: np.ndarray,
        time_step: float,
        *,
        random_seed: int = 11,
        validation_fraction: float = 0.0,
        **options: Any,
    ) -> Any:
        if validation_fraction != 0.0 or options.pop("selection_on_training", None) is not True:
            raise ValueError("SEEK real-system selection must use training data")
        result = native_discover(
            trajectories,
            time_step,
            random_seed=random_seed,
            validation_fraction=0.5,
            **options,
        )
        result.hyperparameters["selection_on_training"] = True
        result.hyperparameters["effective_validation_fraction"] = 0.0
        result.diagnostics = {
            "selection_adapter": "paired_identical_development_windows",
            "internal_split_fraction": 0.5,
            "effective_validation_fraction": 0.0,
            "parallel_workers": options.get("parallel_workers"),
        }
        return result

    module.fit_koopman_dag = fit_on_development
    module.discover_symbolic_dynamics = discover_on_development
    return module


def add_default_option(name: str, value: str) -> None:
    if name not in sys.argv:
        sys.argv.extend((name, value))


def main() -> None:
    add_default_option("--search-script", str(SEEK_SCRIPT))
    add_default_option("--result-name", "SEEK")
    add_default_option("--method-name", "SEEK")
    add_default_option("--validation-fraction", "0")
    if "--workers" not in sys.argv and "--parallel-workers" not in sys.argv:
        sys.argv.extend(("--workers", "1"))
    if "--internal-validation" in sys.argv:
        raise SystemExit("SEEK real-system runs use training for selection")
    if "--selection-on-training" not in sys.argv:
        sys.argv.append("--selection-on-training")

    args = common_runner.parse_args()
    if args.search_script != SEEK_SCRIPT or args.validation_fraction != 0.0:
        raise SystemExit("SEEK wrapper requires SEEK.py and --validation-fraction 0")
    if args.train_ratio != 0.8 or args.parallel_workers != 1:
        raise SystemExit("SEEK 80/0/20 runs require --train-ratio 0.8 --workers 1")

    module = adapt_for_training_selection(common_runner.load_search_module(args.search_script))
    for system, dt_label in common_runner.selected_jobs(args):
        result_dir = common_runner.output_directory(system, dt_label, args.outdir, args.result_name)
        if args.skip_existing and (result_dir / "metrics.json").is_file():
            print(f"[skip] existing results: {result_dir}", flush=True)
            continue
        common_runner.run_one(args, module, system, dt_label)


if __name__ == "__main__":
    main()
