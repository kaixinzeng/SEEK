"""Chronological real-system development and untouched-test data."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def add_protocol_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-ratio", "--train_ratio", type=float, default=0.8)
    parser.add_argument("--test-data", "--test_data", type=Path)
    parser.add_argument("--test-dt", "--test_dt", type=float)
    parser.add_argument("--test-trajectory-indices", "--test_trajectory_indices")
    parser.add_argument("--test-rollout-dt", "--test_rollout_dt", type=float)


def _load_array(path: Path) -> np.ndarray:
    values = np.asarray(np.load(path), dtype=float)
    if values.ndim == 2:
        values = values[None, ...]
    if values.ndim != 3 or values.shape[1] < 5 or not np.all(np.isfinite(values)):
        raise ValueError(f"Expected finite trajectories with shape (N, T>=5, d): {path}")
    return values


@dataclass(frozen=True)
class RealSystemData:
    development: np.ndarray
    test: np.ndarray
    development_split_index: int
    test_split_index: int
    test_dt: float
    test_source: Path
    test_indices: tuple[int, ...]
    train_ratio: float

    def summary(self) -> dict:
        return {
            "protocol": "chronological_train_validation_same_80_untouched_test_20",
            "train_and_selection_ratio": self.train_ratio,
            "test_ratio": round(1.0 - self.train_ratio, 12),
            "separate_validation_set": False,
            "test_used_for_selection": False,
            "development_split_index": self.development_split_index,
            "development_shape": list(self.development.shape),
            "test_split_index_in_reference": self.test_split_index,
            "test_shape": list(self.test.shape),
            "test_source": str(self.test_source),
            "test_dt": self.test_dt,
            "test_trajectory_indices": list(self.test_indices),
        }


def prepare_real_system_data(
    data_path: Path,
    train_ratio: float,
    training_dt: float,
    test_path: Path | None = None,
    test_dt: float | None = None,
    test_trajectory_indices: str | None = None,
) -> RealSystemData:
    if not 0.0 < train_ratio < 1.0 or training_dt <= 0:
        raise ValueError("--train-ratio must be in (0, 1) and --dt must be positive")
    if (test_path is None) != (test_dt is None):
        raise ValueError("--test-data and --test-dt must be supplied together")
    if test_dt is not None and test_dt <= 0:
        raise ValueError("--test-dt must be positive")
    training_full = _load_array(data_path)
    development_split_index = int(np.floor(train_ratio * training_full.shape[1]))
    if development_split_index < 3:
        raise ValueError("The development prefix needs at least three samples")
    development = training_full[:, :development_split_index].copy()

    test_source = data_path if test_path is None else test_path
    reference = training_full if test_path is None else _load_array(test_path)
    if test_trajectory_indices is None:
        indices = tuple(range(reference.shape[0]))
    else:
        indices = tuple(int(part.strip()) for part in test_trajectory_indices.split(","))
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("--test-trajectory-indices must be unique and nonempty")
        if min(indices) < 0 or max(indices) >= reference.shape[0]:
            raise ValueError("--test-trajectory-indices is out of range")
    reference = reference[list(indices)]
    if reference.shape[0] != development.shape[0] or reference.shape[2] != development.shape[2]:
        raise ValueError("Selected test trajectories must match training count and state dimension")
    test_split_index = int(np.floor(train_ratio * (reference.shape[1] - 1))) + 1
    test = reference[:, test_split_index:].copy()
    if test.shape[1] < 3:
        raise ValueError("The untouched test suffix needs at least three samples")
    return RealSystemData(
        development=development,
        test=test,
        development_split_index=development_split_index,
        test_split_index=test_split_index,
        test_dt=float(training_dt if test_dt is None else test_dt),
        test_source=test_source,
        test_indices=indices,
        train_ratio=train_ratio,
    )


def test_rollout_step(test_dt: float, requested_step: float | None) -> float:
    step = test_dt / math.ceil(test_dt / 0.01) if requested_step is None else requested_step
    if step <= 0 or not np.isclose(round(test_dt / step) * step, test_dt, rtol=1e-9, atol=1e-12):
        raise ValueError("--test-rollout-dt must divide --test-dt exactly")
    return float(step)


def save_test_metrics(outdir: Path, data: RealSystemData, mse: float, step: float) -> None:
    finite_mse = float(mse) if np.isfinite(mse) else None
    payload = {
        **data.summary(),
        "rollout_mse": finite_mse,
        "rollout_all_trajectories_valid": finite_mse is not None,
        "rollout_integrator": "fixed-step RK4",
        "test_rollout_dt": step,
    }
    (outdir / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (outdir / "test_rollout_mse.txt").write_text(f"{mse:.17g}\n", encoding="utf-8")
