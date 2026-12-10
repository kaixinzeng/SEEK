"""Numerical trajectory preparation shared by evaluation and plotting."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np

from utils.equation_tools import create_learned_model, parse_and_prepare_equations
from utils.result_sources import equation_path
from .rollout_rk4 import fixed_time_grid, rk4_with_prefix

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "real systems"

# Preserve the exact ordering of the original V13 five-baseline panels and
# append SEEK as the only new series.
METHODS = ("PSE", "WSINDy", "SINDy", "PySR", "EQL", "SEEK")
SIM_DT = 0.01
MAX_ABS = 1.0e3


@dataclass(frozen=True)
class SystemSpec:
    key: str
    title: str
    periods: tuple[float, float, float]
    displayed_periods: tuple[str, str, str]
    data_paths: tuple[str, str, str]
    state_labels: tuple[str, str]
    horizon: float
    display_scale: float
    time_offset: float = 0.0
    x_ticks: tuple[float, ...] = ()


SYSTEMS = {
    "pendulum": SystemSpec(
        key="Pendulum",
        title="Pendulum",
        periods=(0.1, 0.2, 0.3),
        displayed_periods=("0.1", "0.2", "0.3"),
        data_paths=(
            "Pendulum/data/train_dt0.1.npy",
            "Pendulum/data/train_dt0.2.npy",
            "Pendulum/data/train_dt0.3.npy",
        ),
        state_labels=(r"$\theta$", r"$\omega$"),
        horizon=5.0,
        display_scale=1.5,
        x_ticks=(0.0, 2.0, 4.0),
    ),
    "wheel": SystemSpec(
        key="Wheel_shimmy",
        title="Wheel shimmy",
        periods=(0.08, 0.095, 0.11),
        displayed_periods=("0.080", "0.095", "0.110"),
        data_paths=(
            "Wheel_shimmy/data/train_dt0.08.npy",
            "Wheel_shimmy/data/train_dt0.095.npy",
            "Wheel_shimmy/data/train_dt0.11.npy",
        ),
        state_labels=(r"$\theta$", r"$\omega$"),
        horizon=1.2,
        display_scale=1.08,
        x_ticks=(0.0, 0.5, 1.0),
    ),
    "neural": SystemSpec(
        key="Neural_integration",
        title="Neuronal integration",
        periods=(0.01, 0.015, 0.02),
        displayed_periods=("0.01", "0.015", "0.020"),
        data_paths=(
            "Neural_integration/data/train_dt0.01.npy",
            "Neural_integration/data/train_dt0.015.npy",
            "Neural_integration/data/train_dt0.020.npy",
        ),
        state_labels=(r"$V$", r"$W$"),
        horizon=0.4,
        display_scale=1.5,
        time_offset=1.0,
        x_ticks=(1.0, 1.2, 1.4),
    ),
    "flag": SystemSpec(
        key="Inverted_Flag",
        title="Inverted flag",
        periods=(0.1, 0.1666, 0.2),
        displayed_periods=("0.10", "0.17", "0.20"),
        data_paths=(
            "Inverted_Flag/data/train_dt0.1.npy",
            "Inverted_Flag/data/train_dt0.1666.npy",
            "Inverted_Flag/data/train_dt0.2.npy",
        ),
        state_labels=(r"$x_1$", r"$x_2$"),
        horizon=10.0,
        display_scale=1.15,
        x_ticks=(0.0, 5.0, 10.0),
    ),
}


def reconstruct_wheel_reference() -> tuple[np.ndarray, float]:
    """Load the bundled 0.005-s standardized wheel reference."""
    states = np.load(BUNDLE / "Wheel_shimmy/data/reference_trajectories.npy")
    return np.asarray(states, dtype=float), 0.005


def load_high_resolution_reference(spec: SystemSpec) -> tuple[np.ndarray, float]:
    if spec.key == "Pendulum":
        raw = np.load(BUNDLE / "Pendulum/data/reference_trajectory.npy").astype(float)
        return raw, 1.0 / 120.0
    if spec.key == "Wheel_shimmy":
        return reconstruct_wheel_reference()
    if spec.key == "Neural_integration":
        raw = np.load(BUNDLE / "Neural_integration/data/train_dt0.01.npy").astype(float)
        return raw, 0.01
    if spec.key == "Inverted_Flag":
        raw = np.load(BUNDLE / "Inverted_Flag/data/reference_trajectory.npy").astype(float)
        return raw, 1.0 / 30.0
    raise ValueError(f"No high-resolution loader for {spec.key}")


def expected_stride(spec: SystemSpec, period: float) -> int:
    if spec.key == "Pendulum":
        return {0.1: 12, 0.2: 24, 0.3: 36}[period]
    if spec.key == "Wheel_shimmy":
        return {0.08: 16, 0.095: 19, 0.11: 22}[period]
    if spec.key == "Neural_integration":
        return {0.01: 1, 0.015: 1, 0.02: 2}[period]
    if spec.key == "Inverted_Flag":
        return {0.1: 3, 0.1666: 5, 0.2: 6}[period]
    raise ValueError(spec.key)


def audit_reference(spec: SystemSpec, high_res: np.ndarray) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    # Wheel and Neural Integration coarse arrays are stored as float32, while
    # their high-resolution references are reconstructed in float64 here.
    # NI arrays are stored as float32 and non-integer resampling intervals are
    # audited by interpolation, so a slightly wider numerical tolerance is used.
    if spec.key == "Neural_integration":
        tolerance = 5.0e-6
    elif spec.key == "Wheel_shimmy":
        tolerance = 5.0e-7
    else:
        tolerance = 1.0e-8
    for period, relative_path in zip(spec.periods, spec.data_paths):
        coarse = np.load(BUNDLE / relative_path).astype(float)
        stride = expected_stride(spec, period)
        source_dt = {"Pendulum": 1 / 120, "Wheel_shimmy": 0.005, "Neural_integration": 0.01, "Inverted_Flag": 1 / 30}[spec.key]
        source_t = np.arange(high_res.shape[1]) * source_dt
        target_t = np.arange(coarse.shape[1]) * period
        shared_length = int(np.count_nonzero(target_t <= source_t[-1] + 1e-12))
        sampled = np.empty((coarse.shape[0], shared_length, coarse.shape[2]))
        for trajectory in range(coarse.shape[0]):
            for dimension in range(coarse.shape[2]):
                sampled[trajectory, :, dimension] = np.interp(
                    target_t[:shared_length], source_t, high_res[trajectory, :, dimension]
                )
        difference = np.abs(sampled - coarse[:, :shared_length])
        maximum = float(np.max(difference))
        rows.append(
            {
                "system": spec.key,
                "sampling_period_s": period,
                "high_resolution_stride": stride,
                "coarse_points": coarse.shape[1],
                "matched_points": shared_length,
                "unmatched_coarse_tail_points": coarse.shape[1] - shared_length,
                "maximum_absolute_difference": maximum,
                "tolerance": tolerance,
                "verified": maximum <= tolerance,
            }
        )
        # Non-integer NI resampling does not have to be an exact source subset;
        # retain the numerical audit without blocking figure generation.
    return rows


def window_reference(
    high_res: np.ndarray, high_res_dt: float, horizon: float, trajectory_index: int
) -> tuple[np.ndarray, np.ndarray]:
    end_index = min(high_res.shape[1], int(math.floor(horizon / high_res_dt + 1.0e-12)) + 1)
    states = high_res[trajectory_index, :end_index]
    times = np.arange(end_index, dtype=float) * high_res_dt
    return times, states


def expanded_limits(values: np.ndarray, scale: float) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    low = float(finite.min())
    high = float(finite.max())
    span = high - low
    if span < 1.0e-12:
        span = max(abs(low) * 0.2, 1.0)
    centre = 0.5 * (low + high)
    half = 0.5 * span * scale
    return centre - half, centre + half


def run_system(
    spec: SystemSpec, trajectory_index: int, sim_dt: float, max_abs: float
) -> dict[str, object]:
    high_res, high_res_dt = load_high_resolution_reference(spec)
    if trajectory_index >= high_res.shape[0]:
        raise IndexError(f"{spec.key} has only {high_res.shape[0]} high-resolution trajectories")
    audit = audit_reference(spec, high_res)
    reference_t, reference = window_reference(
        high_res, high_res_dt, spec.horizon, trajectory_index
    )
    model_t = fixed_time_grid(spec.horizon, sim_dt)
    safety_low = np.full(reference.shape[1], -np.inf, dtype=float)
    safety_high = np.full(reference.shape[1], np.inf, dtype=float)
    for dimension in (0, 1):
        safety_low[dimension], safety_high[dimension] = expanded_limits(
            reference[:, dimension], spec.display_scale
        )
    predictions: dict[float, dict[str, np.ndarray]] = {}
    integration_status: dict[tuple[float, str], str] = {}
    for period, relative_path in zip(spec.periods, spec.data_paths):
        coarse = np.load(BUNDLE / relative_path).astype(float)
        initial_state = coarse[trajectory_index, 0]
        predictions[period] = {}
        for method in METHODS:
            path = equation_path(spec.key, method, period)
            try:
                equations = parse_and_prepare_equations(path, coarse.shape[-1])
                model = create_learned_model(equations)
                prediction, status = rk4_with_prefix(
                    model,
                    initial_state,
                    model_t,
                    max_abs,
                    safety_low=safety_low,
                    safety_high=safety_high,
                )
            except Exception as exc:
                prediction = np.full((len(model_t), coarse.shape[-1]), np.nan)
                prediction[0] = initial_state
                status = f"{type(exc).__name__}: {exc}"
            predictions[period][method] = prediction
            integration_status[(period, method)] = status
    return {
        "spec": spec,
        "reference_t": reference_t,
        "reference": reference,
        "model_t": model_t,
        "predictions": predictions,
        "integration_status": integration_status,
        "audit": audit,
    }
