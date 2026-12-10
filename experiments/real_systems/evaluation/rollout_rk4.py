"""RK4 integration for test metrics and physical/trajectory analysis."""
from __future__ import annotations

from typing import Callable
import math
import numpy as np

MAXIMUM_STEP = 0.01
DIVERGENCE_THRESHOLD = 1.0e3

def _invalid_state(state: np.ndarray, threshold: float) -> str | None:
    values = np.asarray(state, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        return "non_finite_state"
    if float(np.max(np.abs(values))) > threshold:
        return "state_exceeded_threshold"
    return None

def integrate_rk4(
    model: Callable[[float, np.ndarray], np.ndarray],
    initial_state: np.ndarray,
    n_points: int,
    output_dt: float,
    maximum_step: float = MAXIMUM_STEP,
    divergence_threshold: float = DIVERGENCE_THRESHOLD,
) -> tuple[np.ndarray, bool, str]:
    """Integrate at the requested output interval with smaller RK4 substeps."""
    state = np.asarray(initial_state, dtype=float).copy()
    prediction = np.full((n_points, state.size), np.nan, dtype=float)
    reason = _invalid_state(state, divergence_threshold)
    if reason is not None:
        return prediction, False, reason
    prediction[0] = state
    current_time = 0.0

    for output_index in range(1, n_points):
        remaining = float(output_dt)
        while remaining > 1.0e-14:
            step = min(maximum_step, remaining)
            with np.errstate(all="ignore"):
                k1 = np.asarray(model(current_time, state), dtype=float)
                stage2 = state + 0.5 * step * k1
                reason = _invalid_state(stage2, divergence_threshold)
                if reason is not None:
                    return prediction, False, f"{reason}_rk4_stage2"
                k2 = np.asarray(model(current_time + 0.5 * step, stage2), dtype=float)
                stage3 = state + 0.5 * step * k2
                reason = _invalid_state(stage3, divergence_threshold)
                if reason is not None:
                    return prediction, False, f"{reason}_rk4_stage3"
                k3 = np.asarray(model(current_time + 0.5 * step, stage3), dtype=float)
                stage4 = state + step * k3
                reason = _invalid_state(stage4, divergence_threshold)
                if reason is not None:
                    return prediction, False, f"{reason}_rk4_stage4"
                k4 = np.asarray(model(current_time + step, stage4), dtype=float)
                next_state = state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            reason = _invalid_state(next_state, divergence_threshold)
            if reason is not None:
                return prediction, False, reason
            state = next_state
            current_time += step
            remaining -= step
        prediction[output_index] = state
    return prediction, True, "valid"


def fixed_time_grid(horizon: float, max_step: float) -> np.ndarray:
    count = int(math.floor(horizon / max_step + 1.0e-12))
    times = np.arange(count + 1, dtype=float) * max_step
    if times[-1] < horizon - 1.0e-12:
        times = np.append(times, horizon)
    else:
        times[-1] = horizon
    return times


def rk4_with_prefix(
    model: Callable[[float, np.ndarray], np.ndarray],
    initial_state: np.ndarray,
    times: np.ndarray,
    max_abs: float,
    safety_low: np.ndarray | None = None,
    safety_high: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Return the valid RK4 prefix and a NaN tail after failure/first exit.

    The safety envelope is checked at every RK4 stage, not only at saved output
    times.  This approximates the terminal-event logic in the legacy Wheel
    Shimmy plot and catches a rapid out-and-back excursion within one 0.01-s
    step before it becomes a near-vertical plotted segment.
    """
    state = np.asarray(initial_state, dtype=float).copy()
    low = None if safety_low is None else np.asarray(safety_low, dtype=float)
    high = None if safety_high is None else np.asarray(safety_high, dtype=float)

    def invalid(candidate: np.ndarray) -> str | None:
        candidate = np.asarray(candidate, dtype=float)
        if not np.all(np.isfinite(candidate)):
            return "non-finite"
        if np.max(np.abs(candidate)) > max_abs:
            return f"exceeded |x|={max_abs:g}"
        if low is not None and high is not None:
            if np.any(candidate < low) or np.any(candidate > high):
                return "left display safety envelope"
        return None

    result = np.full((len(times), len(state)), np.nan, dtype=float)
    result[0] = state
    status = "complete"
    for index in range(len(times) - 1):
        t0 = float(times[index])
        step = float(times[index + 1] - times[index])
        with np.errstate(all="ignore"):
            k1 = model(t0, state)
            stage2 = state + step * k1 / 2.0
            reason = invalid(stage2)
            if reason is not None:
                status = f"{reason} during RK4 after t={times[index]:.6g} s"
                break
            k2 = model(t0 + step / 2.0, stage2)
            stage3 = state + step * k2 / 2.0
            reason = invalid(stage3)
            if reason is not None:
                status = f"{reason} during RK4 after t={times[index]:.6g} s"
                break
            k3 = model(t0 + step / 2.0, stage3)
            stage4 = state + step * k3
            reason = invalid(stage4)
            if reason is not None:
                status = f"{reason} during RK4 after t={times[index]:.6g} s"
                break
            k4 = model(t0 + step, stage4)
            next_state = state + step * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        reason = invalid(next_state)
        if reason is not None:
            status = f"{reason} after t={times[index]:.6g} s"
            break
        state = next_state
        result[index + 1] = state
    return result, status
