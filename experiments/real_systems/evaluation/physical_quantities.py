"""Compute physical quantities for SEEK and five baselines.

The extraction rules follow the real-system analysis in the legacy SI while
using the current SEEK, EQL, PySR, WSINDy, SINDy, and PSE equations.

Quantities
----------
Pendulum
    Rope length from the local restoring coefficient,
    L = g / (-d f_2 / d x_1), evaluated at the origin.
    Inverted flag
    Peak-to-subsequent-trough amplitude of x1 from the single retained
    experimental trajectory.
Wheel shimmy
    Equivalent natural frequency from the FFT dominant frequency and the
    logarithmic decrement of positive angle peaks.  Both model-development
    trajectories must be valid.
Neuronal integration
    Steady-state membrane potential after inverse standardisation.  Both
    current-clamp trajectories must converge and remain physiologically
    plausible.

Every learned system is integrated with classical fixed-step RK4 using a
maximum step of 0.01 s.  Non-finite/exploding rollouts are reported as N/A;
they are never clipped into a finite physical estimate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import find_peaks

from utils.equation_tools import create_learned_model, parse_and_prepare_equations
from utils.result_sources import display_path
from .trajectories import SYSTEMS, equation_path, reconstruct_wheel_reference
from .rollout_rk4 import fixed_time_grid, rk4_with_prefix

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "real systems"


G = 9.81
MAX_ABS = 1.0e3
METHOD_ORDER = ("SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL")

WHEEL_MEAN = np.array([0.0009544, -0.0475395], dtype=float)
WHEEL_STD = np.array([0.0664808, 0.9665666], dtype=float)

NEURAL_MEAN_PATH = BUNDLE / "Neural_integration/data/specimen_485287282_mean.npy"
NEURAL_STD_PATH = BUNDLE / "Neural_integration/data/specimen_485287282_std.npy"
NEURAL_TRUTH_PATH = BUNDLE / "Neural_integration/data/specimen_485287282_raw.npy"

def _relative_error(estimate: float, reference: float) -> float:
    if not np.isfinite(estimate) or not np.isfinite(reference) or reference == 0:
        return float("nan")
    return 100.0 * abs(float(estimate) - float(reference)) / abs(float(reference))


def _model(system: str, method: str, period: float, dimension: int) -> tuple[Callable, Path]:
    path = equation_path(system, method, period)
    equations = parse_and_prepare_equations(path, dimension)
    return create_learned_model(equations), path


def _rollout(
    model: Callable,
    initial_state: np.ndarray,
    horizon: float,
    sim_dt: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    times = fixed_time_grid(horizon, sim_dt)
    prediction, status = rk4_with_prefix(model, initial_state, times, MAX_ABS)
    return times, prediction, status


def _finite_difference_jacobian(model: Callable, point: np.ndarray, eps: float = 1.0e-6) -> np.ndarray:
    dimension = len(point)
    jacobian = np.empty((dimension, dimension), dtype=float)
    for column in range(dimension):
        direction = np.zeros(dimension, dtype=float)
        direction[column] = eps
        upper = model(0.0, point + direction)
        lower = model(0.0, point - direction)
        jacobian[:, column] = (upper - lower) / (2.0 * eps)
    return jacobian


def pendulum_records(sim_dt: float) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    del sim_dt  # the rope length is read from the local vector-field coefficient
    spec = SYSTEMS["pendulum"]
    summary: list[dict[str, object]] = []
    details: list[dict[str, object]] = []
    reference = 0.427
    for period, data_path in zip(spec.periods, spec.data_paths):
        dimension = np.load(BUNDLE / data_path).shape[-1]
        for method in METHOD_ORDER:
            status = "ok"
            estimate = float("nan")
            stiffness = float("nan")
            path = equation_path(spec.key, method, period)
            try:
                model, path = _model(spec.key, method, period, dimension)
                jacobian = _finite_difference_jacobian(model, np.zeros(dimension))
                stiffness = -float(jacobian[1, 0])
                if not np.isfinite(stiffness) or stiffness <= 0:
                    status = f"invalid restoring coefficient: {stiffness}"
                else:
                    estimate = G / stiffness
            except Exception as exc:
                status = f"{type(exc).__name__}: {exc}"
            error = _relative_error(estimate, reference)
            summary.append(
                make_summary_row(
                    spec.key,
                    period,
                    method,
                    "rope_length",
                    "L",
                    "m",
                    estimate,
                    reference,
                    error,
                    int(np.isfinite(error)),
                    1,
                    status,
                    path,
                    auxiliary_name="restoring_coefficient",
                    auxiliary_estimate=stiffness,
                )
            )
            details.append(
                make_detail_row(
                    spec.key,
                    period,
                    method,
                    0,
                    estimate,
                    reference,
                    error,
                    status,
                    "local Jacobian at x=0",
                )
            )
    return summary, details


def _cycle_amplitude(signal: np.ndarray, dt: float) -> tuple[float, int, str]:
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1 or signal.size < 20 or not np.all(np.isfinite(signal)):
        return float("nan"), 0, "invalid signal"
    span = float(np.ptp(signal))
    if span <= 0:
        return float("nan"), 0, "zero signal span"
    distance = max(1, int(round(1.0 / dt)))
    prominence = 0.10 * span
    peaks, _ = find_peaks(signal, distance=distance, prominence=prominence)
    troughs, _ = find_peaks(-signal, distance=distance, prominence=prominence)
    amplitudes: list[float] = []
    for peak in peaks:
        following = troughs[troughs > peak]
        if following.size:
            amplitude = float(signal[peak] - signal[int(following[0])])
            if np.isfinite(amplitude) and amplitude > 0:
                amplitudes.append(amplitude)
    if not amplitudes:
        return float("nan"), 0, "no complete peak-to-trough cycle"
    return float(np.mean(amplitudes)), len(amplitudes), "ok"


def flag_records(sim_dt: float) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    spec = SYSTEMS["flag"]
    truth = np.load(BUNDLE / "Inverted_Flag/data/reference_trajectory.npy").astype(float)
    truth_dt = 1.0 / 30.0
    truth_amplitudes = [_cycle_amplitude(trajectory[:, 0], truth_dt)[0] for trajectory in truth]
    reference = float(np.mean(truth_amplitudes))
    summary: list[dict[str, object]] = []
    details: list[dict[str, object]] = []

    for period, data_path in zip(spec.periods, spec.data_paths):
        coarse = np.load(BUNDLE / data_path).astype(float)
        horizon = float((coarse.shape[1] - 1) * period)
        for method in METHOD_ORDER:
            estimates: list[float] = []
            statuses: list[str] = []
            path = equation_path(spec.key, method, period)
            try:
                model, path = _model(spec.key, method, period, coarse.shape[-1])
                for trajectory_index in range(len(coarse)):
                    _, prediction, rollout_status = _rollout(
                        model, coarse[trajectory_index, 0], horizon, sim_dt
                    )
                    if rollout_status != "complete" or not np.all(np.isfinite(prediction)):
                        estimate, cycles = float("nan"), 0
                        status = rollout_status
                    else:
                        estimate, cycles, amplitude_status = _cycle_amplitude(
                            prediction[:, 0], sim_dt
                        )
                        status = amplitude_status
                    reference_i = truth_amplitudes[trajectory_index]
                    error_i = _relative_error(estimate, reference_i)
                    if np.isfinite(estimate):
                        estimates.append(estimate)
                    statuses.append(status)
                    details.append(
                        make_detail_row(
                            spec.key,
                            period,
                            method,
                            trajectory_index,
                            estimate,
                            reference_i,
                            error_i,
                            status,
                            f"cycles={cycles}",
                        )
                    )
            except Exception as exc:
                statuses = [f"{type(exc).__name__}: {exc}"] * len(coarse)
                for trajectory_index, reference_i in enumerate(truth_amplitudes):
                    details.append(
                        make_detail_row(
                            spec.key,
                            period,
                            method,
                            trajectory_index,
                            float("nan"),
                            reference_i,
                            float("nan"),
                            statuses[trajectory_index],
                            "cycles=0",
                        )
                    )
            estimate = float(np.mean(estimates)) if estimates else float("nan")
            error = _relative_error(estimate, reference)
            success_count = len(estimates)
            status = "ok" if success_count == len(coarse) else (
                f"partial success: {success_count}/{len(coarse)}" if success_count else "no valid trajectory"
            )
            summary.append(
                make_summary_row(
                    spec.key,
                    period,
                    method,
                    "oscillation_amplitude",
                    "A",
                    "standardized state units",
                    estimate,
                    reference,
                    error,
                    success_count,
                    len(coarse),
                    status,
                    path,
                )
            )
    return summary, details


def _dominant_frequency(signal: np.ndarray, dt: float) -> float:
    signal = np.asarray(signal, dtype=float)
    if signal.size < 16 or not np.all(np.isfinite(signal)):
        return float("nan")
    centred = signal - np.mean(signal)
    frequencies = np.fft.rfftfreq(centred.size, d=dt)
    spectrum = np.abs(np.fft.rfft(centred))
    if spectrum.size <= 1:
        return float("nan")
    spectrum[0] = 0.0
    index = int(np.argmax(spectrum))
    return float(frequencies[index]) if index > 0 else float("nan")


def _wheel_quantity(signal: np.ndarray, dt: float) -> tuple[float, float, str]:
    signal = np.asarray(signal, dtype=float)
    fd = _dominant_frequency(signal, dt)
    if not np.isfinite(fd) or fd <= 0:
        return float("nan"), float("nan"), "no dominant frequency"
    centred = signal - np.mean(signal)
    distance = max(1, int(round(0.6 / (fd * dt))))
    peaks, _ = find_peaks(centred, distance=distance)
    amplitudes = centred[peaks]
    amplitudes = amplitudes[amplitudes > 0][:12]
    if amplitudes.size < 3:
        return float("nan"), float("nan"), "fewer than three positive peaks"
    ratios = amplitudes[:-1] / amplitudes[1:]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if ratios.size < 2:
        return float("nan"), float("nan"), "invalid peak ratios"
    decrement = float(np.median(np.log(ratios)))
    if not np.isfinite(decrement) or decrement <= 0:
        return float("nan"), float("nan"), "non-decaying oscillation"
    zeta = decrement / math.sqrt((2.0 * math.pi) ** 2 + decrement**2)
    if not 0 < zeta < 1:
        return float("nan"), float("nan"), "invalid damping ratio"
    omega_d = 2.0 * math.pi * fd
    omega_n = omega_d / math.sqrt(1.0 - zeta**2)
    return float(omega_n), float(zeta), "ok"


def wheel_records(sim_dt: float) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    spec = SYSTEMS["wheel"]
    high_resolution_z, truth_dt = reconstruct_wheel_reference()
    high_resolution_physical = high_resolution_z * WHEEL_STD + WHEEL_MEAN
    summary: list[dict[str, object]] = []
    details: list[dict[str, object]] = []

    for period, data_path in zip(spec.periods, spec.data_paths):
        coarse = np.load(BUNDLE / data_path).astype(float)
        horizon = float((coarse.shape[1] - 1) * period)
        truth_length = min(
            high_resolution_physical.shape[1],
            int(math.floor(horizon / truth_dt + 1.0e-12)) + 1,
        )
        truth_metrics = [
            _wheel_quantity(high_resolution_physical[i, :truth_length, 0], truth_dt)
            for i in range(len(coarse))
        ]
        reference_values = [metric[0] for metric in truth_metrics]
        reference_zetas = [metric[1] for metric in truth_metrics]
        reference = float(np.mean(reference_values))
        reference_zeta = float(np.mean(reference_zetas))

        for method in METHOD_ORDER:
            estimates: list[float] = []
            zetas: list[float] = []
            path = equation_path(spec.key, method, period)
            try:
                model, path = _model(spec.key, method, period, coarse.shape[-1])
                for trajectory_index in range(len(coarse)):
                    _, prediction_z, rollout_status = _rollout(
                        model, coarse[trajectory_index, 0], horizon, sim_dt
                    )
                    if rollout_status != "complete" or not np.all(np.isfinite(prediction_z)):
                        estimate, zeta, status = float("nan"), float("nan"), rollout_status
                    else:
                        prediction_physical = prediction_z * WHEEL_STD + WHEEL_MEAN
                        estimate, zeta, status = _wheel_quantity(
                            prediction_physical[:, 0], sim_dt
                        )
                    if np.isfinite(estimate):
                        estimates.append(estimate)
                        zetas.append(zeta)
                    error_i = _relative_error(estimate, reference_values[trajectory_index])
                    details.append(
                        make_detail_row(
                            spec.key,
                            period,
                            method,
                            trajectory_index,
                            estimate,
                            reference_values[trajectory_index],
                            error_i,
                            status,
                            f"zeta={zeta}; reference_zeta={reference_zetas[trajectory_index]}",
                        )
                    )
            except Exception as exc:
                status = f"{type(exc).__name__}: {exc}"
                for trajectory_index, reference_i in enumerate(reference_values):
                    details.append(
                        make_detail_row(
                            spec.key,
                            period,
                            method,
                            trajectory_index,
                            float("nan"),
                            reference_i,
                            float("nan"),
                            status,
                            "",
                        )
                    )
            # The legacy wheel analysis is fail-aware: both trials are required.
            all_valid = len(estimates) == len(coarse)
            estimate = float(np.mean(estimates)) if all_valid else float("nan")
            estimate_zeta = float(np.mean(zetas)) if all_valid else float("nan")
            error = _relative_error(estimate, reference)
            status = "ok" if all_valid else f"incomplete physical estimate: {len(estimates)}/{len(coarse)}"
            summary.append(
                make_summary_row(
                    spec.key,
                    period,
                    method,
                    "natural_frequency",
                    "omega_n",
                    "rad/s",
                    estimate,
                    reference,
                    error,
                    len(estimates),
                    len(coarse),
                    status,
                    path,
                    auxiliary_name="damping_ratio",
                    auxiliary_estimate=estimate_zeta,
                    auxiliary_reference=reference_zeta,
                )
            )
    return summary, details


def _neural_steady_potential(
    prediction_z: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[float, str, str]:
    if prediction_z.ndim != 2 or not np.all(np.isfinite(prediction_z)):
        return float("nan"), "invalid rollout", ""
    physical = prediction_z * std + mean
    potential_mv = physical[:, 0] * 1000.0
    window_size = max(5, int(math.ceil(0.10 * len(potential_mv))))
    terminal = potential_mv[-window_size:]
    estimate = float(np.mean(terminal))
    terminal_span = float(np.ptp(terminal))
    plausible = -120.0 <= estimate <= -40.0
    converged = terminal_span <= 1.0
    if not plausible:
        return float("nan"), f"physiologically implausible Vss={estimate:.6g} mV", f"terminal_span={terminal_span}"
    if not converged:
        return float("nan"), f"not converged: terminal span={terminal_span:.6g} mV", f"raw_estimate={estimate}"
    return estimate, "ok", f"terminal_span={terminal_span}"


def neural_records(sim_dt: float) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    spec = SYSTEMS["neural"]
    mean = np.load(NEURAL_MEAN_PATH).astype(float)
    std = np.load(NEURAL_STD_PATH).astype(float)
    truth = np.load(NEURAL_TRUTH_PATH).astype(float)
    truth_window = max(100, int(math.ceil(0.10 * truth.shape[1])))
    reference_values = list(np.mean(truth[:, -truth_window:, 0], axis=1) * 1000.0)
    summary: list[dict[str, object]] = []
    details: list[dict[str, object]] = []

    for period, data_path in zip(spec.periods, spec.data_paths):
        coarse = np.load(BUNDLE / data_path).astype(float)
        horizon = float((coarse.shape[1] - 1) * period)
        for method in METHOD_ORDER:
            estimates: list[float] = []
            errors: list[float] = []
            path = equation_path(spec.key, method, period)
            try:
                model, path = _model(spec.key, method, period, coarse.shape[-1])
                for trajectory_index in range(len(coarse)):
                    _, prediction_z, rollout_status = _rollout(
                        model, coarse[trajectory_index, 0], horizon, sim_dt
                    )
                    if rollout_status != "complete" or not np.all(np.isfinite(prediction_z)):
                        estimate, status, note = float("nan"), rollout_status, ""
                    else:
                        estimate, status, note = _neural_steady_potential(prediction_z, mean, std)
                    error_i = _relative_error(estimate, reference_values[trajectory_index])
                    if np.isfinite(estimate):
                        estimates.append(estimate)
                        errors.append(error_i)
                    details.append(
                        make_detail_row(
                            spec.key,
                            period,
                            method,
                            trajectory_index,
                            estimate,
                            reference_values[trajectory_index],
                            error_i,
                            status,
                            note,
                        )
                    )
            except Exception as exc:
                status = f"{type(exc).__name__}: {exc}"
                for trajectory_index, reference_i in enumerate(reference_values):
                    details.append(
                        make_detail_row(
                            spec.key,
                            period,
                            method,
                            trajectory_index,
                            float("nan"),
                            reference_i,
                            float("nan"),
                            status,
                            "",
                        )
                    )
            # The old table reports a mean only when both clamp trials are valid.
            all_valid = len(estimates) == len(coarse)
            estimate = float(np.mean(estimates)) if all_valid else float("nan")
            reference = float(np.mean(reference_values))
            error = float(np.mean(errors)) if all_valid else float("nan")
            status = "ok" if all_valid else f"incomplete steady-state estimate: {len(estimates)}/{len(coarse)}"
            summary.append(
                make_summary_row(
                    spec.key,
                    period,
                    method,
                    "steady_state_potential",
                    "V_ss",
                    "mV",
                    estimate,
                    reference,
                    error,
                    len(estimates),
                    len(coarse),
                    status,
                    path,
                )
            )
    return summary, details


def make_summary_row(
    system: str,
    period: float,
    method: str,
    quantity_name: str,
    quantity_symbol: str,
    units: str,
    estimate: float,
    reference: float,
    error: float,
    success_count: int,
    total_count: int,
    status: str,
    equation_file: Path,
    auxiliary_name: str = "",
    auxiliary_estimate: float = float("nan"),
    auxiliary_reference: float = float("nan"),
) -> dict[str, object]:
    return {
        "system": system,
        "sampling_period_s": period,
        "method": method,
        "quantity_name": quantity_name,
        "quantity_symbol": quantity_symbol,
        "units": units,
        "estimated_value": estimate,
        "reference_value": reference,
        "relative_error_percent": error,
        "success_count": success_count,
        "total_count": total_count,
        "status": status,
        "equation_file": display_path(equation_file, ROOT),
        "auxiliary_name": auxiliary_name,
        "auxiliary_estimate": auxiliary_estimate,
        "auxiliary_reference": auxiliary_reference,
    }


def make_detail_row(
    system: str,
    period: float,
    method: str,
    trajectory_index: int,
    estimate: float,
    reference: float,
    error: float,
    status: str,
    note: str,
) -> dict[str, object]:
    return {
        "system": system,
        "sampling_period_s": period,
        "method": method,
        "trajectory_index": trajectory_index + 1,
        "estimated_value": estimate,
        "reference_value": reference,
        "relative_error_percent": error,
        "status": status,
        "note": note,
    }
