"""Rebuild specimen 485287282 arrays from the original Allen NWB recording.

Input: raw/specimen_485287282.nwb; sweeps 20 and 21, cropped to [1.02,1.62) s.
The recovery variable is constructed, not directly measured. Standardization
uses both full processed windows, matching the archived preprocessing.
Run --check for a read-only comparison, or --output-dir NEW_PATH to regenerate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SYSTEM = "Neural_integration"
SOURCE_NAME = "specimen_485287282.nwb"
SOURCE_SHA256 = "1cf8e22e76acc8453add680c8f6e3ef32d4883bb1406d67dcc93a6a2618ffe7c"
SOURCE_URL = "https://api.brain-map.org/api/v2/well_known_file_download/491316323"
SPECIMEN_ID = 485287282
SWEEPS = (20, 21)
SAMPLING_RATE = 200000.0
RAW_DT = 1.0 / SAMPLING_RATE
TARGETS = (("0.01", 2000), ("0.015", 3000), ("0.020", 4000))


def build_arrays(source: Path) -> tuple[dict[str, np.ndarray], dict]:
    import h5py
    import scipy
    from scipy.signal import savgol_filter

    source = checked_source(source)
    trajectories, current_levels = [], []
    with h5py.File(source, "r") as handle:
        if int(handle["general/aibs_specimen_id"][()]) != SPECIMEN_ID:
            raise ValueError("The NWB specimen does not match the current experiment.")
        for sweep_number in SWEEPS:
            group = handle[f"epochs/Sweep_{sweep_number}"]
            response, stimulus = group["response/timeseries"], group["stimulus/timeseries"]
            rate = float(stimulus["starting_time"].attrs["rate"])
            if rate != SAMPLING_RATE:
                raise ValueError(f"Unexpected sampling rate: {rate}")
            # This exact legacy NWB stores SI values with unit conversion 1.
            if any(float(series["data"].attrs["conversion"]) != 1.0
                   for series in (response, stimulus)):
                raise ValueError("Unexpected NWB conversion; do not silently rescale.")
            start, stop = round(1.02 * rate), round(1.62 * rate)
            voltage = response["data"][start:stop].astype(np.float64)
            current = stimulus["data"][start:stop].astype(np.float64)
            if voltage.shape != (120000,) or current.shape != voltage.shape:
                raise ValueError("The selected NWB window is incomplete.")
            current_value = float(current.mean())
            current_levels.append(current_value)
            # Legacy int(0.005 / RAW_DT) truncates to 999, not a rounded 1001.
            smooth = savgol_filter(voltage, 999, 3, delta=RAW_DT, mode="interp")
            derivative = savgol_filter(
                voltage, 999, 3, deriv=1, delta=RAW_DT, mode="interp"
            )
            recovery = smooth - smooth**3 / 3.0 - derivative + current_value
            recovery = savgol_filter(recovery, 51, 3, delta=RAW_DT, mode="interp")
            trajectories.append(np.column_stack((
                smooth, recovery, np.full_like(smooth, current_value)
            )))
    states = np.stack(trajectories)
    if not np.isfinite(states).all():
        raise ValueError("Non-finite processed neuronal states.")
    flattened = states.reshape(-1, 3)
    mean = flattened.mean(axis=0)
    std = flattened.std(axis=0) + 1e-12
    # Normalize at float64 precision BEFORE the raw/normalized float32 exports.
    normalized = (states - mean) / std
    arrays = {
        f"specimen_{SPECIMEN_ID}_raw.npy": states.astype(np.float32),
        f"specimen_{SPECIMEN_ID}_mean.npy": mean,
        f"specimen_{SPECIMEN_ID}_std.npy": std,
    }
    arrays.update({
        f"train_dt{label}.npy": normalized[:, ::stride, :].astype(np.float32)
        for label, stride in TARGETS
    })
    return arrays, {
        "scipy_version": scipy.__version__,
        "h5py_version": h5py.__version__,
        "source_url": SOURCE_URL,
        "specimen_id": SPECIMEN_ID,
        "sweeps": list(SWEEPS),
        "sampling_rate_hz": SAMPLING_RATE,
        "window_seconds_end_exclusive": [1.02, 1.62],
        "current_levels_A": current_levels,
        "state_order_before_normalization": ["V_volts", "constructed_W", "I_amperes"],
        "voltage_savgol_window": 999,
        "recovery_savgol_window": 51,
        "savgol_polyorder": 3,
        "derivative_input": "Original voltage, not the smoothed voltage.",
        "recovery_definition": "W = V_smooth - V_smooth**3/3 - dV_dt + I",
        "normalization": "Pooled mean and population std (+1e-12) of both full windows.",
        "raw_filename_note": "The raw.npy export contains processed unstandardized states, not the original NWB.",
        "coarse_strides": dict(TARGETS),
        "test_reference": "train_dt0.01.npy (the benchmark grid, not the 200-kHz acquisition grid)",
        "split": "None here. Model entries apply the chronological 80/20 split.",
    }


def comparison_tolerance(name: str) -> tuple[float, float]:
    if name.startswith("train_dt"):
        return 0.0, 0.0
    if name.endswith("_raw.npy"):
        return 2e-7, 0.0
    return 1e-15, 1e-8


def checked_source(path: Path) -> Path:
    """Accept only the traced source file for this archived experiment."""
    path = path.resolve()
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Source checksum mismatch: {path}")
    return path


def compare_arrays(arrays: dict[str, np.ndarray], reference: Path) -> dict:
    """Compare every regenerated array without modifying the archive."""
    checks = {}
    for name, value in arrays.items():
        target = np.load(reference / name, allow_pickle=False)
        atol, rtol = comparison_tolerance(name)
        compatible = value.shape == target.shape and value.dtype == target.dtype
        finite = bool(np.isfinite(value).all() and np.isfinite(target).all())
        difference = (
            float(np.max(np.abs(value.astype(float) - target.astype(float))))
            if compatible else None
        )
        checks[name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "exact": bool(compatible and np.array_equal(value, target)),
            "max_absolute_difference": difference,
            "absolute_tolerance": atol,
            "relative_tolerance": rtol,
            "passed": bool(compatible and finite and np.allclose(
                value, target, atol=atol, rtol=rtol, equal_nan=False
            )),
        }
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "raw" / SOURCE_NAME,
                        help="Traced source file; its SHA-256 must match.")
    parser.add_argument("--check", action="store_true",
                        help="Compare with archived arrays; do not change them.")
    parser.add_argument("--reference-dir", type=Path, default=HERE,
                        help="Directory of archived arrays for --check.")
    parser.add_argument("--output-dir", type=Path,
                        help="New directory for regenerated arrays and a JSON report.")
    args = parser.parse_args()
    if not args.check and args.output_dir is None:
        parser.print_help()
        return
    if args.output_dir is not None and args.output_dir.exists():
        parser.error("--output-dir must not already exist; archives are never overwritten.")
    arrays, details = build_arrays(args.source)
    report = {
        "system": SYSTEM,
        "source_file": SOURCE_NAME,
        "source_sha256": SOURCE_SHA256,
        "numpy_version": np.__version__,
        "processing": details,
        "arrays": {name: {"shape": list(a.shape), "dtype": str(a.dtype)}
                   for name, a in arrays.items()},
        "checks": compare_arrays(arrays, args.reference_dir) if args.check else {},
    }
    print(json.dumps(report, indent=2))
    if args.check and not all(c["passed"] for c in report["checks"].values()):
        raise SystemExit("Reconstruction differs from the archive beyond the stated tolerances.")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        for name, value in arrays.items():
            np.save(args.output_dir / name, value, allow_pickle=False)
        (args.output_dir / "preparation_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(f"Saved {len(arrays)} arrays to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

