"""Rebuild the archived wheel-shimmy arrays from the encoder MAT recording.

Input: raw/measure1_encoder.mat (datadeg, 200 Hz). Two fixed recorded segments
are smoothed and differentiated, then jointly standardized before subsampling.
No model fitting or 80/20 split is performed here. Run --check to compare
read-only, or --output-dir NEW_PATH to save into a separate directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SYSTEM = "Wheel_shimmy"
SOURCE_NAME = "measure1_encoder.mat"
SOURCE_SHA256 = "bb6de185314a865d02cbd25849354c199089eee5a815f629a18b34a6939ee921"
RAW_DT = 0.005
SEGMENT_STARTS = (8890, 19880)
SEGMENT_LENGTH = 616
TARGETS = (("0.08", 16), ("0.095", 19), ("0.11", 22))


def build_arrays(source: Path) -> tuple[dict[str, np.ndarray], dict]:
    import scipy
    from scipy.io import loadmat
    from scipy.signal import savgol_filter

    source = checked_source(source)
    angle = np.asarray(loadmat(
        source, squeeze_me=True, variable_names=["datadeg"]
    )["datadeg"], dtype=np.float64).reshape(-1)
    segments = np.stack([
        angle[start:start + SEGMENT_LENGTH] for start in SEGMENT_STARTS
    ])
    if segments.shape != (2, SEGMENT_LENGTH) or not np.isfinite(segments).all():
        raise ValueError("Encoder segments do not match the archived experiment.")
    smooth = savgol_filter(segments, 11, 3, axis=1, mode="interp")
    velocity = savgol_filter(
        smooth, 11, 3, deriv=1, delta=RAW_DT, axis=1, mode="interp"
    )
    states = np.stack((smooth, velocity), axis=-1)
    flattened = states.reshape(-1, 2)
    mean, std = flattened.mean(axis=0), flattened.std(axis=0)
    reference = ((states - mean) / std).astype(np.float32)
    arrays = {"reference_trajectories.npy": reference}
    arrays.update({f"train_dt{label}.npy": reference[:, ::stride, :]
                   for label, stride in TARGETS})
    return arrays, {
        "scipy_version": scipy.__version__,
        "mat_variable": "datadeg",
        "raw_dt": RAW_DT,
        "segment_start_indices_zero_based": list(SEGMENT_STARTS),
        "segment_length": SEGMENT_LENGTH,
        "state_order": ["standardized_theta", "standardized_omega"],
        "savgol_window": 11,
        "savgol_polyorder": 3,
        "derivative_input": "Smoothed angle.",
        "normalization": "Pooled mean and population std of both full segments.",
        "mean_degrees_and_degrees_per_s": mean.tolist(),
        "std_degrees_and_degrees_per_s": std.tolist(),
        "coarse_strides": dict(TARGETS),
        "split": "None here. Model entries apply the chronological 80/20 split.",
        "comparison_note": "Float32 arrays agree within 1e-6, not bitwise.",
    }


def comparison_tolerance(name: str) -> tuple[float, float]:
    return 1e-6, 0.0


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

