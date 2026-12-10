"""Rebuild the current single-trajectory flag arrays from the position MAT file.

Input: raw/preprocessed_data.mat, containing one normalized tracking record
from tracking.csv. This does not rerun video tracking. After a 3-s crop, use
454 points for subsampling and 451 points for the test reference.
Run --check read-only, or --output-dir NEW_PATH to save regenerated arrays.
Use preprocess_tracking.m to reconstruct the MAT from the bundled tracking
CSV. A regenerated MAT is accepted only if its single record and all seven
numeric fields match the checksum-validated reference within 1e-10.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SYSTEM = "Inverted_Flag"
SOURCE_NAME = "preprocessed_data.mat"
SOURCE_SHA256 = "91277281da899decd19aef0a8ad2466fca970ff15f7cafbced8717f63a617107"
RAW_DT = 1.0 / 30.0
CROP_START_SECONDS = 3
SOURCE_LENGTH = 454
REFERENCE_LENGTH = 451
TARGETS = (("0.1", 3), ("0.1666", 5), ("0.2", 6))


def build_arrays(source: Path) -> tuple[dict[str, np.ndarray], dict]:
    import scipy
    from scipy.io import loadmat

    source = checked_source(source)
    records = np.ravel(loadmat(
        source, squeeze_me=True, struct_as_record=False,
        variable_names=["train_data"]
    )["train_data"])
    if records.size != 1:
        raise ValueError("Expected one tracking record.")
    record = records[0]
    x = np.asarray(record.x, dtype=np.float64).ravel()
    y = np.asarray(record.y, dtype=np.float64).ravel()
    states = np.column_stack((
        x[:-1], np.diff(x) / RAW_DT, y[:-1], np.diff(y) / RAW_DT
    ))
    start = round(CROP_START_SECONDS / RAW_DT)
    selected = states[start:start + SOURCE_LENGTH][None]
    if selected.shape != (1, SOURCE_LENGTH, 4):
        raise ValueError("The tracking record does not cover the required window.")
    if not np.isfinite(selected).all():
        raise ValueError("Non-finite flag states.")
    arrays = {"reference_trajectory.npy": selected[:, :REFERENCE_LENGTH, :]}
    arrays.update({f"train_dt{label}.npy": selected[:, ::stride, :]
                   for label, stride in TARGETS})
    return arrays, {
        "scipy_version": scipy.__version__,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "input_stage": "Previously tracked and normalized video positions.",
        "raw_dt": RAW_DT,
        "state_order": ["x", "dx_dt", "y", "dy_dt"],
        "derivative": "Forward difference; drop the last position sample.",
        "tracking_csv": "tracking.csv",
        "crop_start_seconds": CROP_START_SECONDS,
        "source_window_length": SOURCE_LENGTH,
        "current_trajectory_count": 1,
        "reference_length": REFERENCE_LENGTH,
        "coarse_strides": dict(TARGETS),
        "coarse_actual_intervals_s": {
            label: stride * RAW_DT for label, stride in TARGETS
        },
        "interval_note": "The archived label 0.1666 denotes a 5-frame stride (1/6 s).",
        "window_note": "The 0.1-s source has 152 points, including 15.1 s; the reference ends at 15.0 s.",
        "split": "None here. Model entries apply the chronological 80/20 split.",
    }


def comparison_tolerance(name: str) -> tuple[float, float]:
    return 0.0, 0.0


def checked_source(path: Path) -> Path:
    """Accept the exact source or a numerically verified rebuilt MATLAB file."""
    path = path.resolve()
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SOURCE_SHA256:
        # MAT headers contain timestamps, so rebuilt files have a new hash.
        # Validate every numeric field; never disable source checks wholesale.
        from scipy.io import loadmat

        reference = HERE / "raw" / SOURCE_NAME
        if hashlib.sha256(reference.read_bytes()).hexdigest() != SOURCE_SHA256:
            raise ValueError("Source checksum mismatch: the bundled reference changed.")
        try:
            options = dict(squeeze_me=True, struct_as_record=False,
                           variable_names=["train_data"])
            actual = np.ravel(loadmat(path, **options)["train_data"])
            expected = np.ravel(loadmat(reference, **options)["train_data"])
            fields = ["time_int", "x", "y", "dx", "dy", "ddx", "ddy"]
            if len(actual) != 1 or len(expected) != 1:
                raise ValueError("Expected one tracking record.")
            left, right = actual[0], expected[0]
            if set(left._fieldnames) != set(fields):
                raise ValueError("Unexpected MAT fields.")
            for field in fields:
                a, b = np.asarray(getattr(left, field)), np.asarray(getattr(right, field))
                if (a.shape != b.shape or a.dtype != b.dtype
                        or not np.isfinite(a).all()
                        or not np.allclose(a, b, atol=1e-10, rtol=0)):
                    raise ValueError(f"Numeric contents differ: {field}")
        except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            raise ValueError(f"Source checksum mismatch and MAT content check failed: {path}") from exc
    return path


def compare_arrays(arrays: dict[str, np.ndarray], reference: Path,
                   *, rebuilt_mat: bool = False) -> dict:
    """Compare every regenerated array without modifying the archive."""
    checks = {}
    for name, value in arrays.items():
        target = np.load(reference / name, allow_pickle=False)
        atol, rtol = comparison_tolerance(name)
        if rebuilt_mat:
            atol = 1e-11  # MATLAB CSV preprocessing can differ at roundoff level.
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
                        help="Archived MAT or a rebuilt MAT with verified numeric contents.")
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
        "source_file": args.source.name,
        "source_sha256": details["source_sha256"],
        "archived_source_sha256": SOURCE_SHA256,
        "source_verification": ("exact_file" if details["source_sha256"] == SOURCE_SHA256
                                else "single_record_numerically_verified"),
        "numpy_version": np.__version__,
        "processing": details,
        "arrays": {name: {"shape": list(a.shape), "dtype": str(a.dtype)}
                   for name, a in arrays.items()},
        "checks": compare_arrays(arrays, args.reference_dir,
                                 rebuilt_mat=details["source_sha256"] != SOURCE_SHA256)
                  if args.check else {},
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

