"""Rebuild the archived pendulum arrays from tracked bounding boxes.

Input: raw/all_boxes.dat, the original trusted NumPy pickle of (x, y, w, h).
This starts from existing video tracking, not from video frames. The checksum
is verified before unpickling. The legacy CSV rounding and first-row omission
are deliberately retained, so coarse arrays start one reference frame later.
Run --check for a read-only comparison, or --output-dir NEW_PATH to regenerate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle

import numpy as np

HERE = Path(__file__).resolve().parent
SYSTEM = "Pendulum"
SOURCE_NAME = "all_boxes.dat"
SOURCE_SHA256 = "4e089377c0c335db0d7912f1af0ef346de96a43cbabd3ca6aec2c1a7493cca92"
RAW_DT = 1.0 / 120.0
TARGETS = (("0.1", 12), ("0.2", 24), ("0.3", 36))


def build_arrays(source: Path) -> tuple[dict[str, np.ndarray], dict]:
    source = checked_source(source)
    # Only the exact bundled, checksum-validated pickle may be deserialized.
    with source.open("rb") as stream:
        boxes = np.asarray(pickle.load(stream), dtype=np.float64)
    if boxes.shape != (1579, 4) or not np.isfinite(boxes).all():
        raise ValueError(f"Unexpected tracked boxes: {boxes.shape}")
    theta = np.array([
        math.atan((x + width / 2.0 - 227.0) / (y + height / 2.0 - 20.0))
        for x, y, width, height in boxes
    ])
    times = np.arange(0, len(boxes) * RAW_DT, RAW_DT)
    theta, times = theta[140:-130], times[140:-130]
    # Same second-order, nonuniform-grid central difference as the old pipeline.
    omega = np.gradient(theta, times, edge_order=2)
    reference = np.column_stack((theta[2:-2], omega[2:-2]))[None]
    arrays = {"reference_trajectory.npy": reference}
    for label, stride in TARGETS:
        # Headerless CSV had 8 decimal places; the later reader skipped row 0.
        arrays[f"train_dt{label}.npy"] = np.round(reference[:, 1::stride, :], 8)
    return arrays, {
        "input_stage": "Tracked video bounding boxes; video tracking is not rerun.",
        "state_order": ["theta_rad", "omega_rad_per_s"],
        "raw_dt": RAW_DT,
        "suspension_pixel": [227, 20],
        "crop_start_frames": 140,
        "crop_end_frames": 130,
        "derivative": "Second-order finite difference on the recorded time grid.",
        "derivative_edge_trim_each_side": 2,
        "coarse_reference_start_index": 1,
        "coarse_round_decimal_places": 8,
        "coarse_strides": dict(TARGETS),
        "split": "None here. Model entries apply the chronological 80/20 split.",
    }


def comparison_tolerance(name: str) -> tuple[float, float]:
    return (1e-12, 0.0) if name == "reference_trajectory.npy" else (0.0, 0.0)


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

