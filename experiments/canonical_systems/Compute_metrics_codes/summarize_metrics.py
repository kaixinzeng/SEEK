"""Summarize each system's MSE, NMSE and recorded training times across seeds.

Read existing per-seed CSVs only; no model evaluation or training is performed.
By default each summary is saved beside its per-seed input CSV.
"""

import argparse
import math
from pathlib import Path
import statistics

import pandas as pd

from batch_compute_nmse import (
    PROJECT_ROOT, SYSTEM_FOLDERS, SYSTEMS, canonical_system, resolve_project_path,
)


def load_metric(input_root, system, metric):
    """Accept per-system archives or the batch scripts' results/metrics layout."""
    archive = input_root / SYSTEM_FOLDERS[system] / "metric_results" / f"{system}_{metric}.csv"
    batch = input_root / f"{metric}_results" / f"{system}_{metric}_by_dt_seed_method.csv"
    candidates = [path for path in (archive, batch) if path.is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one {metric} CSV for {system}; found {candidates}. Check --input-root.")
    frame = pd.read_csv(candidates[0], float_precision="round_trip")
    value = "training_time_seconds" if metric == "training_time" else metric
    required = ["system", "dt", "seed", "method", "status", value]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {candidates[0]}: {sorted(missing)}")
    if frame.empty or not frame["system"].eq(system).all():
        raise ValueError(f"Expected nonempty {system} records in {candidates[0]}")
    return frame, candidates[0]


def summarize_seeds(data, metric):
    """Use sample std (ddof=1), retain zero and all groups, and count invalid seeds.

    Successful finite values determine *_finite. Any successful Inf makes
    *_mean_including_inf Inf and *_std_including_inf NaN. Failed records and
    missing metric values are invalid, rather than divergent, seeds.
    """
    if metric not in ("mse", "nmse"):
        raise ValueError("Metric must be mse or nmse")
    keys = ["system", "dt", "method"]
    columns = keys + [
        f"{metric}_mean_finite", f"{metric}_std_finite",
        f"{metric}_mean_including_inf", f"{metric}_std_including_inf",
        "n_seeds", "n_finite_seeds", "n_diverged_seeds", "n_invalid_seeds",
    ]
    missing = set(keys + ["seed", "status", metric]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required per-seed columns: {sorted(missing)}")
    detail = data.copy()
    for column in ("dt", "seed", metric):
        detail[column] = pd.to_numeric(detail[column], errors="raise")
    identifiers = keys + ["seed"]
    if detail[identifiers].isna().any().any():
        raise ValueError("System, dt, method and seed must not be missing")
    if detail.duplicated(identifiers).any():
        raise ValueError("Duplicate system/dt/method/seed records would count a seed more than once")
    if (detail.loc[detail["status"] == "ok", metric] < 0).any():
        raise ValueError("Successful seed metric values must be non-negative")
    rows = []
    for key, group in detail.groupby(keys, sort=True):
        values = group.loc[group["status"] == "ok", metric].tolist()
        finite = [float(value) for value in values if math.isfinite(value)]
        n_diverged = sum(math.isinf(value) for value in values)
        mean = statistics.mean(finite) if finite else math.nan
        std = statistics.stdev(finite) if len(finite) > 1 else math.nan
        rows.append({
            **dict(zip(keys, key)),
            f"{metric}_mean_finite": mean,
            f"{metric}_std_finite": std,
            f"{metric}_mean_including_inf": math.inf if n_diverged else mean,
            f"{metric}_std_including_inf": math.nan if n_diverged else std,
            "n_seeds": len(group),
            "n_finite_seeds": len(finite),
            "n_diverged_seeds": n_diverged,
            "n_invalid_seeds": len(group) - len(finite) - n_diverged,
        })
    return pd.DataFrame(rows, columns=columns)


def summarize_training_time(data):
    """Summarize valid recorded durations independently of model MSE/NMSE."""
    keys = ["system", "dt", "method"]
    value = "training_time_seconds"
    columns = keys + [
        f"{value}_median", f"{value}_mean", f"{value}_std",
        "n_seeds", "n_valid_seeds", "n_invalid_seeds",
    ]
    missing = set(keys + ["seed", "status", value]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required per-seed columns: {sorted(missing)}")
    detail = data.copy()
    for column in ("dt", "seed", value):
        detail[column] = pd.to_numeric(detail[column], errors="raise")
    identifiers = keys + ["seed"]
    if detail[identifiers].isna().any().any():
        raise ValueError("System, dt, method and seed must not be missing")
    if detail.duplicated(identifiers).any():
        raise ValueError("Duplicate system/dt/method/seed records would count a seed more than once")
    rows = []
    for key, group in detail.groupby(keys, sort=True):
        values = group.loc[group["status"] == "ok", value].tolist()
        valid = [float(x) for x in values if math.isfinite(x) and x >= 0]
        rows.append({
            **dict(zip(keys, key)),
            f"{value}_median": statistics.median(valid) if valid else math.nan,
            f"{value}_mean": statistics.mean(valid) if valid else math.nan,
            f"{value}_std": statistics.stdev(valid) if len(valid) > 1 else math.nan,
            "n_seeds": len(group),
            "n_valid_seeds": len(valid),
            "n_invalid_seeds": len(group) - len(valid),
        })
    return pd.DataFrame(rows, columns=columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=PROJECT_ROOT,
                        help="Project root with per-system metric_results, or a batch results/metrics directory.")
    parser.add_argument("--output-dir", type=Path,
                        help="Optional new output root; defaults to saving beside each input CSV. With this option, outputs use <root>/<system folder>/metric_results/.")
    parser.add_argument("--system", action="append", type=canonical_system, choices=SYSTEMS,
                        help="Repeat to restrict systems; default: all four systems.")
    parser.add_argument("--metric", action="append", choices=["mse", "nmse", "training_time"],
                        help="Repeat to select metrics; default: MSE, NMSE and training time.")
    args = parser.parse_args()
    systems = list(dict.fromkeys(args.system or SYSTEMS))
    metrics = list(dict.fromkeys(args.metric or ("mse", "nmse", "training_time")))
    input_root = resolve_project_path(args.input_root)
    output_root = resolve_project_path(args.output_dir) if args.output_dir is not None else None
    # Read, validate and check every output before writing any summary.
    jobs = []
    for system in systems:
        for metric in metrics:
            detail, source = load_metric(input_root, system, metric)
            table = summarize_training_time(detail) if metric == "training_time" else summarize_seeds(detail, metric)
            folder = source.parent if output_root is None else output_root / SYSTEM_FOLDERS[system] / "metric_results"
            filename = f"{system}_{metric}_summary.csv"
            path = folder / filename
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite {path}; choose a new --output-dir")
            jobs.append((system, metric, table, path))
    for system, metric, table, path in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="") as stream:
            table.to_csv(stream, index=False, float_format="%.8e", na_rep="NaN")
        print(f"{system} / {metric}: {len(table)} groups; {int(table.n_seeds.sum())} seeds -> {path}")


if __name__ == "__main__":
    main()
