import argparse
import json
import math
from pathlib import Path

import pandas as pd
import yaml

from batch_compute_nmse import (
    DEFAULT_RESULTS_ROOT, METHOD_LAYOUTS, SYSTEMS, discover_seed_jobs,
    numeric_suffix, seed_results, validate_selection, prepare_output_directory,
    write_csv_new, report_errors, canonical_system, summarize_metric,
)


ROOT = Path(__file__).resolve().parent
TIME_FIELD = "total_elapsed_seconds"
PSE_TIME_FIELD = "all_dimensions_train_time_cost_seconds"
SEEK_TIME_FIELD = "training_seconds"


def time_file_for_seed(method, seed_path):
    """Return the single result file that contains this method's train time."""
    if method == "SEEK":
        candidates = [seed_path] if seed_path.is_file() and seed_path.suffix.lower() == ".json" else []
    elif method == "EQL":
        candidates = list(seed_path.rglob("tune_best_params.json"))
    elif method == "PSE":
        candidates = list(seed_path.rglob("*_all_result.yaml"))
    else:
        # ``params.json`` is written directly in each PySR/WSINDy/SINDy seed folder.
        candidates = [seed_path / "params.json"]

    candidates = [path for path in candidates if path.is_file()]
    if not candidates:
        return None
    if seed_path.is_file():
        return candidates[0]
    return min(candidates, key=lambda p: (len(p.relative_to(seed_path).parts), str(p)))


def discover_jobs(results_root, systems, methods, dts=None, seeds=None):
    """Return saved training-time records using the shared result discovery."""
    return [(system, dt, seed, method, time_file_for_seed(method, seed_path))
            for system, dt, seed, method, seed_path
            in discover_seed_jobs(results_root, systems, methods, dts, seeds)]


def read_training_time(method, time_file):
    if time_file is None:
        raise FileNotFoundError("No training-time result file found")
    with time_file.open(encoding="utf-8-sig") as handle:
        values = yaml.safe_load(handle) if method == "PSE" else json.load(handle)
    if method == "PSE":
        field = PSE_TIME_FIELD
    elif method == "SEEK":
        field = SEEK_TIME_FIELD
    else:
        field = TIME_FIELD
    value = values[field]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and non-negative, got {value!r}")
    return float(value)


def evaluate_job(job):
    system, dt, seed, method, time_file = job
    row = {"system": system, "dt": dt, "seed": seed, "method": method}
    try:
        row.update(status="ok", training_time_seconds=read_training_time(method, time_file), error="")
    except Exception as exc:
        row.update(status="error", training_time_seconds=float("nan"), error=f"{type(exc).__name__}: {exc}")
    return row


def main():
    parser = argparse.ArgumentParser(description="Traverse result folders and summarize training time for every dt and seed.")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT,
                        help="Method result directories (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT.parent / "results" / "metrics" / "training_time_results")
    parser.add_argument("--system", action="append", type=canonical_system, choices=SYSTEMS, help="Repeat to restrict systems; limit_cycle is an alias for limit_cyc; default: all.")
    parser.add_argument("--method", action="append", choices=list(METHOD_LAYOUTS), help="Repeat to restrict methods; default: all.")
    parser.add_argument("--dt", action="append", type=float, help="Repeat to select training intervals; default: all saved intervals.")
    parser.add_argument("--seed", action="append", type=int, help="Repeat to select seeds; default: all saved seeds.")
    args = parser.parse_args()

    jobs = discover_jobs(args.results_root, args.system or list(SYSTEMS), args.method or list(METHOD_LAYOUTS), args.dt, args.seed)
    validate_selection(jobs, args)
    args.output_dir = prepare_output_directory(args.output_dir, "training_time", jobs)

    detail = pd.DataFrame([evaluate_job(job) for job in jobs])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "training_time_by_system_dt_seed_method.csv"
    write_csv_new(detail, detail_path)

    summary = summarize_metric(detail, "training_time_seconds", include_median=True)
    summary_path = args.output_dir / "training_time_summary_by_system_dt_method.csv"
    write_csv_new(summary, summary_path)

    for system, system_detail in detail.groupby("system", sort=True):
        system_detail_path = args.output_dir / f"{system}_training_time_by_dt_seed_method.csv"
        write_csv_new(system_detail, system_detail_path)
        system_summary_path = args.output_dir / f"{system}_training_time_summary_by_dt_method.csv"
        write_csv_new(summary[summary["system"] == system], system_summary_path)
        print(f"{system} per-seed results: {system_detail_path}")
        print(f"{system} summary: {system_summary_path}")

    print(f"Processed {len(detail)} seed folders: {(detail.status == 'ok').sum()} succeeded.")
    print(f"Per-seed results: {detail_path}")
    print(f"Summary: {summary_path}")
    report_errors(detail, "training_time_seconds")


if __name__ == "__main__":
    main()
