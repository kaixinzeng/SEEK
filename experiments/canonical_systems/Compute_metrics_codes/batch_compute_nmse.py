import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from compute_nmse import (
    compute_nmse,
    create_learned_model,
    load_state_data,
    load_true_derivative_data,
    parse_and_prepare_equations,
)
from compute_mse import build_eval_grid


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DEFAULT_RESULTS_ROOT = PROJECT_ROOT
METHOD_LAYOUTS = {
    "SEEK": ("SEEK", {"duffing": "duffing", "fixed_point": "fixed_point", "limit_cyc": "limit_cyc", "vanderpol": "vanderpol"}),
    "PSE": ("PSE", {"duffing": "duffing_pse", "fixed_point": "fixed_pse", "limit_cyc": "limit_cyc_pse", "vanderpol": "vdp_pse"}),
    "PySR": ("PySR", {"duffing": "duffing", "fixed_point": "fixed_point", "limit_cyc": "limit_cyc", "vanderpol": "vanderpol"}),
    "SINDy": ("sindy", {"duffing": "duffing", "fixed_point": "fixed_point", "limit_cyc": "limit_cycle", "vanderpol": "vanderpol"}),
    "WSINDy": ("wsindy", {"duffing": "duffing", "fixed_point": "fixed_point", "limit_cyc": "limit_cyc", "vanderpol": "vdp"}),
    "EQL": ("EQL", {"duffing": "duffing", "fixed_point": "fixed_point", "limit_cyc": "limit_cyc", "vanderpol": "vanderpol"}),
}
SYSTEM_FOLDERS = {
    "duffing": "Duffing", "fixed_point": "Fixed point",
    "limit_cyc": "Limit Cycle", "vanderpol": "Vanderpol",
}
SYSTEMS = tuple(SYSTEM_FOLDERS)
METHOD_FOLDERS = {name: name for name in METHOD_LAYOUTS}


def canonical_system(name):
    return "limit_cyc" if name == "limit_cycle" else name


def parse_evaluation_durations(specifications):
    """Parse repeated ``SYSTEM=DURATION`` batch CLI values."""
    durations = {}
    for specification in specifications or []:
        if "=" not in specification:
            raise ValueError(
                f"Invalid --evaluation-duration {specification!r}; expected SYSTEM=DURATION, e.g. duffing=6"
            )
        system, duration_text = specification.split("=", 1)
        system = canonical_system(system.strip())
        if system not in SYSTEMS:
            raise ValueError(f"Unknown system {system!r} in --evaluation-duration")
        if system in durations:
            raise ValueError(f"Duplicate --evaluation-duration for system {system!r}")
        try:
            duration = float(duration_text)
        except ValueError as exc:
            raise ValueError(f"Invalid duration {duration_text!r} for system {system!r}") from exc
        if not np.isfinite(duration) or duration < 0:
            raise ValueError("--evaluation-duration values must be non-negative")
        durations[system] = duration
    return durations


def numeric_suffix(name, prefix):
    number = r"(?:\d+(?:\.\d*)?|\.\d+)"
    match = re.fullmatch(rf"{re.escape(prefix)}({number})", name)
    return float(match.group(1)) if match else None


def discover_datasets(dataset_root):
    """Find one held-out state/derivative pair per canonical system.

    Current layout: PROJECT/<system folder>/data/*_test_*.npy. Legacy
    dataset/<system> directories remain accepted. Training arrays and result
    arrays are never scanned as candidate test datasets.
    """
    dataset_root = resolve_project_path(dataset_root)
    datasets = {}
    for system, folder in SYSTEM_FOLDERS.items():
        candidates = []
        directories = [dataset_root/folder/"data", dataset_root/system,
                       dataset_root/"dataset"/system]
        if dataset_root.name.lower() == folder.lower():
            directories.append(dataset_root/"data")
        if dataset_root.name == "data" and dataset_root.parent.name.lower() == folder.lower():
            directories.append(dataset_root)
        for directory in dict.fromkeys(directories):
            if not directory.is_dir():
                continue
            for state_path in directory.glob("*_test_*.npy"):
                if state_path.name.endswith("_derivative.npy") or re.search(r"_dt[0-9.]+\.npy$", state_path.name):
                    continue
                derivative = state_path.with_name(state_path.stem+"_derivative.npy")
                if derivative.is_file():
                    candidates.append((state_path.resolve(), derivative.resolve()))
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) > 1:
            raise ValueError(f"Multiple held-out test pairs for {system}: {candidates}")
        if candidates:
            datasets[system] = candidates[0]
    return datasets



def resolve_project_path(path):
    """Resolve explicit paths normally; absolute defaults already use PROJECT_ROOT."""
    return Path(path).expanduser().resolve()


def discover_seed_jobs(results_root, systems, methods, dts=None, seeds=None):
    """Discover current system-first results, with legacy method-first fallback."""
    results_root = resolve_project_path(results_root)
    jobs = []
    for system in map(canonical_system, systems):
        if system not in SYSTEM_FOLDERS:
            raise ValueError(f"Unknown system: {system}")
        for method in methods:
            if method not in METHOD_LAYOUTS:
                raise ValueError(f"Unknown method: {method}")
            old_method, aliases = METHOD_LAYOUTS[method]
            current = results_root/SYSTEM_FOLDERS[system]/"results"/METHOD_FOLDERS[method]
            legacy = results_root/old_method/aliases[system]
            # Prefer current data if a project contains both layouts.
            method_root = current if current.is_dir() else legacy
            if not method_root.is_dir():
                continue
            for dt_dir in sorted(method_root.iterdir()):
                dt = numeric_suffix(dt_dir.name, "dt") if dt_dir.is_dir() else None
                if dt is None or dt <= 0:
                    continue
                if dts is not None and not any(np.isclose(dt, value, rtol=0, atol=1e-12) for value in dts):
                    continue
                for seed, seed_path in seed_results(dt_dir):
                    if seeds is None or seed in seeds:
                        jobs.append((system, dt, seed, method, seed_path.resolve()))
    jobs.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    keys = [row[:4] for row in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate results for the same system, dt, seed and method")
    return jobs


def validate_selection(jobs, args):
    """Explicit selectors must match something; never silently omit a choice."""
    if args.dt and any(not np.isfinite(value) or value <= 0 for value in args.dt):
        raise ValueError("--dt values must be positive and finite")
    if args.seed and any(value < 0 for value in args.seed):
        raise ValueError("--seed values must be non-negative")
    if not jobs:
        raise ValueError("No matching saved results. Check --results-root, --system, --method, --dt and --seed")
    for name, column in (("system", 0), ("method", 3), ("dt", 1), ("seed", 2)):
        for requested in getattr(args, name) or []:
            found = any(np.isclose(row[column], requested, rtol=0, atol=1e-12)
                        if name == "dt" else row[column] == requested for row in jobs)
            if not found:
                raise ValueError(f"No saved results match the explicit --{name} {requested} filter")


def prepare_output_directory(output_dir, metric, jobs, include_summary=True):
    """Check only the files this batch will write before evaluating models.

    MSE/NMSE batches write details only. The default retains compatibility
    with the training-time batch, which also writes its own summaries.
    """
    output_dir = resolve_project_path(output_dir)
    names = [f"{metric}_by_system_dt_seed_method.csv"]
    if include_summary:
        names.append(f"{metric}_summary_by_system_dt_method.csv")
    for system in sorted({row[0] for row in jobs}):
        names.append(f"{system}_{metric}_by_dt_seed_method.csv")
        if include_summary:
            names.append(f"{system}_{metric}_summary_by_dt_method.csv")
    existing = [str(output_dir/name) for name in names if (output_dir/name).exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing metric files; choose a new --output-dir: " + ", ".join(existing))
    return output_dir


def write_csv_new(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as stream:
        frame.to_csv(stream, index=False, float_format="%.8e")


def summarize_metric(detail, metric, include_median=False):
    """Summarize successful finite seed metrics, with sample std (ddof=1).

    Counts partition all rows: n_total = n_finite + n_nonfinite + n_error.
    n_nonfinite counts successful evaluations returning Inf/NaN; n_error
    counts other statuses. Zero is finite. valid_rate is a trajectory-level
    fraction and is reported separately, never used as a seed success rate.
    """
    keys = ["system", "dt", "method"]
    required = keys + ["seed", "status", metric]
    missing = set(required) - set(detail.columns)
    if missing:
        raise ValueError(f"Missing metric columns: {sorted(missing)}")
    if detail.duplicated(keys + ["seed"]).any():
        raise ValueError("Duplicate metric rows for the same system, dt, method and seed")
    rows = []
    for key, group in detail.groupby(keys, sort=True, dropna=False):
        values = pd.to_numeric(group[metric], errors="coerce")
        ok = group["status"].eq("ok")
        finite = ok & np.isfinite(values)
        selected = values[finite]
        row = dict(zip(keys, key))
        row.update({
            f"{metric}_mean": float(selected.mean()),
            f"{metric}_std": float(selected.std(ddof=1)),
            "n_total": len(group),
            "n_finite": int(finite.sum()),
            "n_nonfinite": int((ok & ~np.isfinite(values)).sum()),
            "n_error": int((~ok).sum()),
        })
        if include_median:
            row[f"{metric}_median"] = float(selected.median())
        if "valid_rate" in group:
            row["valid_rate_mean"] = float(pd.to_numeric(group.loc[ok, "valid_rate"], errors="coerce").mean())
        rows.append(row)
    return pd.DataFrame(rows)


def report_errors(detail, metric):
    errors = detail[detail["status"] != "ok"]
    invalid = detail[(detail["status"] == "ok") & ~np.isfinite(pd.to_numeric(detail[metric], errors="coerce"))]
    print(f"Recorded errors: {len(errors)}; nonfinite {metric} rows: {len(invalid)}.")
    if len(errors):
        print("Error details are retained in the CSV error column.")
        raise SystemExit(1)


def equation_files_for_seed(seed_dir):
    """Pick one usable equation source, including a SEEK seed JSON record."""
    if seed_dir.is_file():
        return seed_dir if seed_dir.suffix.lower() == ".json" else None

    preferred = ["equations.txt", "eql_equations.txt", "model_equations.txt"]
    for filename in preferred:
        candidates = list(seed_dir.rglob(filename))
        if candidates:
            return min(candidates, key=lambda p: (len(p.relative_to(seed_dir).parts), str(p)))
    # PSE writes names such as '=duffing_10_all_result_equations.txt'.
    candidates = list(seed_dir.rglob("*equations.txt"))
    return min(candidates, key=lambda p: (len(p.relative_to(seed_dir).parts), str(p))) if candidates else None


def seed_results(dt_dir):
    """Yield ``(seed, path)`` for directory-based and JSON-file seed results."""
    for path in dt_dir.iterdir():
        if path.is_dir():
            seed = numeric_suffix(path.name, "seed")
        elif path.is_file() and path.suffix.lower() == ".json":
            seed = numeric_suffix(path.stem, "seed")
        else:
            seed = None
        if seed is not None and seed.is_integer():
            yield int(seed), path


def discover_jobs(results_root, systems, methods, dts=None, seeds=None):
    """Return equation jobs; retain incomplete seed folders as explicit errors."""
    return [(system, dt, seed, method, equation_files_for_seed(seed_path))
            for system, dt, seed, method, seed_path
            in discover_seed_jobs(results_root, systems, methods, dts, seeds)]


def evaluate_job(job, datasets, max_traj, eval_dt, horizon):
    system, dt, seed, method, equation_file = job
    row = {
        "system": system,
        "dt": dt,
        "seed": seed,
        "method": method,
        "eval_dt": eval_dt,
        "horizon": horizon,
    }
    data_paths = datasets.get(system)
    if data_paths is None:
        row.update(status="missing_dataset", nmse=np.nan, valid_rate=0.0, n_trajectories=0, error=f"No complete test dataset for {system}")
        return row
    try:
        if equation_file is None:
            raise FileNotFoundError("No equation file found in the saved seed result")
        state_data = load_state_data(data_paths[0], max_traj=max_traj)
        derivative_data = load_true_derivative_data(data_paths[1], dim=state_data.shape[2], max_traj=max_traj)
        if state_data.shape != derivative_data.shape:
            raise ValueError(f"state shape {state_data.shape} != derivative shape {derivative_data.shape}")
        _, num_steps, dim = state_data.shape
        t_eval = build_eval_grid(num_steps, eval_dt, horizon)
        state_data = state_data[:, : len(t_eval), :]
        derivative_data = derivative_data[:, : len(t_eval), :]
        row["horizon"] = float(t_eval[-1])
        model = create_learned_model(parse_and_prepare_equations(equation_file, state_data.shape[2]))
        values = []
        for x_traj, y_true in zip(state_data, derivative_data):
            prediction = np.asarray([model(t * eval_dt, x) for t, x in enumerate(x_traj)], dtype=float)
            values.append(compute_nmse(y_true, prediction) if prediction.shape == y_true.shape and np.all(np.isfinite(prediction)) else np.inf)
        values = np.asarray(values, dtype=float)
        values[~np.isfinite(values)] = np.inf
        finite_values = values[np.isfinite(values)]
        row.update(status="ok", nmse=float(np.mean(values)), valid_rate=float(len(finite_values) / len(values)), n_trajectories=len(values), error=(f"{len(values)-len(finite_values)} of {len(values)} trajectories produced nonfinite derivatives/metrics" if len(finite_values) < len(values) else ""))
    except Exception as exc:  # Preserve the rest of a long batch if one result is malformed.
        row.update(status="error", nmse=np.nan, valid_rate=0.0, n_trajectories=0, error=f"{type(exc).__name__}: {exc}")
    return row


def main():
    parser = argparse.ArgumentParser(description="Traverse result folders and calculate derivative NMSE for every dt and seed.")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT,
                        help="Method result directories (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "metrics" / "nmse_results")
    parser.add_argument("--system", action="append", type=canonical_system, choices=SYSTEMS, help="Repeat to restrict systems; limit_cycle is accepted as an alias for limit_cyc; default: all.")
    parser.add_argument("--method", action="append", choices=list(METHOD_LAYOUTS), help="Repeat to restrict methods; default: all.")
    parser.add_argument("--eval-dt", type=float, default=0.01,
                        help="Common held-out test sampling step, used for time-dependent equations.")
    parser.add_argument("--evaluation-duration", action="append", default=[], metavar="SYSTEM=DURATION",
                        help="Per-system physical test duration, e.g. --evaluation-duration duffing=6. Repeat as needed; default per system: complete trajectory.")
    parser.add_argument("--max-traj", type=int, default=None)
    parser.add_argument("--dt", action="append", type=float, help="Repeat to select training intervals; default: all saved intervals.")
    parser.add_argument("--seed", action="append", type=int, help="Repeat to select seeds; default: all saved seeds.")
    args = parser.parse_args()
    if not np.isfinite(args.eval_dt) or args.eval_dt <= 0:
        parser.error("--eval-dt must be positive and finite")
    if args.max_traj is not None and args.max_traj < 1:
        parser.error("--max-traj must be positive")

    systems = args.system or list(SYSTEMS)
    methods = args.method or list(METHOD_LAYOUTS)
    evaluation_durations = parse_evaluation_durations(args.evaluation_duration)
    datasets = discover_datasets(args.dataset_root)
    jobs = discover_jobs(args.results_root, systems, methods, args.dt, args.seed)
    validate_selection(jobs, args)
    args.output_dir = prepare_output_directory(args.output_dir, "nmse", jobs, include_summary=False)

    rows = [
        evaluate_job(job, datasets, args.max_traj, args.eval_dt, evaluation_durations.get(job[0]))
        for job in tqdm(jobs, desc="NMSE files")
    ]
    detail = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "nmse_by_system_dt_seed_method.csv"
    write_csv_new(detail, detail_path)

    for system, system_detail in detail.groupby("system", sort=True):
        system_detail_path = args.output_dir / f"{system}_nmse_by_dt_seed_method.csv"
        write_csv_new(system_detail, system_detail_path)
        print(f"{system} per-seed results: {system_detail_path}")

    print(f"Processed {len(detail)} equation files: {(detail.status == 'ok').sum()} succeeded.")
    print(f"Per-seed results: {detail_path}")
    report_errors(detail, "nmse")


if __name__ == "__main__":
    main()
