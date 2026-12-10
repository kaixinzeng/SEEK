import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from batch_compute_nmse import (
    DEFAULT_RESULTS_ROOT, METHOD_LAYOUTS, SYSTEMS, discover_jobs, discover_datasets,
    parse_evaluation_durations, validate_selection, prepare_output_directory,
    write_csv_new, report_errors, canonical_system,
)
from compute_mse import (
    build_eval_grid,
    create_learned_model,
    load_true_data,
    parse_and_prepare_equations,
    simulate_trajectory,
)
ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent


def discover_rollout_datasets(dataset_root):
    """Return full held-out state arrays using the shared canonical layout."""
    return {system: paths[0] for system, paths in discover_datasets(dataset_root).items()}


def evaluate_job(job, datasets, max_traj, eval_dt, horizon, max_abs):
    system, dt, seed, method, equation_file = job
    row = {
        "system": system,
        "dt": dt,
        "seed": seed,
        "method": method,
        "eval_dt": eval_dt,
        "horizon": horizon,
    }
    true_data_path = datasets.get(system)
    if true_data_path is None:
        row.update(status="missing_dataset", mse=np.nan, valid_rate=0.0, n_trajectories=0, error=f"No complete test dataset for {system}")
        return row
    try:
        if equation_file is None:
            raise FileNotFoundError("No equation file found in the saved seed result")
        true_data = load_true_data(true_data_path, max_traj=max_traj)
        _, num_steps, dim = true_data.shape
        dense_t_eval = build_eval_grid(num_steps, eval_dt, horizon)
        true_data = true_data[:, : len(dense_t_eval), :]
        row["horizon"] = float(dense_t_eval[-1])
        model = create_learned_model(parse_and_prepare_equations(equation_file, dim))

        values = []
        for y_true in true_data:
            prediction = simulate_trajectory(model, y_true[0], dense_t_eval, 1, max_abs)
            values.append(float(np.mean((y_true - prediction) ** 2)) if prediction is not None and prediction.shape == y_true.shape else np.inf)
        values = np.asarray(values, dtype=float)
        values[~np.isfinite(values)] = np.inf
        finite_values = values[np.isfinite(values)]
        row.update(status="ok", mse=float(np.mean(values)), valid_rate=float(len(finite_values) / len(values)), n_trajectories=len(values), error=(f"{len(values)-len(finite_values)} of {len(values)} trajectories produced divergent/nonfinite rollouts or metrics" if len(finite_values) < len(values) else ""))
    except Exception as exc:  # Continue the batch when one equation is malformed or unsimulatable.
        row.update(status="error", mse=np.nan, valid_rate=0.0, n_trajectories=0, error=f"{type(exc).__name__}: {exc}")
    return row


def main():
    parser = argparse.ArgumentParser(description="Traverse result folders and calculate rollout MSE for every dt and seed.")
    parser.add_argument("--dataset-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT,
                        help="Method result directories (default: %(default)s).")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "metrics" / "mse_results")
    parser.add_argument("--system", action="append", type=canonical_system, choices=SYSTEMS, help="Repeat to restrict systems; limit_cycle is an alias for limit_cyc; default: all.")
    parser.add_argument("--method", action="append", choices=list(METHOD_LAYOUTS), help="Repeat to restrict methods; default: all.")
    parser.add_argument("--eval-dt", "--sim-dt", dest="eval_dt", type=float, default=0.01,
                        help="Common held-out test sampling and RK4 simulation step.")
    parser.add_argument("--evaluation-duration", action="append", default=[], metavar="SYSTEM=DURATION",
                        help="Per-system physical test duration, e.g. --evaluation-duration duffing=6. Repeat as needed; default per system: complete trajectory.")
    parser.add_argument("--max-traj", type=int, default=None)
    parser.add_argument("--max-abs", type=float, default=1e3, help="Stop and mark simulated trajectories beyond this magnitude invalid.")
    parser.add_argument("--dt", action="append", type=float, help="Repeat to select training intervals; default: all saved intervals.")
    parser.add_argument("--seed", action="append", type=int, help="Repeat to select seeds; default: all saved seeds.")
    args = parser.parse_args()
    if not np.isfinite(args.eval_dt) or args.eval_dt <= 0:
        parser.error("--eval-dt must be positive and finite")
    if args.max_traj is not None and args.max_traj < 1:
        parser.error("--max-traj must be positive")
    if not np.isfinite(args.max_abs) or args.max_abs <= 0:
        parser.error("--max-abs must be positive and finite")

    systems = args.system or list(SYSTEMS)
    methods = args.method or list(METHOD_LAYOUTS)
    evaluation_durations = parse_evaluation_durations(args.evaluation_duration)
    datasets = discover_rollout_datasets(args.dataset_root)
    jobs = discover_jobs(args.results_root, systems, methods, args.dt, args.seed)
    validate_selection(jobs, args)
    args.output_dir = prepare_output_directory(args.output_dir, "mse", jobs, include_summary=False)

    rows = [evaluate_job(job, datasets, args.max_traj, args.eval_dt, evaluation_durations.get(job[0]), args.max_abs) for job in tqdm(jobs, desc="MSE files")]
    detail = pd.DataFrame(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.output_dir / "mse_by_system_dt_seed_method.csv"
    write_csv_new(detail, detail_path)

    for system, system_detail in detail.groupby("system", sort=True):
        system_detail_path = args.output_dir / f"{system}_mse_by_dt_seed_method.csv"
        write_csv_new(system_detail, system_detail_path)
        print(f"{system} per-seed results: {system_detail_path}")

    print(f"Processed {len(detail)} equation files: {(detail.status == 'ok').sum()} succeeded.")
    print(f"Per-seed results: {detail_path}")
    report_errors(detail, "mse")


if __name__ == "__main__":
    main()
