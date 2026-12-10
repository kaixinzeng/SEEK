import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

try:  # Supports both a direct script and a package-style import.
    from .compute_mse import (
        add_method, build_eval_grid, create_learned_model, expand_subexpressions,
        format_dt, metric_output_path, normalize_equation_expression,
        parse_and_prepare_equations, resolve_method_files, resolve_model_metadata,
        save_metric_table,
    )
except ImportError:
    from compute_mse import (
        add_method, build_eval_grid, create_learned_model, expand_subexpressions,
        format_dt, metric_output_path, normalize_equation_expression,
        parse_and_prepare_equations, resolve_method_files, resolve_model_metadata,
        save_metric_table,
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_state_data(path, dim=None, max_traj=None):
    data = np.load(path, allow_pickle=False)
    if data.ndim == 2:
        data = data[None, :, :]
    if data.ndim != 3:
        raise ValueError(
            f"state_data must have shape (n_traj, n_steps, dim) or (n_steps, dim), got {data.shape}"
        )
    if dim is not None and data.shape[2] != dim:
        raise ValueError(f"--dim={dim}, but state_data has dim={data.shape[2]}")
    if max_traj is not None:
        if max_traj < 1:
            raise ValueError("--max-traj must be positive")
        data = data[:max_traj]
    if 0 in data.shape or not np.all(np.isfinite(data)):
        raise ValueError("state_data must be nonempty and finite")
    return data.astype(float, copy=False)


def load_true_derivative_data(path, dim=None, max_traj=None):
    data = np.load(path, allow_pickle=False)
    if data.ndim == 2:
        data = data[None, :, :]
    if data.ndim != 3:
        raise ValueError(
            f"true_derivative_data must have shape (n_traj, n_steps, dim) or (n_steps, dim), got {data.shape}"
        )
    if dim is not None and data.shape[2] != dim:
        raise ValueError(f"--dim={dim}, but true_derivative_data has dim={data.shape[2]}")
    if max_traj is not None:
        if max_traj < 1:
            raise ValueError("--max-traj must be positive")
        data = data[:max_traj]
    if 0 in data.shape or not np.all(np.isfinite(data)):
        raise ValueError("true_derivative_data must be nonempty and finite")
    return data.astype(float, copy=False)


def compute_nmse(y_true, y_pred):
    epsilon = 1e-10
    return float(np.sum((y_true - y_pred) ** 2) / (np.sum(y_true ** 2) + epsilon))


def compute_nmse_per_component(y_true, y_pred):
    epsilon = 1e-10
    return [
        float(np.sum((y_true[:, i] - y_pred[:, i]) ** 2) / (np.sum(y_true[:, i] ** 2) + epsilon))
        for i in range(y_true.shape[1])
    ]


def save_outputs(output_dir, system, dt, eval_dt, nmse_all, invalid_counts, num_traj,
                 *, seed=0, horizon=None, output_file=None):
    """Preserve the callable interface while writing a single archive-format CSV."""
    path = output_file or Path(output_dir) / f"{system}_nmse_dt{dt:g}_seed{seed}.csv"
    return save_metric_table(path, system, dt, seed, eval_dt, horizon,
                             "nmse", nmse_all, invalid_counts, num_traj)


def main():
    args = parse_arguments()
    method_files = resolve_method_files(args)
    resolve_model_metadata(args, method_files)
    output_file = metric_output_path(args, "nmse")
    state_data = load_state_data(args.state_data, dim=args.dim, max_traj=args.max_traj)
    true_derivative_data = load_true_derivative_data(
        args.true_derivative_data, dim=args.dim, max_traj=args.max_traj
    )
    if state_data.shape != true_derivative_data.shape:
        raise ValueError(
            f"state_data shape {state_data.shape} must match true_derivative_data shape {true_derivative_data.shape}"
        )
    num_traj, num_steps, dim = state_data.shape
    eval_steps = len(build_eval_grid(num_steps, args.eval_dt, args.evaluation_duration))
    state_data = state_data[:, :eval_steps, :]
    true_derivative_data = true_derivative_data[:, :eval_steps, :]

    print(f"Using state data: {args.state_data}")
    print(f"Using true derivative data: {args.true_derivative_data}")
    print(f"Training dt label: {args.training_dt}; common test sampling step: {args.eval_dt}; horizon: {(eval_steps - 1) * args.eval_dt:g}")
    print("Using methods:")
    for name, path in method_files:
        print(f"  {name}: {path}")

    equations_by_method = {}
    for name, path in method_files:
        equations_by_method[name] = parse_and_prepare_equations(path, dim)

    method_names = [name for name, _ in method_files]
    nmse_all = {name: [] for name in method_names}
    invalid_counts = {name: 0 for name in method_names}

    models = {name: create_learned_model(equations_by_method[name]) for name in method_names}

    for trajectory_index, (x_traj, y_true_traj) in enumerate(
        tqdm(zip(state_data, true_derivative_data), total=num_traj, desc="NMSE trajectories")
    ):
        for name in method_names:
            pred = np.asarray([models[name](t * args.eval_dt, x) for t, x in enumerate(x_traj)], dtype=float)
            if pred.shape != y_true_traj.shape or not np.all(np.isfinite(pred)):
                invalid_counts[name] += 1
                nmse_all[name].append(np.inf)
            else:
                value = compute_nmse(y_true_traj, pred)
                if not np.isfinite(value):
                    invalid_counts[name] += 1
                    value = np.inf
                nmse_all[name].append(value)
                if args.per_component:
                    values = compute_nmse_per_component(y_true_traj, pred)
                    print(f"trajectory={trajectory_index} method={name} component_nmse={values}")

    save_outputs(args.output_dir, args.system, args.training_dt, args.eval_dt,
                 nmse_all, invalid_counts, num_traj, seed=args.seed,
                 horizon=float((eval_steps-1)*args.eval_dt), output_file=output_file)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Compute derivative NMSE and save one archive-format CSV.")
    parser.add_argument("--state-data", "--state_data", dest="state_data", required=True,
                        help="held-out states npy, shape (n_traj, n_steps, dim)")
    parser.add_argument("--true-derivative-data", "--true_derivative_data", dest="true_derivative_data", required=True,
                        help="matching true derivatives npy")
    methods = parser.add_mutually_exclusive_group(required=True)
    methods.add_argument("--model", type=str, help="SEEK equation JSON; infers dt and seed from metadata")
    methods.add_argument("--method", action="append", default=None,
                         help="NAME=PATH; repeat for multiple methods with the same dt and seed")
    parser.add_argument("--system", default="duffing", help="system label for the output table")
    parser.add_argument("--training-dt", dest="training_dt", type=float, default=None,
                        help="training step; inferred from JSON time_step if omitted")
    parser.add_argument("--seed", type=int, default=None,
                        help="training seed; inferred from JSON hyperparameters.random_seed if omitted")
    parser.add_argument("--eval-dt", type=float, default=0.01,
                        help="common held-out test sampling step (default: 0.01)")
    parser.add_argument("--evaluation-duration", type=float, default=None,
                        help="physical test duration; default: complete trajectory")
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--output", "--output-file", dest="output_file", type=Path,
                        help="single CSV to create; existing files are never overwritten")
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", default="nmse_results",
                        help="directory used when --output is omitted")
    parser.add_argument("--max-traj", "--max_traj", dest="max_traj", type=int, default=None)
    parser.add_argument("--per-component", "--per_component", dest="per_component", action="store_true",
                        help="print per-component NMSE for each trajectory")
    return parser.parse_args()


if __name__ == "__main__":
    main()
