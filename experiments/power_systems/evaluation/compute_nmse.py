from pathlib import Path as _ParserPath
import sys as _ParserSys
_ParserSys.path.insert(0,str(_ParserPath(__file__).resolve().parent))
from equation_tools import normalize_equation_expression, create_learned_model
from equation_tools import parse_and_prepare_equations as _strict_parse
def parse_and_prepare_equations(path, dim):
    return _strict_parse(path, dim)
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def format_dt(dt):
    return f"{dt:g}"


def load_state_data(path, dim=None, max_traj=None):
    data = np.load(path)
    if data.ndim == 2:
        data = data[None, :, :]
    if data.ndim != 3:
        raise ValueError(
            f"state_data must have shape (n_traj, n_steps, dim) or (n_steps, dim), got {data.shape}"
        )
    if dim is not None and data.shape[2] != dim:
        raise ValueError(f"--dim={dim}, but state_data has dim={data.shape[2]}")
    if max_traj is not None:
        data = data[:max_traj]
    return data.astype(float, copy=False)


def load_true_derivative_data(path, dim=None, max_traj=None):
    data = np.load(path)
    if data.ndim == 2:
        data = data[None, :, :]
    if data.ndim != 3:
        raise ValueError(
            f"true_derivative_data must have shape (n_traj, n_steps, dim) or (n_steps, dim), got {data.shape}"
        )
    if dim is not None and data.shape[2] != dim:
        raise ValueError(f"--dim={dim}, but true_derivative_data has dim={data.shape[2]}")
    if max_traj is not None:
        data = data[:max_traj]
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


def add_method(items, name, path, dt):
    path = str(path).format(dt=dt)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Equation file not found for method {name}: {path}")
    items.append((name, path))


def resolve_method_files(args):
    items = []
    for spec in args.method:
        if "=" not in spec:
            raise ValueError(f"--method must be NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        add_method(items, name.strip(), path.strip(), args.training_dt)

    if not items:
        raise ValueError("No method equation files provided. Pass --method NAME=PATH.")
    return items


def save_outputs(output_dir, system, dt, eval_dt, nmse_all, invalid_counts, num_traj):
    os.makedirs(output_dir, exist_ok=True)
    dt_label = format_dt(dt)
    eval_dt_label = format_dt(eval_dt)
    method_names = list(nmse_all.keys())

    avg_df = pd.DataFrame(
        {
            "Method": method_names,
            "NMSE_Average": [np.mean(nmse_all[name]) for name in method_names],
        }
    )
    avg_path = os.path.join(output_dir, f"{system}_average_nmse_traindt{dt_label}_evaldt{eval_dt_label}.csv")
    avg_df.to_csv(avg_path, index=False, float_format="%.8e")
    print(f"Average NMSE saved to {avg_path}")

    nmse_df = pd.DataFrame({name: nmse_all[name] for name in method_names})
    nmse_path = os.path.join(output_dir, f"{system}_nmse_all_traindt{dt_label}_evaldt{eval_dt_label}.csv")
    nmse_df.to_csv(nmse_path, index=False, float_format="%.8e")
    print(f"Per-trajectory NMSE saved to {nmse_path}")

    valid_df = pd.DataFrame(
        {
            "Method": method_names,
            "valid_rate": [1.0 - invalid_counts[name] / num_traj for name in method_names],
        }
    )
    valid_path = os.path.join(output_dir, f"{system}_valid_rate_traindt{dt_label}_evaldt{eval_dt_label}.csv")
    valid_df.to_csv(valid_path, index=False, float_format="%.8e")
    print(f"Valid rate saved to {valid_path}")


def main():
    args = parse_arguments()
    state_data = load_state_data(args.state_data, dim=args.dim, max_traj=args.max_traj)
    true_derivative_data = load_true_derivative_data(
        args.true_derivative_data, dim=args.dim, max_traj=args.max_traj
    )
    if state_data.shape != true_derivative_data.shape:
        raise ValueError(
            f"state_data shape {state_data.shape} must match true_derivative_data shape {true_derivative_data.shape}"
        )
    num_traj, num_steps, dim = state_data.shape
    if args.eval_dt <= 0:
        raise ValueError("--eval-dt must be positive")
    if args.evaluation_duration is None:
        eval_steps = num_steps
    else:
        if args.evaluation_duration < 0:
            raise ValueError("--evaluation-duration must be non-negative")
        eval_steps = int(round(args.evaluation_duration / args.eval_dt)) + 1
        if not np.isclose((eval_steps - 1) * args.eval_dt, args.evaluation_duration, rtol=0.0, atol=1e-10):
            raise ValueError("--evaluation-duration must be an integer multiple of --eval-dt")
        if eval_steps > num_steps:
            raise ValueError(f"Requested evaluation duration={args.evaluation_duration:g} exceeds available test duration={(num_steps - 1) * args.eval_dt:g}")
    state_data = state_data[:, :eval_steps, :]
    true_derivative_data = true_derivative_data[:, :eval_steps, :]

    method_files = resolve_method_files(args)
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
                nmse_all[name].append(compute_nmse(y_true_traj, pred))
                if args.per_component:
                    values = compute_nmse_per_component(y_true_traj, pred)
                    print(f"trajectory={trajectory_index} method={name} component_nmse={values}")

    save_outputs(args.output_dir, args.system, args.training_dt, args.eval_dt, nmse_all, invalid_counts, num_traj)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Compute derivative NMSE for learned equation files on complete held-out test data.")
    parser.add_argument("--state_data", type=str,
                        default=str(PROJECT_ROOT / "dataset" / "limit_cyc" / "limit_cyc_test_traj6.npy"),
                        help="state npy, shape (n_traj, n_steps, dim)")
    parser.add_argument("--true_derivative_data", type=str,
                        default=str(PROJECT_ROOT / "dataset" / "limit_cyc" / "limit_cyc_test_traj6_derivative.npy"),
                        help="true derivative npy, shape (n_traj, n_steps, dim)")
    parser.add_argument("--method",
                        action="append",
                        default=None,
    help="method specification NAME=PATH. Can be used multiple times; PATH may contain {dt}.")
    parser.add_argument("--system", type=str, default="limit_cyc", help="label used in output filenames")
    parser.add_argument("--training-dt", dest="training_dt", type=float, default=0.7,
                        help="training sampling interval; used only for equation-path templates and output labels")
    parser.add_argument("--eval-dt", type=float, default=0.01,
                        help="common held-out test sampling step, used for time-dependent equations")
    parser.add_argument("--evaluation-duration", type=float, default=None,
                        help="physical duration evaluated on every held-out test trajectory; default: complete trajectory")
    parser.add_argument("--dim", type=int, default=None, help="state dimension; defaults to data.shape[2]")
    parser.add_argument("--output_dir", type=str, default="nmse_results", help="directory for output CSV files")
    parser.add_argument("--max_traj", type=int, default=None, help="optional number of trajectories to evaluate")
    parser.add_argument("--per_component", action="store_true", help="print per-component NMSE for each trajectory")
    args = parser.parse_args()
    if not args.method:
        default_equation = PROJECT_ROOT / "Equation_results" / "HANDI_20260913" / "limit_cyc" / "dt0.7" / "seed0.json"
        args.method = [f"HANDI={default_equation}"]
    return args


if __name__ == "__main__":
    main()
