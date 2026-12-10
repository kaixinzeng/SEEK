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


def load_true_data(path, dim=None, max_traj=None):
    data = np.load(path)
    if data.ndim == 2:
        data = data[None, :, :]
    if data.ndim != 3:
        raise ValueError(
            f"true_data must have shape (n_traj, n_steps, dim) or (n_steps, dim), got {data.shape}"
        )
    if dim is not None and data.shape[2] != dim:
        raise ValueError(f"--dim={dim}, but true_data has dim={data.shape[2]}")
    if max_traj is not None:
        data = data[:max_traj]
    return data.astype(float, copy=False)








def build_eval_grid(num_steps, eval_dt, horizon=None):
    """Return the common test-time grid without any downsampling.

    ``num_steps`` is the length of the complete held-out trajectory sampled at
    ``eval_dt``.  When ``horizon`` is omitted, evaluate its complete duration.
    """
    if eval_dt <= 0:
        raise ValueError("--eval-dt must be positive")
    available_horizon = (num_steps - 1) * eval_dt
    if horizon is None:
        eval_steps = num_steps
    else:
        if horizon < 0:
            raise ValueError("--evaluation-duration must be non-negative")
        eval_steps = int(round(horizon / eval_dt)) + 1
        if not np.isclose((eval_steps - 1) * eval_dt, horizon, rtol=0.0, atol=1e-10):
            raise ValueError("--evaluation-duration must be an integer multiple of --eval-dt")
        if eval_steps > num_steps:
            raise ValueError(
                f"Requested evaluation duration={horizon:g} exceeds available test duration={available_horizon:g}"
            )
    return np.arange(eval_steps, dtype=float) * eval_dt


# Kept for compatibility with older callers.  New evaluation must use
# ``build_eval_grid`` so the test trajectory is never downsampled.
def build_dense_eval_grid(num_steps, dt, sim_dt):
    if not np.isclose(dt, sim_dt, rtol=0.0, atol=1e-10):
        raise ValueError("Test data step and simulation step must be identical; use build_eval_grid.")
    return build_eval_grid(num_steps, sim_dt), 1


def simulate_trajectory(model, x0, dense_t_eval, downsample_ratio, max_abs):
    """Simulate with classical fixed-step fourth-order Runge--Kutta (RK4).

    ``dense_t_eval`` defines the fixed integration step.  Unlike RK45, RK4
    never adapts or retries a step, so poor learned equations cannot spend an
    unbounded amount of time shrinking the solver step size.
    """
    if len(dense_t_eval) == 1:
        return np.asarray(x0, dtype=float)[None, :]

    x = np.asarray(x0, dtype=float).copy()
    pred_dense = np.empty((len(dense_t_eval), len(x)), dtype=float)
    pred_dense[0] = x
    for i in range(len(dense_t_eval) - 1):
        t = float(dense_t_eval[i])
        h = float(dense_t_eval[i + 1] - dense_t_eval[i])
        k1 = model(t, x)
        k2 = model(t + h / 2, x + h * k1 / 2)
        k3 = model(t + h / 2, x + h * k2 / 2)
        k4 = model(t + h, x + h * k3)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6

        # Fail immediately instead of clipping/chasing an exploding solution.
        if not np.all(np.isfinite(x)) or (max_abs is not None and np.max(np.abs(x)) > max_abs):
            return None
        pred_dense[i + 1] = x

    return pred_dense[::downsample_ratio]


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


def save_outputs(output_dir, system, dt, sim_dt, mse_all, invalid_counts, num_traj):
    os.makedirs(output_dir, exist_ok=True)
    dt_label = format_dt(dt)
    sim_dt_label = format_dt(sim_dt)
    method_names = list(mse_all.keys())

    avg_df = pd.DataFrame(
        {
            "Method": method_names,
            "MSE_Average": [np.mean(mse_all[name]) for name in method_names],
        }
    )
    # avg_df = pd.DataFrame(
    #     {
    #         "Method": method_names,
    #         "MSE_Average": [
    #             np.mean([mse for mse in mse_all[name] if np.isfinite(mse)])
    #             if np.any(np.isfinite(mse_all[name])) else np.inf
    #             for name in method_names
    #         ],
    #     }
    # )
    
    avg_path = os.path.join(output_dir, f"{system}_average_mse_dt{dt_label}_simdt{sim_dt_label}.csv")
    avg_df.to_csv(avg_path, index=False, float_format="%.8e")
    print(f"Average MSE saved to {avg_path}")

    mse_df = pd.DataFrame({name: mse_all[name] for name in method_names})
    mse_path = os.path.join(output_dir, f"{system}_mse_all_dt{dt_label}_simdt{sim_dt_label}.csv")
    mse_df.to_csv(mse_path, index=False, float_format="%.8e")
    print(f"Per-trajectory MSE saved to {mse_path}")

    valid_df = pd.DataFrame(
        {
            "Method": method_names,
            "valid_rate": [1.0 - invalid_counts[name] / num_traj for name in method_names],
        }
    )
    valid_path = os.path.join(output_dir, f"{system}_valid_rate_dt{dt_label}_simdt{sim_dt_label}.csv")
    valid_df.to_csv(valid_path, index=False, float_format="%.8e")
    print(f"Valid rate saved to {valid_path}")


def main():
    args = parse_arguments()
    true_data_path = args.true_data
    true_data = load_true_data(true_data_path, dim=args.dim, max_traj=args.max_traj)
    num_traj, num_steps, dim = true_data.shape
    dense_t_eval = build_eval_grid(num_steps, args.eval_dt, args.evaluation_duration)
    true_data = true_data[:, : len(dense_t_eval), :]

    method_files = resolve_method_files(args)
    print(f"Using true rollout: {true_data_path}")
    print(f"Training dt label: {args.training_dt}; common test/simulation step: {args.eval_dt}; horizon: {dense_t_eval[-1]:g}")
    print("Using methods:")
    for name, path in method_files:
        print(f"  {name}: {path}")

    equations_by_method = {}
    for name, path in method_files:
        equations_by_method[name] = parse_and_prepare_equations(path, dim)

    method_names = [name for name, _ in method_files]
    mse_all = {name: [] for name in method_names}
    invalid_counts = {name: 0 for name in method_names}

    models = {
        name: create_learned_model(equations_by_method[name])
        for name in method_names
    }

    for y_true in tqdm(true_data, desc="MSE trajectories"):
        x0 = y_true[0]
        for name in method_names:
            pred = simulate_trajectory(
                models[name],
                x0,
                dense_t_eval,
                1,
                max_abs=args.max_abs,
            )
            if pred is None or pred.shape != y_true.shape:
                invalid_counts[name] += 1
                mse_all[name].append(np.inf)
            else:
                mse_all[name].append(float(np.mean((y_true - pred) ** 2)))

    save_outputs(args.output_dir, args.system, args.training_dt, args.eval_dt, mse_all, invalid_counts, num_traj)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Compute trajectory MSE for multiple learned equation files.")
    parser.add_argument("--true_data",type=str,
                        default=str(PROJECT_ROOT / "dataset" / "limit_cyc" / "limit_cyc_test_traj6.npy"),
                        help="true rollout npy, shape (n_traj, n_steps, dim)",)
    parser.add_argument("--method",
                        action="append",
                        default=None,
    help="method specification NAME=PATH. Can be used multiple times; PATH may contain {dt}.",)
    parser.add_argument("--system", type=str, default="limit_cyc", help="label used in output filenames")
    parser.add_argument("--training-dt", dest="training_dt", type=float, default=0.7,
                        help="training sampling interval; used only for equation-path templates and output labels")
    parser.add_argument("--eval-dt", "--sim_dt", dest="eval_dt", type=float, default=0.01,
                        help="common held-out test sampling and RK4 simulation step")
    parser.add_argument("--evaluation-duration", type=float, default=None,
                        help="physical duration evaluated on every held-out test trajectory; default: complete trajectory")
    parser.add_argument("--dim", type=int, default=None, help="state dimension; defaults to true_data.shape[2]")
    parser.add_argument("--output_dir", type=str, default="mse_results", help="directory for output CSV files")
    parser.add_argument("--max_traj", type=int, default=None, help="optional number of trajectories to evaluate")
    parser.add_argument("--max_abs", type=float, default=1e3, help="stop and mark trajectory invalid if abs(prediction) exceeds this")
    args = parser.parse_args()
    if not args.method:
        default_equation = PROJECT_ROOT / "Equation_results" / "HANDI_20260913" / "limit_cyc" / "dt0.7" / "seed0.json"
        args.method = [f"HANDI={default_equation}"]
    return args


if __name__ == "__main__":
    main()
