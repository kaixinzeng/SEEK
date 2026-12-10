import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def expand_subexpressions(content):
    """Inline shared sN definitions, resolving nested and forward references."""
    definition = re.compile(r"\s*(s\d+)\s*=\s*(.*?)\s*")
    reference = re.compile(r"\bs\d+\b")
    definitions = {}
    equation_lines = []
    for line in content.splitlines():
        match = definition.fullmatch(line)
        if match is None:
            equation_lines.append(line)
            continue
        name, expression = match.groups()
        if name in definitions:
            raise ValueError(f"Duplicate shared subexpression: {name}")
        if not expression:
            raise ValueError(f"Empty shared subexpression: {name}")
        definitions[name] = expression

    resolved = {}
    resolving = set()

    def resolve(name):
        if name in resolved:
            return resolved[name]
        if name not in definitions:
            raise ValueError(f"Undefined shared subexpression: {name}")
        if name in resolving:
            raise ValueError(f"Cyclic shared subexpression: {name}")
        resolving.add(name)
        expression = reference.sub(substitute, definitions[name])
        resolving.remove(name)
        resolved[name] = expression
        return expression

    def substitute(match):
        return f"({resolve(match.group(0))})"

    return reference.sub(substitute, "\n".join(equation_lines))


def format_dt(dt):
    return f"{dt:g}"


def load_true_data(path, dim=None, max_traj=None):
    data = np.load(path, allow_pickle=False)
    if data.ndim == 2:
        data = data[None, :, :]
    if data.ndim != 3:
        raise ValueError(
            f"true_data must have shape (n_traj, n_steps, dim) or (n_steps, dim), got {data.shape}"
        )
    if dim is not None and data.shape[2] != dim:
        raise ValueError(f"--dim={dim}, but true_data has dim={data.shape[2]}")
    if max_traj is not None:
        if max_traj < 1:
            raise ValueError("--max-traj must be positive")
        data = data[:max_traj]
    if 0 in data.shape or not np.all(np.isfinite(data)):
        raise ValueError("true_data must be nonempty and finite")
    return data.astype(float, copy=False)


def normalize_equation_expression(eq):
    eq = eq.strip()
    eq = eq.replace("\u00b7", "*").replace("^", "**")
    eq = re.sub(r"\bx\((\d+)\)", lambda m: f"x[{int(m.group(1)) - 1}]", eq)
    # map pysr-style x1, x2 (1-based) to x[0], x[1]
    eq = re.sub(r"\bx(\d+)\b", lambda m: f"x[{int(m.group(1)) - 1}]", eq)
    return eq


def parse_and_prepare_equations(path, dim):
    path = Path(path)
    with path.open("r", encoding="utf-8-sig") as f:
        if path.suffix.lower() == ".json":
            payload = json.load(f)
            equation_records = payload.get("equations") if isinstance(payload, dict) else None
            if not isinstance(equation_records, list) or not all(isinstance(item, str) for item in equation_records):
                raise ValueError(f"JSON equation file must contain a string list named 'equations': {path}")
            content = "\n".join(equation_records)
        else:
            content = f.read()
    content = expand_subexpressions(content.replace("\r\n", "\n"))
    # support several equation styles:
    #  - dx(1)/dt = ...    (1-based index in parentheses)
    #  - dx0/dt = ...      (0-based index without parentheses)
    #  - x1_t = ...        (pysr style, 1-based)
    patterns = [
        r"dx\((\d+)\)/dt\s*=\s*(.*?)(?=\n\s*dx\(\d+\)/dt|\n\s*dx\d+/dt|\n\s*x\d+_t|$)",
        r"dx(\d+)/dt\s*=\s*(.*?)(?=\n\s*dx\(\d+\)/dt|\n\s*dx\d+/dt|\n\s*x\d+_t|$)",
        r"x(\d+)_t\s*=\s*(.*?)(?=\n\s*x\d+_t|\n\s*dx\(\d+\)/dt|\n\s*dx\d+/dt|$)",
    ]

    matches_by_pattern = [re.findall(pattern, content, flags=re.DOTALL) for pattern in patterns]
    # Bare dxN may be zero-based (dx0, dx1, ...) or one-based (dx1, dx2, ...).
    bare_offset = 0 if any(int(idx) == 0 for idx, _ in matches_by_pattern[1]) else 1
    equations = {}
    for pattern_index, matches in enumerate(matches_by_pattern):
        offset = bare_offset if pattern_index == 1 else 1
        for idx_str, eq in matches:
            var_idx = int(idx_str) - offset
            if 0 <= var_idx < dim:
                equations[var_idx] = normalize_equation_expression(eq)

    if not equations:
        raise ValueError(f"No equations like dx(1)/dt = ..., dx1/dt = ..., or x1_t = ... found in {path}")

    missing = [i + 1 for i in range(dim) if i not in equations]
    if missing:
        print(f"[WARNING] {path} missing dimensions {missing}; using 0.0 for them")

    return [equations.get(i, "0.0") for i in range(dim)]


def create_learned_model(equations):
    safe_namespace = {
        "np": np,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "tanh": np.tanh,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        # Match the protected primitives exported by SEEK (EPS = 1e-8).
        "logabs": lambda z: np.log(np.sqrt(z * z + 1e-8) + 1e-4),
        "sqrtabs": lambda z: np.sqrt(np.sqrt(z * z + 1e-8) + 1e-8),
        "abs": np.abs,
        "Abs": np.abs,
        "power": np.power,
        "pi": np.pi,
    }

    def model(t, x):
        dxdt = np.zeros(len(equations), dtype=float)
        local_namespace = {"t": t, "x": x}
        for i, eq in enumerate(equations):
            try:
                value = eval(eq, {"__builtins__": {}}, {**safe_namespace, **local_namespace})
                dxdt[i] = float(value) if np.isfinite(value) else np.nan
            except Exception:
                dxdt[i] = np.nan
        return dxdt

    return model


def build_eval_grid(num_steps, eval_dt, horizon=None):
    """Return the common test-time grid without any downsampling.

    ``num_steps`` is the length of the complete held-out trajectory sampled at
    ``eval_dt``.  When ``horizon`` is omitted, evaluate its complete duration.
    """
    if not np.isfinite(eval_dt) or eval_dt <= 0:
        raise ValueError("--eval-dt must be positive")
    available_horizon = (num_steps - 1) * eval_dt
    if horizon is None:
        eval_steps = num_steps
    else:
        if not np.isfinite(horizon) or horizon < 0:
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
    if getattr(args, "model", None):
        add_method(items, "SEEK", args.model, args.training_dt)
    for spec in args.method or []:
        if "=" not in spec:
            raise ValueError(f"--method must be NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)
        if "{dt}" in path and args.training_dt is None:
            raise ValueError("--training-dt is required for a path containing {dt}")
        add_method(items, name.strip(), path.strip(), args.training_dt)

    if not items:
        raise ValueError("Pass --model PATH or --method NAME=PATH.")
    if len({name for name, _ in items}) != len(items):
        raise ValueError("Method names must be unique")
    return items


def resolve_model_metadata(args, method_files):
    """Read SEEK metadata; never silently relabel a model's dt or seed."""
    for _, path in method_files:
        if Path(path).suffix.lower() != ".json":
            continue
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            continue
        recorded_dt = payload.get("time_step")
        parameters = payload.get("hyperparameters", {})
        recorded_seed = parameters.get("random_seed") if isinstance(parameters, dict) else None
        if recorded_dt is not None:
            recorded_dt = float(recorded_dt)
            if not np.isfinite(recorded_dt) or recorded_dt <= 0:
                raise ValueError(f"Invalid time_step in {path}")
            if args.training_dt is None:
                args.training_dt = recorded_dt
            elif not np.isclose(args.training_dt, recorded_dt, rtol=0, atol=1e-12):
                raise ValueError(f"--training-dt={args.training_dt:g} conflicts with time_step={recorded_dt:g} in {path}")
        if recorded_seed is not None:
            if isinstance(recorded_seed, bool) or int(recorded_seed) != recorded_seed or recorded_seed < 0:
                raise ValueError(f"Invalid random_seed in {path}")
            recorded_seed = int(recorded_seed)
            if args.seed is None:
                args.seed = recorded_seed
            elif args.seed != recorded_seed:
                raise ValueError(f"--seed={args.seed} conflicts with random_seed={recorded_seed} in {path}")
    if args.training_dt is None or args.seed is None:
        raise ValueError("Provide --training-dt and --seed when model metadata are unavailable")
    if not np.isfinite(args.training_dt) or args.training_dt <= 0 or args.seed < 0:
        raise ValueError("--training-dt must be positive and finite; --seed must be non-negative")


def metric_output_path(args, metric):
    if args.output_file:
        output = Path(args.output_file)
    else:
        output = Path(args.output_dir) / f"{args.system}_{metric}_dt{args.training_dt:g}_seed{args.seed}.csv"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new --output path")
    return output


def save_metric_table(output_file, system, dt, seed, eval_dt, horizon,
                      metric, values, invalid_counts, num_traj):
    """Write one table with the same columns as the archived metric CSVs."""
    rows = [{
        "system": system, "dt": dt, "seed": seed, "method": name,
        "eval_dt": eval_dt, "horizon": horizon, "status": "ok",
        metric: float(np.mean(method_values)),
        "valid_rate": 1.0-invalid_counts[name]/num_traj,
        "n_trajectories": num_traj, "error": "",
    } for name, method_values in values.items()]
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents a second process from overwriting it.
    with output_file.open("x", encoding="utf-8", newline="") as stream:
        pd.DataFrame(rows).to_csv(stream, index=False, float_format="%.8e")
    print(f"{metric.upper()} saved to {output_file}")
    return output_file



def save_outputs(output_dir, system, dt, sim_dt, mse_all, invalid_counts, num_traj,
                 *, seed=0, horizon=None, output_file=None):
    """Preserve the callable interface while writing a single archive-format CSV."""
    path = output_file or Path(output_dir) / f"{system}_mse_dt{dt:g}_seed{seed}.csv"
    return save_metric_table(path, system, dt, seed, sim_dt, horizon,
                             "mse", mse_all, invalid_counts, num_traj)


def main():
    args = parse_arguments()
    method_files = resolve_method_files(args)
    resolve_model_metadata(args, method_files)
    output_file = metric_output_path(args, "mse")
    true_data_path = args.true_data
    true_data = load_true_data(true_data_path, dim=args.dim, max_traj=args.max_traj)
    num_traj, num_steps, dim = true_data.shape
    dense_t_eval = build_eval_grid(num_steps, args.eval_dt, args.evaluation_duration)
    true_data = true_data[:, : len(dense_t_eval), :]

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
                value = float(np.mean((y_true - pred) ** 2))
                if not np.isfinite(value):
                    invalid_counts[name] += 1
                    value = np.inf
                mse_all[name].append(value)

    save_outputs(args.output_dir, args.system, args.training_dt, args.eval_dt,
                 mse_all, invalid_counts, num_traj, seed=args.seed,
                 horizon=float(dense_t_eval[-1]), output_file=output_file)



def parse_arguments():
    parser = argparse.ArgumentParser(description="Compute trajectory MSE and save one archive-format CSV.")
    parser.add_argument("--true-data", "--true_data", dest="true_data", required=True,
                        help="held-out rollout npy, shape (n_traj, n_steps, dim)")
    methods = parser.add_mutually_exclusive_group(required=True)
    methods.add_argument("--model", type=str, help="SEEK equation JSON; infers dt and seed from metadata")
    methods.add_argument("--method", action="append", default=None,
                         help="NAME=PATH; repeat for multiple methods with the same dt and seed")
    parser.add_argument("--system", default="duffing", help="system label for the output table")
    parser.add_argument("--training-dt", dest="training_dt", type=float, default=None,
                        help="training step; inferred from JSON time_step if omitted")
    parser.add_argument("--seed", type=int, default=None,
                        help="training seed; inferred from JSON hyperparameters.random_seed if omitted")
    parser.add_argument("--eval-dt", "--sim_dt", dest="eval_dt", type=float, default=0.01,
                        help="common held-out test sampling and RK4 simulation step (default: 0.01)")
    parser.add_argument("--evaluation-duration", type=float, default=None,
                        help="physical test duration; default: complete trajectory")
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--output", "--output-file", dest="output_file", type=Path,
                        help="single CSV to create; existing files are never overwritten")
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", default="mse_results",
                        help="directory used when --output is omitted")
    parser.add_argument("--max-traj", "--max_traj", dest="max_traj", type=int, default=None)
    parser.add_argument("--max-abs", "--max_abs", dest="max_abs", type=float, default=1e3,
                        help="mark a rollout invalid if its magnitude exceeds this (default: 1000)")
    args = parser.parse_args()
    if not np.isfinite(args.max_abs) or args.max_abs <= 0:
        parser.error("--max-abs must be positive and finite")
    return args


if __name__ == "__main__":
    main()
