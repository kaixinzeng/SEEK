import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "Compute_metrics_codes"))
from compute_mse import create_learned_model, parse_and_prepare_equations
from plot_mse import load_detail as read_metric_detail, default_output_directory
METHOD_ORDER = ["SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL"]
COLORS = ["#4FA8D5", "#d06569", "#C9A1CB", "#D8A0A7", "#F4B36B", "#4AB4B2"]
METHOD_COLORS = dict(zip(METHOD_ORDER, COLORS))
SYSTEM_LABELS = {
    "duffing": "Duffing", "fixed_point": "Fixed point", "limit_cycle": "Limit cycle", "vanderpol": "Van der Pol",
}
SYSTEM_FOLDERS = {
    "duffing": "Duffing", "fixed_point": "Fixed point",
    "limit_cycle": "Limit Cycle", "vanderpol": "Vanderpol",
}
SYSTEM_RUN_CONFIGS = {
    "fixed_point": {
        "dt": 1.0, "initial_state": [0.4, -0.3], "display_steps": 1000,
        "methods": ["SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL"],
    },
    "limit_cycle": {
        "dt": 1.0, "initial_state": [1.3, -1.1], "display_steps": 3000,
        "methods": ["SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL"],
    },
    "duffing": {
        "dt": 0.4, "initial_state": [4.0, -3.0], "display_steps": 700,
        "methods": ["SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL"],
    },
    "vanderpol": {
        "dt": 0.5, "initial_state": [0.005, 0.005], "display_steps": 2400,
        "methods": ["SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL"],
    },
}
RK45_MAX_STEP = 0.01


MSE_SYSTEM_NAMES = {"limit_cycle": "limit_cyc"}


def format_dt(dt):
    return f"{dt:g}"


def simulate_with_trace(model, x0, t_eval, max_abs=1e8):
    """Integrate with RK4, retaining the valid prefix if an equation diverges."""
    x = np.asarray(x0, dtype=float).copy()
    prediction = np.full((len(t_eval), len(x)), np.nan, dtype=float)
    prediction[0] = x
    for step in range(len(t_eval) - 1):
        t, h = t_eval[step], t_eval[step + 1] - t_eval[step]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            k1 = np.asarray(model(t, x), dtype=float)
            k2 = np.asarray(model(t + h / 2, x + h * k1 / 2), dtype=float)
            k3 = np.asarray(model(t + h / 2, x + h * k2 / 2), dtype=float)
            k4 = np.asarray(model(t + h, x + h * k3), dtype=float)
            x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > max_abs:
            return prediction, False, float(t + h)
        prediction[step + 1] = x
    return prediction, True, None


def true_system(system):
    """Return the supplied ground-truth vector field for a named system."""
    def fixed(_, x):
        x1, x2 = x[0], x[1]
        return [-3 * x2 - x1 ** 3 - x1 * x2 ** 2, 3 * x1 - x2 ** 3 - x1 ** 2 * x2]

    def duffing(_, x):
        x1, x2 = x[0], x[1]
        return [x2, -0.5 * x2 + 5 * x1 - x1 ** 3]

    def limit_cycle(_, x):
        x1, x2 = x[0], x[1]
        radius_squared = x1 ** 2 + x2 ** 2
        return [3 * x2 - x1 * (radius_squared - 1), -3 * x1 - x2 * (radius_squared - 1)]

    def vanderpol(_, x):
        x1, x2 = x[0], x[1]
        return [x2, (1 - x1 ** 2) * x2 - x1]

    return {"fixed_point": fixed, "duffing": duffing, "limit_cycle": limit_cycle, "vanderpol": vanderpol}[system]


def load_mse_detail(systems=None, input_file=None, input_root=None):
    """Load and validate the seed-level MSE data used for equation selection."""
    systems = list(SYSTEM_LABELS) if systems is None else systems
    return read_metric_detail("mse", input_file, input_root, [MSE_SYSTEM_NAMES.get(s, s) for s in systems])


def archived_equation_path(system, dt, seed, method="SEEK", project_root=None):
    """Locate a saved equation without training any model or assuming dt padding."""
    project_root = ROOT.parent if project_root is None else project_root
    results = project_root / SYSTEM_FOLDERS[system] / "results" / method
    if not results.is_dir():
        raise FileNotFoundError(f"Missing method results: {results}")
    dt_directories = []
    for directory in results.iterdir():
        match = re.fullmatch(r"dt(\d+(?:\.\d*)?|\.\d+)", directory.name)
        if directory.is_dir() and match and math.isclose(float(match.group(1)), dt, rel_tol=0.0, abs_tol=1e-10):
            dt_directories.append(directory)
    if len(dt_directories) != 1:
        raise ValueError(f"Expected one {method} result directory for {system}, dt={dt:g}; found {len(dt_directories)}")
    directory = dt_directories[0]
    json_file = directory / f"seed{seed}.json"
    if json_file.is_file():
        return json_file
    seed_directory = directory / f"seed{seed}"
    for name in ("equations.txt", "eql_equations.txt", "model_equations.txt"):
        candidates = sorted(seed_directory.rglob(name), key=lambda p: (len(p.parts), str(p)))
        if candidates:
            return candidates[0]
    candidates = sorted(seed_directory.rglob("*equations.txt"), key=lambda p: (len(p.parts), str(p)))
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"Missing saved equations: {system}, dt={dt:g}, seed={seed}, {method}")


def median_seed_equation(data, system, dt, method, project_root=None):
    """Return the saved model nearest the successful finite nonnegative MSE median.

    With an even number of valid seeds the median may lie between two MSEs;
    this chooses the closer one.  Exact ties are resolved by the smaller seed
    to make the result deterministic.
    """
    candidates = data.loc[
        (data["system"] == system)
        & np.isclose(data["dt"], dt, rtol=0.0, atol=1e-10)
        & (data["method"] == method)
        & (data["status"] == "ok")
    ].copy()
    candidates = candidates.loc[np.isfinite(candidates["mse"]) & (candidates["mse"] >= 0)]
    if candidates.empty:
        raise ValueError(f"No successful finite nonnegative MSE results for {system}, dt={dt:g}, {method}.")

    values = np.sort(candidates["mse"].to_numpy(dtype=float))
    median = float(np.median(values))
    # The nearest observed values are the middle one (odd count), or both
    # middle values (even count). Select these directly so rounding the
    # midpoint cannot break a mathematical tie between the two middle values.
    middle_values = values[(len(values) - 1) // 2:len(values) // 2 + 1]
    selected = candidates.loc[candidates["mse"].isin(middle_values)].sort_values(
        "seed", kind="stable"
    ).iloc[0]
    canonical_system = "limit_cycle" if system == "limit_cyc" else system
    equation_path = archived_equation_path(canonical_system, dt, int(selected["seed"]), method, project_root)
    print(f"{system}, dt={dt:g}, {method}: seed={int(selected['seed'])}, "
          f"MSE={selected['mse']:.8g}, median={median:.8g}, file={equation_path}")
    return equation_path


def configure_saved_equations(systems=None, methods=None, dt=None, seed=None, input_file=None, input_root=None):
    """Select median seeds, or directly locate an explicitly requested seed."""
    systems = list(SYSTEM_LABELS) if systems is None else systems
    mse_data = load_mse_detail(systems, input_file, input_root) if seed is None else None
    project_root = input_root if input_root is not None and any((input_root / folder).is_dir() for folder in SYSTEM_FOLDERS.values()) else None
    configs = deepcopy(SYSTEM_RUN_CONFIGS)
    for system in systems:
        config = configs[system]
        if dt is not None:
            config["dt"] = dt
        config["methods"] = [method for method in METHOD_ORDER if not methods or "all" in methods or method in methods]
        config["equations"] = {}
        for method in config["methods"]:
            system_dt = float(config["dt"])
            if seed is None:
                path = median_seed_equation(mse_data, MSE_SYSTEM_NAMES.get(system, system), system_dt, method, project_root)
            else:
                path = archived_equation_path(system, system_dt, seed, method, project_root)
                print(f"{system}, dt={system_dt:g}, {method}: explicit seed={seed}, file={path}")
            config["equations"][method] = str(path)
    return configs


def model_metadata(path):
    """Read optional sampling interval and seed from an exported model JSON."""
    if path.suffix.lower() != ".json":
        return None, None
    with path.open(encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a model JSON object: {path}")
    dt = payload.get("time_step", payload.get("dt"))
    if dt is not None:
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Model time_step/dt must be a finite positive number")
    hyperparameters = payload.get("hyperparameters", {})
    if not isinstance(hyperparameters, dict):
        raise ValueError("Model hyperparameters must be an object")
    seed = hyperparameters.get("random_seed", payload.get("seed"))
    if seed is not None:
        if isinstance(seed, bool) or not math.isfinite(float(seed)) or float(seed) != int(seed) or int(seed) < 0:
            raise ValueError("Model random_seed/seed must be a nonnegative integer")
        seed = int(seed)
    return dt, seed


def single_model_configuration(args):
    """Validate an explicitly provided model without relabelling its metadata."""
    default_dt = float(SYSTEM_RUN_CONFIGS[args.system]["dt"])
    method = args.method[0] if args.method else "SEEK"
    model_path = args.model
    if not model_path.is_file():
        raise FileNotFoundError(f"Model does not exist: {model_path}")
    recorded_dt, recorded_seed = model_metadata(model_path)
    if args.dt is not None and recorded_dt is not None and not math.isclose(args.dt, recorded_dt, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError(f"--dt={args.dt:g} conflicts with model time_step={recorded_dt:g}")
    if args.seed is not None and recorded_seed is not None and args.seed != recorded_seed:
        raise ValueError(f"--seed={args.seed} conflicts with model random_seed={recorded_seed}")
    dt = args.dt if args.dt is not None else (recorded_dt if recorded_dt is not None else default_dt)
    seed = args.seed if args.seed is not None else (recorded_seed if recorded_seed is not None else "not recorded")
    print(f"{args.system}, dt={dt:g}, {method}: seed={seed}, file={model_path}")
    return {method: model_path}, dt


def plot_phase(system, equation_choices, system_dt, initial_state, display_steps, eval_dt, output, dpi=300, annotate=False):
    """Draw one phase portrait using the original RK4 integration and styling."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}; choose a new output path")
    image_format = output.suffix.lower().lstrip(".")
    if image_format not in {"png", "pdf", "svg"}:
        raise ValueError("--output must end in .png, .pdf or .svg")
    initial_state = np.asarray(initial_state, dtype=float)
    if initial_state.shape != (2,) or not np.all(np.isfinite(initial_state)):
        raise ValueError("--initial-state must contain exactly two finite values")
    t_eval = np.arange(display_steps + 1, dtype=float) * eval_dt
    y_true, completed, fail_time = simulate_with_trace(true_system(system), initial_state, t_eval)
    if not completed:
        raise ValueError(f"True-system integration for {system} diverged at t={fail_time:g}.")
    predictions = {}
    for method, equation_file in equation_choices.items():
        if not equation_file.is_file():
            raise FileNotFoundError(f"Equation file for {method} does not exist: {equation_file}")
        model = create_learned_model(parse_and_prepare_equations(equation_file, len(initial_state)))
        predictions[method], completed, fail_time = simulate_with_trace(model, initial_state, t_eval)
        if not completed:
            print(f"[WARNING] {method} diverged at t={fail_time:g}; plotting its valid prefix.")

    phase_fig, phase_ax = plt.subplots(figsize=(6, 4))
    phase_ax.plot(y_true[:, 0], y_true[:, 1], color="#000000", linestyle=(0, (3, 3)), linewidth=6,
                  label="Truth", zorder=5)
    sample_stride = max(1, round(system_dt / eval_dt))
    phase_ax.scatter(y_true[::sample_stride, 0], y_true[::sample_stride, 1], facecolors="#ffffff",
                     edgecolors="#000000", s=100, linewidths=2.5, marker="o", zorder=5)
    for method in METHOD_ORDER:
        if method in predictions:
            phase_ax.plot(predictions[method][:, 0], predictions[method][:, 1], "-",
                          color=METHOD_COLORS[method], linewidth=8 if method == "SEEK" else 6,
                          label=method, zorder=3)
    # if system == "limit_cycle":
    #     phase_ax.set_xlim(-1.3, 1.5)
    #     phase_ax.set_ylim(-1.5, 1.3)
    if annotate:
        phase_ax.set_xlabel(r"$x_1$", fontsize=14)
        phase_ax.set_ylabel(r"$x_2$", fontsize=14)
        phase_ax.legend(fontsize=11, frameon=False)
        phase_ax.spines["top"].set_visible(False)
        phase_ax.spines["right"].set_visible(False)
    else:
        phase_ax.set_xticks([])
        phase_ax.set_yticks([])
        for side in ("left", "right", "top", "bottom"):
            phase_ax.spines[side].set_visible(False)
    phase_fig.tight_layout()
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation also protects against another run creating the file.
        with output.open("xb") as handle:
            phase_fig.savefig(handle, format=image_format, dpi=dpi, bbox_inches="tight")
        if image_format == "svg":
            phase_fig.savefig(output.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(phase_fig)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description="Plot saved models: by default all systems and methods, selecting each method's MSE-median seed.")
    parser.add_argument("--system", default="all", type=lambda s: "limit_cycle" if s == "limit_cyc" else s, choices=["all", *SYSTEM_LABELS],
                        help="Default: all four systems. Required as one explicit system with --model.")
    parser.add_argument("--model", type=Path, help="One explicit equation JSON/text file; requires a single --system.")
    parser.add_argument("--method", action="append", choices=["all", *METHOD_ORDER], help="Repeat to select methods; default: all, or SEEK with --model.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="MSE CSV used to locate the selected model or median seed.")
    inputs.add_argument("--input-root", type=Path, help="Batch metrics root, mse_results directory, or original project root.")
    parser.add_argument("--seed", type=int, help="Use this saved seed directly. Default: nearest MSE-median seed per system/dt/method; --model infers its own seed.")
    parser.add_argument("--dt", type=float, help="Sampling interval; default: each system's configured dt, or --model JSON metadata.")
    parser.add_argument("--initial-state", type=float, nargs=2, metavar=("X1", "X2"))
    parser.add_argument("--display-steps", type=int, help="Integration steps; Duffing default: 700.")
    parser.add_argument("--eval-dt", type=float, default=RK45_MAX_STEP, help="RK4 integration step; default: 0.01.")
    parser.add_argument("--output", type=Path, help="One new .svg/.png/.pdf file; otherwise use the default phase output directory. Requires one system.")
    parser.add_argument("--median-seed", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output-dir", type=Path, help="Directory for new phase figures; existing files are never replaced.")
    parser.add_argument("--name", default="initial_state", help="Legacy comparison filename suffix.")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="svg", help="Legacy comparison format; --output uses its suffix.")
    parser.add_argument("--annotate", action="store_true", help="Show variable axes and a Truth/method legend for a standalone figure.")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()
    if not math.isfinite(args.eval_dt) or args.eval_dt <= 0:
        parser.error("--eval-dt must be finite and positive")
    if args.dt is not None and (not math.isfinite(args.dt) or args.dt <= 0):
        parser.error("--dt must be finite and positive")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.display_steps is not None and args.display_steps < 1:
        parser.error("--display-steps must be at least 1")
    if args.dpi < 1:
        parser.error("--dpi must be at least 1")
    if args.median_seed and args.seed is not None:
        parser.error("--median-seed and --seed are mutually exclusive")
    if args.model is not None and (args.system == "all" or args.median_seed):
        parser.error("--model requires an explicit single --system and cannot use --median-seed")
    if args.model is not None and (args.input is not None or args.input_root is not None):
        parser.error("Use --model or CSV input selection, not both")
    if args.model is not None and args.method and (len(args.method) != 1 or "all" in args.method):
        parser.error("--model accepts one --method label")
    if args.output is not None and args.output_dir is not None:
        parser.error("Use either --output or --output-dir")
    systems = list(SYSTEM_LABELS) if args.system == "all" else [args.system]
    if args.output is not None and len(systems) != 1:
        parser.error("--output saves one system; choose a single --system")
    try:
        configs = SYSTEM_RUN_CONFIGS if args.model is not None else configure_saved_equations(systems, args.method, args.dt, args.seed, args.input, args.input_root)
        output_dir = args.output_dir if args.output_dir is not None else default_output_directory("phase")
        jobs = []
        for system in systems:
            config = configs[system]
            if args.model is None:
                equation_choices = {method: Path(path) for method, path in config["equations"].items()}
                dt = float(config["dt"])
                selection = "median" if args.seed is None else f"seed{args.seed}"
                output = args.output if args.output is not None else output_dir / f"phase_{system}_dt{format_dt(dt)}_{selection}_{args.name}.{args.format}"
            else:
                equation_choices, dt = single_model_configuration(args)
                method = next(iter(equation_choices))
                output = args.output if args.output is not None else output_dir / f"phase_{system}_{method}_dt{format_dt(dt)}.{args.format}"
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite {output}; choose a new output path")
            initial_state = config["initial_state"] if args.initial_state is None else args.initial_state
            steps = int(config["display_steps"]) if args.display_steps is None else args.display_steps
            jobs.append((system, equation_choices, dt, initial_state, steps, args.eval_dt, output, args.dpi, args.annotate))
        for job in jobs:
            plot_phase(*job)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
