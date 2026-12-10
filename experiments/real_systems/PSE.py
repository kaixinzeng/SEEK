
# BEGIN REAL-SYSTEM ENTRY
if __name__ == "__main__":
    from utils.run_experiment import dispatch as _dispatch_real_system
    _dispatch_real_system("PSE")
# END REAL-SYSTEM ENTRY

import os
import ast
import re
import time
import click
import numpy as np
import pandas as pd
import yaml


# Shared default PSRN/PSE library for the real-system experiments.  A single
# flat list is interpreted as one operator group by ``parse_operator_groups``.
DEFAULT_OPERATOR_LIBRARY = (
    "Add",
    "Sub",
    "Mul",
    "SemiDiv",
    "Identity",
    "Pow2",
    "Pow3",
    "Sin",
    "Cos",
    "Tanh",
    "Abs",
    "Exp",
)
DEFAULT_OPERATOR_LIBRARY_TEXT = repr(list(DEFAULT_OPERATOR_LIBRARY))


def load_trajectory_array(data_path):
    data = np.asarray(np.load(data_path), dtype=float)
    if data.ndim == 2:
        data = data[None, ...]
    if data.ndim != 3 or data.shape[1] < 3:
        raise ValueError(
            f"Expected npy data with shape (num_traj, num_points, dim), got {data.shape}"
        )
    if not np.all(np.isfinite(data)):
        raise ValueError("Trajectory data contains non-finite values")
    return data


def chronological_prefix(data, train_ratio):
    split_index = int(np.floor(train_ratio * data.shape[1]))
    if split_index < 3:
        raise ValueError("The model-development prefix must contain at least three points")
    return data[:, :split_index].copy(), split_index


def load_pse_data(
    data_path, target_dim, dt, train_ratio=0.8, save_derivative_csv=True
):
    if data_path.endswith(".csv"):
        df = pd.read_csv(data_path, header=None)
        input_data = df.values[:, :-1].reshape(len(df), -1)
        output_data = df.values[:, -1].reshape(len(df), 1)
        return input_data, output_data, data_path

    data = load_trajectory_array(data_path)

    if dt is None:
        raise ValueError("Could not infer dt from npy filename. Please pass --dt, e.g. --dt 0.1")

    data, _ = chronological_prefix(data, train_ratio)
    dim_index = parse_target_dim(target_dim, data.shape[-1])

    derivatives = compute_derivatives(data, dt)

    input_data = data.reshape(-1, data.shape[-1])
    output_data = derivatives[:, :, dim_index].reshape(-1, 1)
    saved_csv_path = None
    if save_derivative_csv:
        saved_csv_path = build_derivative_csv_path(data_path, target_dim)
        save_pse_csv(input_data, output_data, saved_csv_path)

    return input_data, output_data, saved_csv_path


def parse_trajectory_indices(value, size):
    if value is None:
        return list(range(size))
    indices = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    if not indices or min(indices) < 0 or max(indices) >= size:
        raise ValueError("--test-trajectory-indices is empty or out of range")
    return indices


def prepare_test_trajectories(
    development_data_path,
    development_count,
    state_dim,
    train_ratio,
    data_dt,
    test_data,
    test_dt,
    test_trajectory_indices,
    test_standardize_mean,
    test_standardize_std,
):
    if test_data is None:
        full = load_trajectory_array(development_data_path)
        source = development_data_path
        resolved_dt = data_dt
        indices = list(range(development_count))
    else:
        full_all = load_trajectory_array(test_data)
        indices = parse_trajectory_indices(test_trajectory_indices, len(full_all))
        full = full_all[indices]
        source = test_data
        resolved_dt = test_dt
        if full.shape[0] != development_count or full.shape[-1] != state_dim:
            raise ValueError(
                "Selected --test-data must match --datapath in trajectory count and state dimension"
            )
        if test_standardize_mean is not None:
            mean = np.asarray(np.load(test_standardize_mean), dtype=float).reshape(-1)
            std = np.asarray(np.load(test_standardize_std), dtype=float).reshape(-1)
            if mean.shape != (state_dim,) or std.shape != (state_dim,):
                raise ValueError("Test mean/std must match the state dimension")
            if np.any(~np.isfinite(std)) or np.any(std <= 0):
                raise ValueError("Test standard deviations must be positive and finite")
            full = (full - mean) / std

    split_index = int(np.floor(train_ratio * (full.shape[1] - 1))) + 1
    test = full[:, split_index:].copy()
    if test.shape[1] < 3:
        raise ValueError("The untouched test suffix must contain at least three points")
    return test, float(resolved_dt), source, indices, split_index


def compute_derivatives(data, dt):
    from findiff import Diff

    diff = Diff(0, dt)
    derivatives = np.empty_like(data, dtype=float)
    for i in range(data.shape[0]):
        derivatives[i] = diff(data[i])
    return derivatives


def build_derivative_csv_path(data_path, target_dim):
    base_path, _ = os.path.splitext(data_path)
    return f"{base_path}_{target_dim}.csv"


def save_pse_csv(input_data, output_data, csv_path):
    csv_dir = os.path.dirname(csv_path)
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)

    csv_data = np.concatenate([input_data, output_data], axis=1)
    pd.DataFrame(csv_data).to_csv(csv_path, index=False, header=False)
    print(f"Derivative csv saved to: {csv_path}")


def parse_target_dim(target_dim, n_dims):
    if target_dim.startswith("d") and target_dim[1:].isalpha():
        dim_index = ord(target_dim[1:].lower()) - ord("x")
    else:
        dim_index = int(target_dim)

    if dim_index < 0 or dim_index >= n_dims:
        raise ValueError(f"target_dim {target_dim!r} maps to index {dim_index}, but data has {n_dims} dimensions")
    return dim_index


def make_target_dim_name(dim_index):
    if 0 <= dim_index < 3:
        return f"d{chr(ord('x') + dim_index)}"
    return str(dim_index)


def infer_n_dims(data_path):
    if data_path.endswith(".csv"):
        raise ValueError("Cannot infer all dimensions from a legacy csv file. Please pass one target dim with --dim.")

    data = np.load(data_path, mmap_mode="r")
    if data.ndim != 3:
        raise ValueError(f"Expected npy data with shape (num_traj, num_points, dim), got {data.shape}")
    return data.shape[-1]


def parse_target_dims(target_dims, data_path):
    if isinstance(target_dims, (list, tuple)):
        return [str(target_dim).strip() for target_dim in target_dims]

    dim_text = str(target_dims).strip()
    if dim_text.lower() == "all":
        return [make_target_dim_name(dim_index) for dim_index in range(infer_n_dims(data_path))]

    try:
        parsed = ast.literal_eval(dim_text)
    except (ValueError, SyntaxError):
        parsed = None

    if isinstance(parsed, (list, tuple)):
        dims = [str(target_dim).strip() for target_dim in parsed]
    else:
        dims = [target_dim.strip() for target_dim in dim_text.split(",")]

    dims = [target_dim for target_dim in dims if target_dim]
    if not dims:
        raise ValueError(f"Invalid target dims: {target_dims!r}")
    return dims


def parse_dimension_probes(probe, target_dims):
    if probe is None:
        return {target_dim: None for target_dim in target_dims}

    probe_text = str(probe).strip()
    if not probe_text or probe_text.lower() == "none":
        return {target_dim: None for target_dim in target_dims}

    try:
        parsed = ast.literal_eval(probe_text)
    except (ValueError, SyntaxError):
        parsed = None

    if isinstance(parsed, dict):
        probe_map = {str(key).strip(): value for key, value in parsed.items()}
        unknown_dims = sorted(set(probe_map) - set(target_dims))
        if unknown_dims:
            raise ValueError(f"Probe mapping has unknown dims {unknown_dims}, target dims are {target_dims}")
        return {
            target_dim: None if probe_map.get(target_dim) is None else str(probe_map[target_dim])
            for target_dim in target_dims
        }

    if isinstance(parsed, (list, tuple)):
        if len(parsed) != len(target_dims):
            raise ValueError(
                f"Probe list has {len(parsed)} items, but target dims has {len(target_dims)} items"
            )
        return {
            target_dim: None if current_probe is None else str(current_probe)
            for target_dim, current_probe in zip(target_dims, parsed)
        }

    separators = [";"] if ";" in probe_text else [","]
    parts = [part.strip() for part in probe_text.split(separators[0]) if part.strip()]
    if parts and all(":" in part for part in parts):
        probe_map = {}
        for part in parts:
            target_dim, current_probe = part.split(":", 1)
            probe_map[target_dim.strip()] = current_probe.strip() or None
        unknown_dims = sorted(set(probe_map) - set(target_dims))
        if unknown_dims:
            raise ValueError(f"Probe mapping has unknown dims {unknown_dims}, target dims are {target_dims}")
        return {target_dim: probe_map.get(target_dim) for target_dim in target_dims}

    return {target_dim: probe_text for target_dim in target_dims}


def parse_operator_list(operators):
    if isinstance(operators, (list, tuple)):
        return list(operators)

    try:
        parsed = ast.literal_eval(operators)
    except (ValueError, SyntaxError):
        parsed = [op.strip() for op in operators.split(",") if op.strip()]

    if not isinstance(parsed, (list, tuple)) or not all(isinstance(op, str) for op in parsed):
        raise ValueError(f"Invalid operator list: {operators!r}")
    return list(parsed)


def parse_operator_groups(operators):
    try:
        parsed = ast.literal_eval(operators)
    except (ValueError, SyntaxError):
        parsed = None

    if parsed is not None:
        if (
            isinstance(parsed, (list, tuple))
            and parsed
            and all(isinstance(group, (list, tuple)) for group in parsed)
        ):
            return [parse_operator_list(group) for group in parsed]
        if isinstance(parsed, (list, tuple)) and all(isinstance(op, str) for op in parsed):
            return [list(parsed)]
        raise ValueError(f"Invalid operators: {operators!r}")

    groups = []
    for group_text in operators.split(";"):
        group_text = group_text.strip()
        if group_text:
            groups.append(parse_operator_list(group_text))

    if not groups:
        raise ValueError(f"Invalid operators: {operators!r}")
    return groups


def make_operator_group_name(group_index, operators):
    op_text = "_".join(operators)
    op_text = re.sub(r"[^A-Za-z0-9_]+", "_", op_text).strip("_")
    return f"group_{group_index:02d}_{op_text[:80]}"


def run_one_operator_group(
    PSRN_Regressor,
    Input,
    Output,
    variables_name,
    operators,
    use_constant,
    device,
    time_limit,
    n_inputs,
    n_down_sample,
    probe,
    topk,
    threshold,
    log_dir,
    yaml_file,
    group_index,
):
    regressor = PSRN_Regressor(
        variables=variables_name,
        use_const=use_constant,
        device=device,
        token_generator_config={
            "base": {
                "has_const": use_constant,
                "tokens": operators
            }
        },
        stage_config={
            "default": {
                "operators": operators,
                "time_limit": time_limit,
                "n_psrn_inputs": n_inputs,
                "n_sample_variables": Input.shape[1],
            },
            "stages": [
                {},
            ],
        },
    )

    start = time.time()
    flag, _ = regressor.fit(
        Input,
        Output,
        n_down_sample=n_down_sample,
        use_threshold=True,
        threshold=threshold,
        probe=probe,
        prun_const=True,
        prun_ndigit=6,
        top_k=topk,
    )
    end = time.time()
    time_cost = end - start

    pareto_ls = regressor.display_expr_table(sort_by='reward')
    if not pareto_ls:
        raise RuntimeError(f"No expressions found for operator group {group_index}: {operators}")

    expr_str, reward, loss, complexity = pareto_ls[0][:4]
    print('Found:', expr_str, 'operators', operators, 'time_cost', time_cost)

    group_name = make_operator_group_name(group_index, operators)

    return {
        "group_index": group_index,
        "group_name": group_name,
        "operators": operators,
        "success": bool(flag),
        "best_expression": {
            "string_form": str(expr_str),
            "reward": float(reward),
            "loss": float(loss),
            "complexity": int(complexity),
            "time_cost_seconds": float(time_cost),
        },
    }


def run_one_dimension(
    PSRN_Regressor,
    data_path,
    target_dim,
    data_dt,
    train_ratio,
    save_derivative_csv,
    operator_groups,
    use_constant,
    device,
    time_limit,
    n_inputs,
    n_down_sample,
    probe,
    topk,
    threshold,
    log_dir,
    yaml_file,
):
    Input, Output, derivative_csv_path = load_pse_data(
        data_path,
        target_dim,
        data_dt,
        train_ratio,
        save_derivative_csv,
    )
    variables_name = [f"x{i}" for i in range(Input.shape[1])]

    operator_results = []
    for group_index, current_operators in enumerate(operator_groups, start=1):
        print(
            f"Running dim {target_dim}, operator group "
            f"{group_index}/{len(operator_groups)}: {current_operators}"
        )
        operator_results.append(
            run_one_operator_group(
                PSRN_Regressor=PSRN_Regressor,
                Input=Input,
                Output=Output,
                variables_name=variables_name,
                operators=current_operators,
                use_constant=use_constant,
                device=device,
                time_limit=time_limit,
                n_inputs=n_inputs,
                n_down_sample=n_down_sample,
                probe=probe,
                topk=topk,
                threshold=threshold,
                log_dir=log_dir,
                yaml_file=yaml_file,
                group_index=group_index,
            )
        )
    dimension_train_time_cost = sum(
        result["best_expression"]["time_cost_seconds"] for result in operator_results
    )

    best_operator_result = min(
        operator_results,
        key=lambda result: result["best_expression"]["loss"],
    )
    best_expression = best_operator_result["best_expression"]
    print(
        "Best operator group for dim",
        target_dim,
        ":",
        best_operator_result["operators"],
        "expression",
        best_expression["string_form"],
        "loss",
        best_expression["loss"],
        "dimension_train_time_cost",
        dimension_train_time_cost,
    )

    return {
        "target_dim": target_dim,
        "probe": probe,
        "success": bool(best_operator_result["success"]),
        "operators": best_operator_result["operators"],
        "expression": best_expression["string_form"],
        "reward": best_expression["reward"],
        "loss": best_expression["loss"],
        "complexity": best_expression["complexity"],
        "selected_operators_time_cost_seconds": best_expression["time_cost_seconds"],
        "all_operators_time_cost_seconds": float(dimension_train_time_cost),
        # "operator_results": operator_results,
    }

def build_equations_txt_file(yaml_file):
    result_base, _ = os.path.splitext(yaml_file)
    return f"{result_base}_equations.txt"


def format_expression_for_equations_txt(expression):
    def replace_var(match):
        return f"x({int(match.group(1)) + 1})"

    return re.sub(r"\bx(\d+)\b", replace_var, str(expression))


def save_equations_txt(dimension_results, txt_path):
    txt_dir = os.path.dirname(txt_path)
    if txt_dir:
        os.makedirs(txt_dir, exist_ok=True)

    lines = []
    for dim_index, result in enumerate(dimension_results, start=1):
        expression = format_expression_for_equations_txt(result["expression"])
        lines.append(f"dx({dim_index})/dt = {expression}")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


def evaluate_test_derivative_nmse(dimension_results, test_data, test_dt):
    """Evaluate the fixed PSE equations on the untouched test suffix."""
    import sympy as sp

    state_dim = test_data.shape[-1]
    states = test_data.reshape(-1, state_dim)
    targets = compute_derivatives(test_data, test_dt).reshape(-1, state_dim)
    symbols = sp.symbols(f"x0:{state_dim}")
    predictions = np.full_like(targets, np.nan, dtype=float)
    evaluated_dimensions = []
    for result in dimension_results:
        dim_index = parse_target_dim(result["target_dim"], state_dim)
        expression = sp.sympify(result["expression"])
        function = sp.lambdify(symbols, expression, modules="numpy")
        values = np.asarray(
            function(*[states[:, index] for index in range(state_dim)]), dtype=float
        )
        if values.ndim == 0:
            values = np.full(len(states), float(values))
        predictions[:, dim_index] = values.reshape(-1)
        evaluated_dimensions.append(dim_index)

    target = targets[:, evaluated_dimensions]
    prediction = predictions[:, evaluated_dimensions]
    if prediction.shape != target.shape or not np.all(np.isfinite(prediction)):
        return float("inf")
    return float(
        np.sum((target - prediction) ** 2) / (np.sum(target**2) + 1e-10)
    )

dt = 0.1
dim = 'all'
default_data = f'fixed_point/fixed_point_traj30_N15_dt10.npy'

@click.command()
@click.option("--experiment_name", default="fixed_pse", type=str, help="experiment_name")
@click.option("--yaml_file", default=f"=fixed_{int(dt*100)}_{dim}_result.yaml", type=str, help="experiment_name")
@click.option("--gpu_index", "-g", default=0, type=int, help="gpu index used")
@click.option(
    "--operators",
    "-l",
    default=DEFAULT_OPERATOR_LIBRARY_TEXT,
    show_default=True,
    help="PSRN operator library or multiple operator groups.",
)
@click.option("--n_down_sample","-d",default=300,type=int,help="n sample to downsample in PSRN for speeding up")
@click.option("--n_inputs","-i",default=3,type=int,help="PSRN input size (n variables + n constants)")
@click.option("--seed", "-s", default=0, type=int, help="seed")
@click.option("--topk","-k",default=10,type=int,help="number of best expressions to take from PSRN to fit")
@click.option("--use_constant", "-c", default=True, type=bool, help="use const in PSE")
@click.option("--probe","-o",default=None, type=str, help="expression probe. Use one global probe, a list matching --dim, or per-dim mapping like \"dx:expr;dy:expr\"")
@click.option("--threshold", default=1e-20, type=float, help="fit threshold used by PSRN")
@click.option("--datapath", "-q", default=default_data, type=str, help="path to npy trajectory file or legacy csv file")
@click.option("--dim", default="all", type=str, help="target derivative dimensions, e.g. all, dx, dx,dy,dz, or 0-based indexes")
@click.option("--dt", "data_dt", default=dt, type=float, help="time step of npy trajectories")
@click.option("--train-ratio", "--train_ratio", default=0.8, type=float, help="first trajectory fraction used for fitting and selection")
@click.option("--test-data", "--test_data", default=None, type=str, help="common high-resolution full trajectory source")
@click.option("--test-dt", "--test_dt", default=None, type=float, help="sampling interval of --test-data")
@click.option("--test-trajectory-indices", "--test_trajectory_indices", default=None, type=str)
@click.option("--test-standardize-mean", "--test_standardize_mean", default=None, type=str)
@click.option("--test-standardize-std", "--test_standardize_std", default=None, type=str)
@click.option(
    "--outdir",
    default=None,
    type=click.Path(file_okay=False, path_type=str),
    help="Optional result root; outputs are written to OUTDIR/dt<dt>.",
)
@click.option("--save_derivative_csv", default=True, type=bool, help="save npy-derived data in legacy csv format")
@click.option("--use_cpu",default=False,type=bool,help="use cpu")
@click.option("--time_limit", default=600, type=int, help="time limit (s)")
def main(experiment_name, yaml_file, gpu_index, operators, n_down_sample, n_inputs, seed, topk, use_constant, probe, datapath, dim, data_dt, train_ratio, test_data, test_dt, test_trajectory_indices, test_standardize_mean, test_standardize_std, outdir, save_derivative_csv, use_cpu, time_limit, threshold):
    if not 0.0 < train_ratio < 1.0:
        raise click.BadParameter("train ratio must lie strictly between zero and one")
    if test_data is not None and (test_dt is None or test_dt <= 0):
        raise click.BadParameter("a positive --test-dt is required with --test-data")
    if test_data is None and test_dt is not None:
        raise click.BadParameter("--test-dt requires --test-data")
    if (test_standardize_mean is None) != (test_standardize_std is None):
        raise click.BadParameter("both test standardization files are required together")
    if not use_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)

    import torch
    from psrn import PSRN_Regressor

    if not use_cpu:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")

    operator_groups = parse_operator_groups(operators)
    data_path = datapath
    target_dims = parse_target_dims(dim, data_path)
    probe_by_dim = parse_dimension_probes(probe, target_dims)

    development_full = load_trajectory_array(data_path)
    development_data, development_split_index = chronological_prefix(
        development_full, train_ratio
    )
    test_trajectories, resolved_test_dt, test_source, test_indices, test_split_index = (
        prepare_test_trajectories(
            data_path,
            len(development_full),
            development_full.shape[-1],
            train_ratio,
            data_dt,
            test_data,
            test_dt,
            test_trajectory_indices,
            test_standardize_mean,
            test_standardize_std,
        )
    )

    result_root = (
        os.path.abspath(outdir)
        if outdir is not None
        else os.path.join(os.getcwd(), "results", "PSE")
    )
    log_dir = os.path.join(result_root, f"dt{data_dt:g}")
    os.makedirs(log_dir, exist_ok=True)
    np.save(os.path.join(log_dir, "development_trajectories.npy"), development_data)
    np.save(os.path.join(log_dir, "test_trajectories.npy"), test_trajectories)

    dimension_results = []
    all_dimensions_start = time.time()
    for target_dim in target_dims:
        dimension_results.append(
            run_one_dimension(
                PSRN_Regressor=PSRN_Regressor,
                data_path=data_path,
                target_dim=target_dim,
                data_dt=data_dt,
                train_ratio=train_ratio,
                save_derivative_csv=save_derivative_csv,
                operator_groups=operator_groups,
                use_constant=use_constant,
                device=device,
                time_limit=time_limit,
                n_inputs=n_inputs,
                n_down_sample=n_down_sample,
                probe=probe_by_dim[target_dim],
                topk=topk,
                threshold=threshold,
                log_dir=log_dir,
                yaml_file=yaml_file,
            )
        )
    all_dimensions_time_cost = time.time() - all_dimensions_start
    all_dimensions_train_time_cost = sum(
        result["all_operators_time_cost_seconds"] for result in dimension_results
    )
    print("All dimensions training time_cost", all_dimensions_train_time_cost)

    equations_txt_file = build_equations_txt_file(yaml_file)
    if os.path.isabs(equations_txt_file):
        equations_txt_path = equations_txt_file
    else:
        equations_txt_path = os.path.join(log_dir, equations_txt_file)
    save_equations_txt(dimension_results, equations_txt_path)
    try:
        test_derivative_nmse = evaluate_test_derivative_nmse(
            dimension_results, test_trajectories, resolved_test_dt
        )
    except Exception as error:
        test_derivative_nmse = float("inf")
        print("Test derivative evaluation failed:", repr(error))
    with open(os.path.join(log_dir, "test_derivative_nmse.txt"), "w", encoding="utf-8") as f:
        f.write(f"{test_derivative_nmse:.17g}\n")

    # Convert saved values to basic serializable types.
    result_config = {
        "experiment": experiment_name,
        "data_path": data_path,
        "target_dims": target_dims,
        "probe_by_dim": probe_by_dim,
        "dt": data_dt,
        "data_split": {
            "protocol": "first_80_percent_development_common_high_resolution_test",
            "train_and_selection_ratio": train_ratio,
            "test_ratio": 1.0 - train_ratio,
            "development_split_index": development_split_index,
            "development_points_per_trajectory": development_data.shape[1],
            "test_split_index_in_reference": test_split_index,
            "test_points_per_trajectory": test_trajectories.shape[1],
            "test_source": test_source,
            "test_dt": resolved_test_dt,
            "test_trajectory_indices": test_indices,
            "test_standardize_mean": test_standardize_mean,
            "test_standardize_std": test_standardize_std,
            "separate_validation_set": False,
            "test_used_for_selection": False,
        },
        "test_derivative_nmse": test_derivative_nmse,
        "success": all(result["success"] for result in dimension_results),
        "all_dimensions_train_time_cost_seconds": float(all_dimensions_train_time_cost),
        # "all_dimensions_wall_time_cost_seconds": float(all_dimensions_time_cost),
        "dimensions": dimension_results,
        "hyperparameters": {
            "n_inputs": n_inputs,
            "use_constant": use_constant,
            "n_down_sample": n_down_sample,
            "topk": topk,
            "threshold": threshold,
            "seed": seed,
        }
    }

    # Save the run summary as YAML.
    config_path = os.path.join(log_dir, yaml_file)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(result_config, f, allow_unicode=True, sort_keys=False)

    ordered_dims = [parse_target_dim(r["target_dim"], development_full.shape[-1])
                    for r in dimension_results]
    if ordered_dims == list(range(development_full.shape[-1])):
        from pathlib import Path
        from evaluation.run_evaluation import save_pse_test_outputs
        trajectory_metrics = save_pse_test_outputs(
            Path(log_dir), Path(equations_txt_path), test_trajectories,
            resolved_test_dt, data_dt, all_dimensions_train_time_cost, experiment_name,
        )
        print("Trajectory test MSE:", trajectory_metrics["rollout_mse"],
              "valid rate:", trajectory_metrics["rollout_valid_rate"])
    else:
        print("Trajectory test MSE requires all state derivatives in their original order; "
              "only derivative outputs were saved for this partial run.")

    print(f"✅ Expression and config saved to: {config_path}")

if __name__ == "__main__":
    main()
