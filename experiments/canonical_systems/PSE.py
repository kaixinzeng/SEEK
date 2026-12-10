import os
import ast
import re
import time
import click
import numpy as np
import pandas as pd
import yaml


def load_pse_data(data_path, target_dim, dt, save_derivative_csv=True):
    if data_path.endswith(".csv"):
        df = pd.read_csv(data_path, header=None)
        input_data = df.values[:, :-1].reshape(len(df), -1)
        output_data = df.values[:, -1].reshape(len(df), 1)
        return input_data, output_data, data_path

    data = np.load(data_path)
    if data.ndim != 3:
        raise ValueError(f"Expected npy data with shape (num_traj, num_points, dim), got {data.shape}")

    if dt is None:
        raise ValueError("Could not infer dt from npy filename. Please pass --dt, e.g. --dt 0.1")

    dim_index = parse_target_dim(target_dim, data.shape[-1])

    derivatives = compute_derivatives(data, dt)

    input_data = data.reshape(-1, data.shape[-1])
    output_data = derivatives[:, :, dim_index].reshape(-1, 1)
    saved_csv_path = None
    if save_derivative_csv:
        saved_csv_path = build_derivative_csv_path(data_path, target_dim)
        save_pse_csv(input_data, output_data, saved_csv_path)

    return input_data, output_data, saved_csv_path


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
                "n_sample_variables": 3,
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

    # best_operator_result = min(
    #     operator_results,
    #     key=lambda result: result["best_expression"]["loss"],
    # )
    best_operator_result = max(
        operator_results,
        key=lambda result: result["best_expression"]["reward"],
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

dt = 0.1
dim = 'all'
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
default_data = os.path.join(PROJECT_ROOT, 'Fixed point', 'data', 'fixed_point_traj30_N15_dt10.npy')

@click.command()
@click.option("--experiment_name", default="fixed_pse", type=str, help="experiment_name")
@click.option("--yaml_file", default=f"=fixed_{int(dt*100)}_{dim}_result.yaml", type=str, help="experiment_name")
@click.option("--gpu_index", "-g", default=0, type=int, help="gpu index used")
@click.option("--operators","-l",default="['Add', 'Sub', 'Mul', 'SemiDiv','Identity', 'Pow2', 'Pow3','Sin', 'Cos', 'Tanh', 'Abs', 'Exp']",help="operator library")
@click.option("--n_down_sample","-d",default=300,type=int,help="n sample to downsample in PSRN for speeding up")
@click.option("--n_inputs","-i",default=3,type=int,help="PSRN input size (n variables + n constants)")
@click.option("--seed", "-s", default=0, type=int, help="seed")
@click.option("--topk","-k",default=10,type=int,help="number of best expressions to take from PSRN to fit")
@click.option("--use_constant", "-c", default=True, type=bool, help="use const in PSE")
@click.option("--probe","-o",default="dx:-3*x1-x0**3-x0*x1**2;dy:3*x0-x1**3-x0**2*x1", type=str, help="expression probe. Use one global probe, a list matching --dim, or per-dim mapping like \"dx:expr;dy:expr\"")
@click.option("--threshold", default=1e-2, type=float, help="fit threshold used by PSRN")
@click.option("--input", "--datapath", "-q", "datapath", default=default_data, type=click.Path(exists=True, dir_okay=False), help="path to npy trajectory file or legacy csv file")
@click.option("--output-dir", default=os.path.join(PROJECT_ROOT, "results", "PSE_results"), type=click.Path(file_okay=False), help="output root; experiment/dt/seed directories are created below it")
@click.option("--dim", default="all", type=str, help="target derivative dimensions, e.g. all, dx, dx,dy,dz, or 0-based indexes")
@click.option("--dt", "data_dt", default=dt, type=float, help="time step of npy trajectories")
@click.option("--save_derivative_csv", default=True, type=bool, help="save npy-derived data in legacy csv format")
@click.option("--use_cpu",default=False,type=bool,help="use cpu")
@click.option("--time_limit", default=3600, type=int, help="time limit (s)")
def main(experiment_name, yaml_file, gpu_index, operators, n_down_sample, n_inputs, seed, topk, use_constant, probe, datapath, dim, data_dt, save_derivative_csv, use_cpu, time_limit, threshold, output_dir):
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

    log_dir = os.path.join(output_dir, experiment_name, f"dt{data_dt}", f"seed{seed}")
    os.makedirs(log_dir, exist_ok=True)

    dimension_results = []
    all_dimensions_start = time.time()
    for target_dim in target_dims:
        dimension_results.append(
            run_one_dimension(
                PSRN_Regressor=PSRN_Regressor,
                data_path=data_path,
                target_dim=target_dim,
                data_dt=data_dt,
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

    result_config = {
        "experiment": experiment_name,
        "data_path": data_path,
        "target_dims": target_dims,
        "probe_by_dim": probe_by_dim,
        "dt": data_dt,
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

    config_path = os.path.join(log_dir, yaml_file)
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(result_config, f, allow_unicode=True, sort_keys=False)

    print(f"✅ Expression and config saved to: {config_path}")

if __name__ == "__main__":
    main()
