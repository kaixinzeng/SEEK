import random
import inspect
import os, json, argparse, time, warnings
import re
from itertools import product
from math import ceil, comb
import numpy as np
import sympy as sp

import pysindy as ps
from pysindy.feature_library import CustomLibrary, PolynomialLibrary
from pysindy.optimizers import SR3
from tqdm import tqdm

# A one-dimensional ODE time grid is valid for WeakPDELibrary.  Some PySINDy
# versions nevertheless attach two axis labels to it and emit this warning.
warnings.filterwarnings("ignore")

FITNESS_COMPLEXITY_WEIGHT = 0.1
FITNESS_COMPLEXITY_SCALE = 200.0

def _ensure_dir(p):
    if p and not os.path.isdir(p):
        os.makedirs(p, exist_ok=True)

def _names_from_powers(powers):
    names = []
    for exp in powers:  # exp: array of length d, each entry is exponent
        terms = []
        for i, e in enumerate(exp):
            if e > 0:
                terms += [f"x({i+1})"] * int(e)
        if len(terms) == 0:
            names.append("1")
        else:
            names.append("*".join(terms))
    return names

def _normalize_feature_name(nm):
    nm = str(nm).strip()
    if nm == "":
        return "1"

    def _normalize_var(tok):
        tok = tok.strip()
        if tok.startswith("x(") and tok.endswith(")"):
            return tok
        if tok.startswith("x") and tok[1:].isdigit():
            return f"x({int(tok[1:]) + 1})"
        return tok

    parts = []
    for tok in nm.replace("*", " ").split():
        tok = tok.strip()
        if tok == "":
            continue
        if tok.startswith("sin(") and tok.endswith(")"):
            parts.append(f"sin({_normalize_var(tok[4:-1])})")
        elif tok.startswith("cos(") and tok.endswith(")"):
            parts.append(f"cos({_normalize_var(tok[4:-1])})")
        elif tok.startswith("x") and "^" in tok:
            base, p_str = tok.split("^")
            parts += [_normalize_var(base)] * int(p_str)
        elif tok.startswith("x"):
            parts.append(_normalize_var(tok))
        else:
            parts.append(tok)
    return "*".join(parts) if parts else "1"

def _library_label(library_terms):
    terms = list(library_terms)
    if terms == ["polynomial"]:
        return "polynomial"
    if terms == ["polynomial", "sin", "cos"]:
        return "polynomial_sin_cos"
    return "_".join(terms)

def _sin_feature(x):
    return np.sin(x)

def _cos_feature(x):
    return np.cos(x)

def _build_function_library(polyorder, library_terms, include_bias=False):
    library_terms = list(library_terms)
    if "polynomial" not in library_terms:
        raise ValueError("library_terms must include 'polynomial'")

    function_library = PolynomialLibrary(
        degree=polyorder,
        include_bias=include_bias
    )

    if library_terms == ["polynomial"]:
        return function_library

    if library_terms != ["polynomial", "sin", "cos"]:
        raise ValueError(
            "Only ['polynomial'] and ['polynomial', 'sin', 'cos'] are supported"
        )

    trig_lib = CustomLibrary(
        library_functions=[_sin_feature, _cos_feature],
        function_names=[
            lambda x: f"sin({x})",
            lambda x: f"cos({x})",
        ],
        include_bias=False,
    )
    return function_library + trig_lib

def format_equations(
    C, names, state_dim, topk=None, thresh=0.0, coefficient_format="+.5f"
):
    lines = []
    Dp = min(len(names), C.shape[0]) 

    for j in range(state_dim):
        coef = C[:Dp, j]  # shape (Dp,)
        idx = np.arange(Dp)
        if thresh is not None and thresh > 0:
            idx = idx[np.abs(coef[idx]) >= float(thresh)]
        if topk is not None and topk > 0 and len(idx) > topk:
            take = np.argsort(-np.abs(coef[idx]))[:topk]
            idx = idx[take]
        parts = []
        for i in idx:
            parts.append(f"{coef[i]:{coefficient_format}}*{names[i]}")
        rhs = " ".join(parts) if parts else "0"
        lines.append(f"dx({j+1})/dt = {rhs}")
    return lines

def _split_train_val(X_list, val_ratio=0.25, seed=0):
    rng = np.random.RandomState(seed)
    idx = np.arange(len(X_list))
    rng.shuffle(idx)
    n_val = max(1, int(len(idx) * val_ratio))
    val_idx = idx[:n_val]
    tr_idx = idx[n_val:]
    if len(tr_idx) == 0:
        tr_idx = val_idx
    X_tr = [X_list[i] for i in tr_idx]
    X_val = [X_list[i] for i in val_idx]
    return X_tr, X_val

def build_wsindy_model(
    t_grid,             
    polyorder,
    library_terms,
    K,
    sr3_threshold,       
    sr3_nu,              
    sr3_max_iter,
    include_bias=False
):
    function_library = _build_function_library(
        polyorder=polyorder,
        library_terms=library_terms,
        include_bias=include_bias
    )
    weak_lib = ps.WeakPDELibrary(
        function_library=function_library,
        spatiotemporal_grid=t_grid,  
        include_bias=False,
        K=K,
        H_xt=0.2 * float(t_grid[-1] - t_grid[0])
    )
    lam = SR3.calculate_l0_weight(sr3_threshold, sr3_nu)
    optimizer = SR3(
        reg_weight_lam=lam,
        regularizer="L0",
        relax_coeff_nu=sr3_nu,
        max_iter=sr3_max_iter,
        tol=1e-10,
        normalize_columns=True,
        verbose=False,
    )
    # PySINDy 2.1 uses SINDy for continuous time and removed this keyword.
    model_kwargs = {"optimizer": optimizer, "feature_library": weak_lib}
    if "discrete_time" in inspect.signature(ps.SINDy).parameters:
        model_kwargs["discrete_time"] = False
    model = ps.SINDy(**model_kwargs)
    return model

def _coeff_and_names_from_model(model, state_dim):
    C_raw = np.asarray(model.coefficients(), dtype=float)
    weak_lib = model.feature_library
    inner_lib = getattr(weak_lib, "function_library", None)
    if inner_lib is not None and hasattr(inner_lib, "powers_"):
        powers = inner_lib.powers_
        names = _names_from_powers(powers)  # ['x(1)', 'x(2)', 'x(1)*x(2)', ...]
        n_terms = len(names)
    else:
        raw_names = model.get_feature_names()
        names = [_normalize_feature_name(nm) for nm in raw_names]
        n_terms = len(names)
    expected_shape = (state_dim, n_terms)
    if C_raw.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected coefficient shape {C_raw.shape}, "
            f"expected PySINDy shape {expected_shape}"
        )
    C_hat = C_raw.T
    return C_hat, names

def fit_and_eval_wsindy(
    X_list,          # list of arrays, each shape (T,d)
    dt,
    polyorder,
    library_terms,
    K,
    sr3_threshold,
    sr3_nu,
    sr3_max_iter,
    verbose=True,
    include_bias=False,
):
    T = X_list[0].shape[0]
    t_real = np.linspace(0.0, dt * (T - 1), T)
    model = build_wsindy_model(
        t_grid=t_real,
        polyorder=polyorder,
        library_terms=library_terms,
        K=K,
        sr3_threshold=sr3_threshold,
        sr3_nu=sr3_nu,
        sr3_max_iter=sr3_max_iter,
        include_bias=include_bias,
    )
    model.fit(
        X_list,
        t=t_real,
    )
    d = X_list[0].shape[1]  
    C_hat, names = _coeff_and_names_from_model(model, state_dim=d)
    if verbose:
        for out_idx in range(d):
            terms_str = []
            for term_idx, coef in enumerate(C_hat[:, out_idx]):
                if abs(coef) > 1e-6:
                    terms_str.append(f"{coef:+.5f}*{names[term_idx]}")
            rhs = " ".join(terms_str) if terms_str else "0"
            print(f"dx({out_idx+1})/dt = {rhs}")
    return C_hat, names

def _eval_basis_from_names(x, names):
    phi = np.ones(len(names), dtype=float)
    for k, nm in enumerate(names):
        nm = nm.strip()
        if nm == "" or nm == "1":
            continue
        value = 1.0
        for part in nm.split("*"):
            part = part.strip()
            if part.startswith("x(") and part.endswith(")"):
                j = int(part[2:-1]) - 1
                value *= x[j]
            elif part.startswith("sin(x(") and part.endswith("))"):
                j = int(part[6:-2]) - 1
                value *= np.sin(x[j])
            elif part.startswith("cos(x(") and part.endswith("))"):
                j = int(part[6:-2]) - 1
                value *= np.cos(x[j])
            else:
                raise ValueError(f"Unsupported basis term: {part}")
        phi[k] = value
    return phi

def _eval_rhs_from_coeff(x, names, C_hat):
    n_terms = len(names)
    phi = np.ones(n_terms, dtype=float)
    phi[:] = _eval_basis_from_names(x, names)
    dxdt = phi @ C_hat  # -> shape (d,)
    return dxdt

def _rollout_substeps(observation_dt, rollout_dt):
    """Return the number of fine RK4 steps between two observations."""
    if observation_dt <= 0 or rollout_dt <= 0:
        raise ValueError("observation_dt and rollout_dt must be positive")
    substeps = int(round(observation_dt / rollout_dt))
    if substeps < 1 or not np.isclose(
        substeps * rollout_dt, observation_dt, rtol=1e-9, atol=1e-12
    ):
        raise ValueError(
            "observation_dt must be an integer multiple of rollout_dt; "
            f"got observation_dt={observation_dt}, rollout_dt={rollout_dt}"
        )
    return substeps


def _rk4_step(x, step_size, names, C_hat):
    """Advance one step for the autonomous discovered system with classical RK4."""
    k1 = _eval_rhs_from_coeff(x, names, C_hat)
    k2 = _eval_rhs_from_coeff(x + 0.5 * step_size * k1, names, C_hat)
    k3 = _eval_rhs_from_coeff(x + 0.5 * step_size * k2, names, C_hat)
    k4 = _eval_rhs_from_coeff(x + step_size * k3, names, C_hat)
    return x + (step_size / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rollout_mse_autonomous_rk4(
    C_hat,
    names,
    X_val_list,
    observation_dt,
    rollout_dt=0.01,
    clip_x=1e6,
):
    """
    State-value MSE after fine-grid RK4 rollout and observation-grid sampling.
    """
    if len(X_val_list) == 0:
        return np.inf

    substeps = _rollout_substeps(observation_dt, rollout_dt)
    squared_error = 0.0
    n_compared_values = 0

    for Xi in X_val_list:
        Xi = np.asarray(Xi, dtype=float)
        if Xi.ndim != 2 or Xi.shape[0] < 2:
            continue

        n_fine_steps = (Xi.shape[0] - 1) * substeps
        fine_rollout = np.empty((n_fine_steps + 1, Xi.shape[1]), dtype=float)
        fine_rollout[0] = Xi[0]
        x_pred = Xi[0].copy()

        for fine_index in range(1, n_fine_steps + 1):
            with np.errstate(over="ignore", invalid="ignore"):
                x_pred = _rk4_step(x_pred, rollout_dt, names, C_hat)
            if not np.all(np.isfinite(x_pred)):
                return np.inf
            if clip_x is not None:
                x_pred = np.clip(x_pred, -clip_x, clip_x)
            fine_rollout[fine_index] = x_pred

        sampled_rollout = fine_rollout[::substeps]
        if sampled_rollout.shape != Xi.shape:
            raise RuntimeError(
                f"Downsampled rollout shape {sampled_rollout.shape} does not "
                f"match observation shape {Xi.shape}"
            )
        residual = sampled_rollout - Xi
        squared_error += float(np.sum(residual * residual))
        n_compared_values += residual.size

    if n_compared_values == 0:
        return np.inf
    return float(squared_error / n_compared_values)


def _basis_name_to_mdbench_feature(name):
    """Translate HANDI's x(1) notation to a SymPy-compatible feature string."""
    normalized_name = _normalize_feature_name(name)
    return re.sub(r"x\((\d+)\)", r"x\1", normalized_name)


def model_complexity(C_hat, names, coef_tol=1e-10):
    """Match mdbench W-SINDy's to_str -> to_sympy -> complexity workflow."""
    equations = []
    for output_index in range(C_hat.shape[1]):
        coefficients = C_hat[:, output_index]
        active_indices = np.abs(coefficients) > coef_tol
        active_coefficients = coefficients[active_indices]
        active_features = np.asarray(names)[active_indices]

        rhs = ""
        for term_index, (feature, coefficient) in enumerate(
            zip(active_features, active_coefficients)
        ):
            if term_index != 0:
                rhs += " + "
            rhs += f"{coefficient}*{_basis_name_to_mdbench_feature(feature)}"

        # mdbench converts its textual equation with sympify before traversal.
        rhs_expr = sp.sympify(rhs) if rhs else sp.Integer(0)
        lhs_expr = sp.Symbol(f"x{output_index}_t")
        equations.append(sp.Eq(lhs_expr, rhs_expr))

    complexity = 0
    for equation in equations:
        for _ in sp.preorder_traversal(equation.rhs):
            complexity += 1
    return complexity


def mdbench_fitness(
    mse,
    complexity,
    lam=FITNESS_COMPLEXITY_WEIGHT,
    L=FITNESS_COMPLEXITY_SCALE,
):
    """State-rollout accuracy--complexity fitness; larger is better."""
    return float(1.0 / (1.0 + mse) + lam * np.exp(-complexity / L))


def _operator_library_size(state_dim, polyorder, library_terms, include_bias=False):
    """Return P, the number of candidate library terms in one equation."""
    polynomial_terms = comb(state_dim + polyorder, polyorder)
    if not include_bias:
        polynomial_terms -= 1
    trig_terms = 2 * state_dim if list(library_terms) == ["polynomial", "sin", "cos"] else 0
    return polynomial_terms + trig_terms


def wsindy_K_candidates(X_train, polyorder, library_terms, include_bias=False, step=1):
    """Construct the prescribed inclusive K grid.

    Here P is the number of candidate library terms per equation and N_train
    is the number of complete training trajectories.  T is their common length.
    """
    if step < 1:
        raise ValueError("K grid step must be a positive integer")
    n_train = len(X_train)
    if n_train < 1:
        raise ValueError("WSINDy tuning needs at least one training trajectory")
    T, state_dim = X_train[0].shape
    P = _operator_library_size(state_dim, polyorder, library_terms, include_bias)
    K_min = max(1, ceil(P / n_train))
    K_max = 2 * T
    if K_min > K_max:
        raise ValueError(
            f"Empty K grid: K_min={K_min} exceeds K_max={K_max}. "
            "Increase the number/length of training trajectories."
        )
    candidates = list(range(K_min, K_max + 1, step))
    if candidates[-1] != K_max:
        candidates.append(K_max)
    return candidates, P, K_min, K_max


def tune_wsindy(
    X_list,
    dt,
    polyorders,
    library_candidates,
    seed=0,
    val_ratio=0.3,
    K_step=1,
    thresholds=None,
    nus=None,
    max_iter=300,
    rollout_dt=0.01,
    include_bias=False,
    outdir="./wsindy_out"
):
    """Select one model from the global WSINDy hyperparameter grid."""
    tune_start_time = time.perf_counter()
    _ensure_dir(outdir)
    X_tr, X_val = _split_train_val(X_list, val_ratio=val_ratio, seed=seed)
    rollout_substeps = _rollout_substeps(dt, rollout_dt)
    thresholds = list(np.logspace(-5, -1, 10) if thresholds is None else thresholds)
    nus = list((1e-4, 1e-3, 1e-2) if nus is None else nus)
    candidates = []
    K_grids = []
    for polyorder, library_terms in product(polyorders, library_candidates):
        K_values, P, K_min, K_max = wsindy_K_candidates(
            X_tr, polyorder, library_terms, include_bias, K_step
        )
        library_name = _library_label(library_terms)
        K_grids.append({
            "polyorder": polyorder, "library": library_name,
            "library_terms": list(library_terms), "P": P,
            "K_min": K_min, "K_max": K_max, "K_step": K_step,
        })
        candidates.extend(
            (polyorder, list(library_terms), K, threshold, nu, P, K_min, K_max)
            for K, threshold, nu in product(K_values, thresholds, nus)
        )
    trial_records = []
    selected = None
    selected_coefficients = None
    selected_names = None
    print(
        f"[tune] evaluating {len(candidates)} global WSINDy hyperparameter combinations "
        f"across {len(K_grids)} polynomial-order/library configurations"
    )
    for trial_number, (polyorder, library_terms, K, threshold, nu, P, K_min, K_max) in enumerate(tqdm(candidates)):
        library_name = _library_label(library_terms)
        record = {
            "trial_number": trial_number, "state": "COMPLETE", "polyorder": polyorder,
            "library": library_name, "library_terms": list(library_terms), "K": K,
            "threshold": threshold, "nu": nu, "max_iter": max_iter,
            "P": P, "N_train": len(X_tr), "K_min": K_min, "K_max": K_max,
        }
        started = time.perf_counter()
        try:
            C_hat, names = fit_and_eval_wsindy(
                X_tr, dt, polyorder, library_terms, K, threshold, nu, max_iter,
                verbose=False, include_bias=include_bias
            )
            record["mse"] = rollout_mse_autonomous_rk4(
                C_hat, names, X_val, observation_dt=dt, rollout_dt=rollout_dt
            )
            record["complexity"] = model_complexity(C_hat, names)
            record["fitness"] = mdbench_fitness(record["mse"], record["complexity"])
            if np.isfinite(record["fitness"]) and (
                selected is None or record["fitness"] > selected["fitness"]
            ):
                selected, selected_coefficients, selected_names = record, C_hat, names
        except Exception as error:
            record["state"] = "FAILED"
            record["error"] = repr(error)
        record["elapsed_seconds"] = time.perf_counter() - started
        trial_records.append(record)
    if selected is None:
        raise RuntimeError("All WSINDy candidates failed to produce a finite fitness.")

    for record in trial_records:
        record["is_best"] = record is selected
    print(f"[tune] selected { {key: selected[key] for key in ('K', 'threshold', 'nu')} }")
    selection_equations = format_equations(
        selected_coefficients, selected_names, state_dim=selected_coefficients.shape[1],
        topk=None, thresh=0.0
    )
    total_elapsed_seconds = time.perf_counter() - tune_start_time

    # These are selection-stage artifacts fitted only on X_tr, not final outputs.
    np.save(os.path.join(outdir, "X_tr_coefficients.npy"), selected_coefficients)
    with open(os.path.join(outdir, "X_tr_feature_names.txt"), "w", encoding="utf-8") as f:
        for nm in selected_names:
            f.write(nm + "\n")
    with open(os.path.join(outdir, "X_tr_equations.txt"), "w", encoding="utf-8") as f:
        for line in selection_equations:
            f.write(line + "\n")
    with open(os.path.join(outdir, "X_tr_selection_summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "selection_metric": (
                "1/(1+validation_state_mse)"
                f"+{FITNESS_COMPLEXITY_WEIGHT:g}"
                f"*exp(-complexity/{FITNESS_COMPLEXITY_SCALE:g})"
            ),
            "rollout_integrator": "RK4",
            "observation_dt": dt,
            "rollout_dt": rollout_dt,
            "rollout_substeps_per_observation": rollout_substeps,
            "val_ratio": val_ratio,
            "N_train": len(X_tr), "K_grids": K_grids,
            "threshold_candidates": thresholds, "nu_candidates": nus,
            "selected": selected,
            "train_elapsed_seconds": total_elapsed_seconds,
        }, f, indent=2, ensure_ascii=False)
    with open(os.path.join(outdir, "X_tr_selection_trials.json"), "w", encoding="utf-8") as f:
        json.dump(trial_records, f, indent=2, ensure_ascii=False)

    return {
        "polyorder": selected["polyorder"],
        "library": selected["library"],
        "library_terms": selected["library_terms"],
        "val_ratio": val_ratio,
        "K": selected["K"],
        "threshold": selected["threshold"],
        "nu": selected["nu"],
        "max_iter": max_iter,
        "elapsed_seconds": total_elapsed_seconds,
        "full_fit_seconds": None,
        "best_mse": None,
        "best_complexity": None,
        "best_fitness": None,
        "best_C_hat": None,
        "best_names": None,
        "best_equations": None,
        "selection_mse": selected["mse"],
        "selection_complexity": selected["complexity"],
        "selection_fitness": selected["fitness"],
        "selection_coefficients": selected_coefficients,
        "selection_feature_names": selected_names,
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed(seed)
    # cudnn.deterministic = True

def _parse_polyorders(polyorders_arg):
    if polyorders_arg is None or str(polyorders_arg).strip() == "":
        raise ValueError("--polyorders must contain at least one integer")

    polyorders = []
    for item in str(polyorders_arg).split(","):
        item = item.strip()
        if item:
            polyorders.append(int(item))

    if len(polyorders) == 0:
        raise ValueError("--polyorders must contain at least one integer")
    return polyorders

def _parse_library_candidates(libraries_arg):
    if libraries_arg is None or str(libraries_arg).strip() == "":
        raise ValueError("--libraries must contain at least one library candidate")

    candidates = []
    for candidate in str(libraries_arg).split(";"):
        candidate = candidate.strip()
        if candidate == "":
            continue
        if candidate == "polynomial_sin_cos":
            terms = ["polynomial", "sin", "cos"]
        else:
            terms = [term.strip() for term in candidate.split(",") if term.strip()]
        if terms not in (["polynomial"], ["polynomial", "sin", "cos"]):
            raise ValueError(
                "--libraries only supports 'polynomial' and 'polynomial,sin,cos'"
            )
        candidates.append(terms)

    if len(candidates) == 0:
        raise ValueError("--libraries must contain at least one library candidate")
    return candidates


def _parse_bool(value):
    """Parse an explicit CLI boolean without bool('False') evaluating true."""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Expected a boolean value, got {value!r}. "
        "Use true/false, yes/no, on/off, or 1/0."
    )

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=r'E:\Essay\HANDI\code_2026\test\dataset\duffing\duff_traj300_N10_dt10.npy',
                        help="Path: numpy .npy, shape (N,T,d)")
    parser.add_argument("--dt", type=float, default=0.1,
                        help="Observation/training-data sampling interval")
    parser.add_argument("--rollout_dt", type=float, default=0.01,
                        help="Fine RK4 simulation interval; canonical uses 0.01")
    parser.add_argument("--polyorders", type=str, default="1,2,3",
                        help="Comma-separated candidate polynomial orders, e.g. 3 or 2,3,4. "
                             "Each order is evaluated by exhaustive grid search.")
    parser.add_argument("--libraries", type=str, default="polynomial; polynomial,sin,cos",
                        help="Semicolon-separated function library candidates. "
                             "Supported: polynomial; polynomial,sin,cos")
    parser.add_argument(
        "--include_bias", "--include-bias",
        dest="include_bias",
        type=_parse_bool,
        nargs="?",
        const=True,
        default=False,
        help="Include a constant term in the polynomial library (default: false)",
    )
    parser.add_argument("--outdir", type=str, default=r"E:\Essay\HANDI\code_2025\fixed_point\wsindy_out\wsindy_out_4")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--tune", action="store_true", default=True)
    parser.add_argument("--val_ratio", type=float, default=0.3,
                    help="Validation trajectory ratio for tuning")

    parser.add_argument("--K_step", type=int, default=2,
                        help="Inclusive K-grid step; K bounds are calculated automatically.")
    parser.add_argument("--thresholds", type=str,
                        default=",".join(f"{value:.16g}" for value in np.logspace(-5, -1, 5)),
                        help="Comma-separated SR3 threshold grid.")
    parser.add_argument("--nus", type=str,
                        default=",".join(f"{value:.16g}" for value in np.logspace(-3, 0, 4)),
                        help="Comma-separated SR3 relaxation-nu grid.")
    parser.add_argument("--optimizer_max_iter", type=int, default=300)
    args = parser.parse_args()

    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError("--val_ratio must be in (0, 1)")
    if args.K_step <= 0:
        raise ValueError("--K_step must be a positive integer")
    if args.optimizer_max_iter <= 0:
        raise ValueError("--optimizer_max_iter must be a positive integer")
    rollout_substeps = _rollout_substeps(args.dt, args.rollout_dt)
    thresholds = [float(value.strip()) for value in args.thresholds.split(",") if value.strip()]
    nus = [float(value.strip()) for value in args.nus.split(",") if value.strip()]
    if not thresholds or not nus or any(value <= 0 or not np.isfinite(value) for value in thresholds + nus):
        raise ValueError("--thresholds and --nus must contain positive finite values")
    
    set_seed(args.seed)
    _ensure_dir(args.outdir)
    Xall = np.load(args.data)  
    assert Xall.ndim == 3
    N, T, d = Xall.shape
    X_list = [Xall[i] for i in range(N)]
    polyorders = _parse_polyorders(args.polyorders)
    library_candidates = _parse_library_candidates(args.libraries)
    # print(library_candidates)

    training_start_time = time.perf_counter()

    if args.tune:
        print("[cfg] tuning one global polyorder/library/K/threshold/nu grid")
        best = tune_wsindy(
            X_list=X_list,
            dt=args.dt,
            polyorders=polyorders,
            library_candidates=library_candidates,
            seed=args.seed,
            val_ratio=args.val_ratio,
            K_step=args.K_step,
            thresholds=thresholds,
            nus=nus,
            max_iter=args.optimizer_max_iter,
            rollout_dt=args.rollout_dt,
            include_bias=args.include_bias,
            outdir=args.outdir,
        )

        selected_polyorder = best["polyorder"]
        selected_library = best["library"]
        selected_library_terms = best["library_terms"]

        if best.get("best_C_hat") is None:
            _, X_val = _split_train_val(X_list, val_ratio=args.val_ratio, seed=args.seed)
            full_fit_start_time = time.perf_counter()
            C_hat, names = fit_and_eval_wsindy(
                X_list,
                dt=args.dt,
                polyorder=selected_polyorder,
                library_terms=selected_library_terms,
                K=best["K"],
                sr3_threshold=best["threshold"],
                sr3_nu=best["nu"],
                sr3_max_iter=best["max_iter"],
                verbose=False,
                include_bias=args.include_bias,
            )
            full_fit_seconds = time.perf_counter() - full_fit_start_time
            complexity = model_complexity(C_hat, names)
            mse = rollout_mse_autonomous_rk4(
                C_hat,
                names,
                X_val,
                observation_dt=args.dt,
                rollout_dt=args.rollout_dt,
            )
            fitness = mdbench_fitness(mse, complexity)
            best["best_C_hat"] = C_hat
            best["best_names"] = names
            best["full_fit_seconds"] = full_fit_seconds
            best["best_mse"] = mse
            best["best_complexity"] = complexity
            best["best_fitness"] = fitness
            best["best_equations"] = format_equations(
                C_hat, names,
                state_dim=C_hat.shape[1],
                topk=None, thresh=0.0
            )
        else:
            C_hat          = best["best_C_hat"]
            names          = best["best_names"]
            full_fit_seconds = best.get("full_fit_seconds")
            mse             = best["best_mse"]
            complexity     = best["best_complexity"]
            fitness        = best["best_fitness"]

        print("[cfg] best params: ",
              {k: best[k] for k in ["polyorder", "library", "K", "threshold", "nu", "max_iter"]})
        print(f"[cfg] selection validation fitness  = {best['selection_fitness']}")
        print(f"[cfg] selection validation state MSE = {best['selection_mse']}")
        print(f"[cfg] selection validation complexity = {best['selection_complexity']}")
        print(f"[cfg] best fitness (full val)      = {best['best_fitness']}")
        print(f"[cfg] best state MSE (full val)    = {best['best_mse']}")
        print(f"[cfg] best complexity (full val)   = {best['best_complexity']}")
        print(f"[cfg] full-data fit time (s)        = {full_fit_seconds}")
        print("[best equations]")
        for line in best["best_equations"]:
            print(line)

    else:
        if len(polyorders) != 1:
            raise ValueError("--tune is disabled, so --polyorders must contain exactly one order")
        if len(library_candidates) != 1:
            raise ValueError("--tune is disabled, so --libraries must contain exactly one candidate")
        fixed_polyorder = polyorders[0]
        fixed_library_terms = library_candidates[0]
        fixed_params = {"K": 20, "threshold": 1e-3, "nu": 1e-2, "max_iter": 2000}  # K 20
        print(f"[cfg] fixed params: {fixed_params}")

        C_hat, names = fit_and_eval_wsindy(
            X_list,
            dt=args.dt,
            polyorder=fixed_polyorder,
            library_terms=fixed_library_terms,
            K=fixed_params["K"],
            sr3_threshold=fixed_params["threshold"],
            sr3_nu=fixed_params["nu"],
            sr3_max_iter=fixed_params["max_iter"],
            verbose=True,
            include_bias=args.include_bias
        )
        mse = None
        complexity = model_complexity(C_hat, names)
        fitness = None
        selected_polyorder = fixed_polyorder
        selected_library = _library_label(fixed_library_terms)
        selected_library_terms = fixed_library_terms

    training_elapsed_seconds = time.perf_counter() - training_start_time
    np.save(os.path.join(args.outdir, "coeff_hat.npy"), C_hat)
    with open(os.path.join(args.outdir, "feature_names.txt"),
              "w", encoding="utf-8") as f:
        for nm in names:
            f.write(nm + "\n")
    if mse is not None:
        with open(os.path.join(args.outdir, "mse.txt"),
                  "w", encoding="utf-8") as f:
            f.write(f"{mse:.17g}\n")
    final_eq_lines = format_equations(
        C_hat, names,
        state_dim=C_hat.shape[1],
        topk=None,
        thresh=5e-6,
        coefficient_format="+.5f",
    )
    with open(os.path.join(args.outdir, "equations.txt"),
              "w", encoding="utf-8") as f:
        for line in final_eq_lines:
            f.write(line + "\n")
    canonical_eq_lines = format_equations(
        C_hat, names,
        state_dim=C_hat.shape[1],
        topk=None,
        thresh=1e-10,
        coefficient_format="+.11f",
    )
    with open(os.path.join(args.outdir, "equations_canonical.txt"),
              "w", encoding="utf-8") as f:
        for line in canonical_eq_lines:
            f.write(line + "\n")
    params_to_dump = {
        "dt": args.dt,
        "polyorder": selected_polyorder,
        "library": selected_library,
        "val_ratio": args.val_ratio,
        "tuned": bool(args.tune),
        "best_mse": mse,
        "best_complexity": complexity,
        "best_fitness": fitness,
        "rollout_integrator": "RK4",
        "rollout_dt": args.rollout_dt,
        "rollout_substeps_per_observation": rollout_substeps,

    }
    if args.tune:
        params_to_dump.update({
            "K": best["K"],
            "threshold": best["threshold"],
            "nu": best["nu"],
            "max_iter": best["max_iter"],
            "polyorder_candidates": args.polyorders.split(","),
            "library_candidates":library_candidates,
            "train_elapsed_seconds": best.get("elapsed_seconds"),
            "full_fit_seconds": best.get("full_fit_seconds"),
            "total_elapsed_seconds": training_elapsed_seconds,
        })
    else:
        params_to_dump.update({
            "K": 20,
            "threshold": 1e-3,
            "nu": 1e-2,
            "max_iter": 2000,
        })
    with open(os.path.join(args.outdir, "params.json"),
              "w", encoding="utf-8") as f:
        json.dump(params_to_dump, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
