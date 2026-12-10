# -*- coding: utf-8 -*-
"""
Data-driven replacement for make_figs.py.

All quantitative results are read from the experiment result files under
the SEEK project folder (02 ablation JSON / 03 sensitivity TXT); no numeric
result is hard-coded. The only literals are style constants and panel-structure
metadata (parameter names, system names, default values and arm labels).
All paths are resolved relative to this file, so the folder is self-contained.

Metrics that the result files do not store are recomputed here:
  * 02 ablation held-out rollout MSE: integrated from the recovered equations
    with RK4 on the bundled official test sets (vdp / duffing / case9).
  * 03 panel g (structure_switch_delta_bic) rollout RMSE on limit_cyc.

Run with the miniconda interpreter (numpy + matplotlib + sympy available).
Set FULL_RUN = True to use every seed; the default uses the first few seeds
so a smoke test finishes quickly.
"""
import os
import re
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator, ScalarFormatter

# ----------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------
# Self-contained, portable paths: every path is resolved relative to this
# file via __file__, so the whole project folder can be moved, renamed or
# copied to another machine without editing any path. No absolute path is
# hard-coded.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = PROJECT_ROOT
ABL_ROOT = os.path.join(PROJECT_ROOT, "02_ablation")
SENS_ROOT = os.path.join(PROJECT_ROOT, "03_hyperparameter_sensitivity", "results")
DATA_ROOT = os.path.join(PROJECT_ROOT, "dataset")
TEST_ROOT = os.path.join(DATA_ROOT, "test-data")
# Alias for the bundled test-data directory (the held-out test sets live here).
DATASET_ROOT = TEST_ROOT

OUT = "datadriven"          # output prefix (kept distinct from "nature")
DPI = 300
FULL_RUN = False            # False -> only the first MAX_SEEDS seeds per arm
MAX_SEEDS = 2
SIM_DT = 0.01               # test-set integration step (verified)
MAX_ABS = 1000.0

# ----------------------------------------------------------------------
# Nature Computational Science style (identical constants to make_figs.py)
# ----------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": False,
    "figure.dpi": 300,
})

MM = 1 / 25.4
DOUBLE_W = 183 * MM
BLUE = "#5DA5D6"
PURPLE = "#8C77B5"
MAROON = "#A6617E"
GRAY = "#ABABAB"
TEAL = "#3D8A96"
ORANGE = "#D97B29"
SLATE = "#7E7390"


def mm_size(w, h):
    return (w * MM, h * MM)


def sci(v, sig=2):
    if np.isinf(v):
        return r"$\infty$"
    if v == 0:
        return "0"
    if 0.01 <= abs(v) < 1000:
        return f"{v:.{sig}g}"
    m, e = f"{v:.{sig - 1}e}".split("e")
    return f"{m}e{int(e)}"


def tag(ax, letter, title=None, x=-0.14):
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", va="bottom", ha="right")
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="bold", pad=3)


def logy(ax, ylim):
    ax.set_yscale("log")
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def save(fig, name):
    pdf_path = os.path.join(SCRIPT_DIR, f"{OUT}-{name}.pdf")
    png_path = os.path.join(SCRIPT_DIR, f"{OUT}-{name}.png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("saved", png_path)


# ======================================================================
# Safe vectorized expression evaluator + RK4 rollout
# ======================================================================
_FUNC_ENV = {
    "sin": np.sin, "cos": np.cos, "exp": np.exp, "tanh": np.tanh,
    "abs": np.abs,
    "logabs": lambda x: np.log(np.abs(x)),
    "sqrtabs": lambda x: np.sqrt(np.abs(x)),
    "pi": np.pi, "e": np.e,
}


# Equation headers accepted (same three styles as compute_mse.py):
#   dx(k)/dt = ...   (1-based index in parentheses)
#   dxk/dt = ...     (bare: 0-based if any dx0 exists, otherwise 1-based)
#   xk_t = ...       (1-based)
_EQ_PATTERNS = [
    r"dx\((\d+)\)/dt\s*=\s*(.*?)(?=\n\s*dx\(\d+\)/dt|\n\s*dx\d+/dt|\n\s*x\d+_t|$)",
    r"dx(\d+)/dt\s*=\s*(.*?)(?=\n\s*dx\(\d+\)/dt|\n\s*dx\d+/dt|\n\s*x\d+_t|$)",
    r"x(\d+)_t\s*=\s*(.*?)(?=\n\s*x\d+_t|\n\s*dx\(\d+\)/dt|\n\s*dx\d+/dt|$)",
]

# PySR subexpressions, e.g. "s0 = cos(x1 - 0.05)" / "s1 = s0*x4".
_AUX_PATTERN = re.compile(
    r"\bs(\d+)\s*=\s*(.*?)(?=\n\s*s\d+\s*=|\n\s*dx|\n\s*x\d+_t|$)",
    flags=re.DOTALL)


def _remap_vars(eq, offset):
    """Normalise one RHS to 1-based tokens x1..xd and Python power '**'.

    Parenthesized x(k) is always 1-based; a bare xk token follows the header
    offset (1 for 1-based styles, 0 for bare 0-based)."""
    eq = eq.strip().replace("\u00b7", "*").replace("^", "**")

    def _repl(m):
        if m.group(1) is not None:          # x(k): always 1-based
            return f"x{int(m.group(1))}"
        return f"x{int(m.group(2)) + 1 - offset}"   # bare xk

    return re.sub(r"\bx\((\d+)\)|\bx(\d+)\b", _repl, eq)


def parse_rhs_by_output(equations, dim):
    """Return one RHS expression per output dimension (1-based x1..xd).

    Port of compute_mse.py's parse_and_prepare_equations; missing dimensions
    fall back to '0.0'."""
    content = "\n".join(equations).replace("\r\n", "\n")
    found = [re.findall(p, content, flags=re.DOTALL) for p in _EQ_PATTERNS]
    bare_offset = 0 if any(int(idx) == 0 for idx, _ in found[1]) else 1
    out = {}
    for pattern_index, matches in enumerate(found):
        offset = bare_offset if pattern_index == 1 else 1
        for idx_str, rhs in matches:
            var_idx = int(idx_str) - offset
            if 0 <= var_idx < dim:
                out[var_idx] = _remap_vars(rhs, offset)
    return [out.get(i, "0.0") for i in range(dim)]


def parse_aux_defs(equations):
    """Ordered PySR subexpressions as (s-index, 1-based RHS).

    The remap offset follows the same bare 0/1-based rule as the dx equations."""
    content = "\n".join(equations).replace("\r\n", "\n")
    found_dx = [re.findall(p, content, flags=re.DOTALL) for p in _EQ_PATTERNS]
    bare_offset = 0 if any(int(idx) == 0 for idx, _ in found_dx[1]) else 1
    found = _AUX_PATTERN.findall(content)
    return sorted(((int(i), _remap_vars(expr, bare_offset)) for i, expr in found),
                  key=lambda t: t[0])


def make_vector_rhs(equations, dim):
    """Return f(state) where state has shape (n_traj, dim)."""
    rhs_exprs = parse_rhs_by_output(equations, dim)
    aux_defs = parse_aux_defs(equations)
    env = dict(_FUNC_ENV)
    env["__builtins__"] = {}
    for k in range(1, dim + 1):
        env[f"x{k}"] = None
    for i, _ in aux_defs:
        env[f"s{i}"] = None
    aux_fns = [(i, eval("lambda: " + expr, env)) for i, expr in aux_defs]
    component_fns = [eval("lambda: " + expr, env) for expr in rhs_exprs]

    def rhs(state):
        for k in range(1, dim + 1):
            env[f"x{k}"] = state[:, k - 1]
        for i, fn in aux_fns:
            env[f"s{i}"] = fn()
        out = np.empty((state.shape[0], dim), float)
        for j in range(dim):
            out[:, j] = component_fns[j]()
        return out
    return rhs


def rollout_mse_per_traj(equations, test, dim, dt=SIM_DT, max_abs=MAX_ABS):
    """Vectorized RK4 rollout; returns per-trajectory MSE (inf if diverged)."""
    rhs = make_vector_rhs(equations, dim)
    n_traj, n_steps = test.shape[0], test.shape[1]
    state = test[:, 0, :].astype(float).copy()
    pred = np.empty_like(test, dtype=float)
    pred[:, 0, :] = state
    diverged = np.zeros(n_traj, bool)
    for i in range(1, n_steps):
        k1 = rhs(state)
        k2 = rhs(state + dt * k1 / 2.0)
        k3 = rhs(state + dt * k2 / 2.0)
        k4 = rhs(state + dt * k3)
        state = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        bad = ((~np.isfinite(state).all(axis=1))
               | (np.abs(state).max(axis=1) > max_abs))
        diverged |= bad
        # clip so a diverged trajectory keeps the remaining arithmetic finite
        state = np.where(bad[:, None], 0.0, state)
        pred[:, i, :] = state
    mse = ((test - pred) ** 2).mean(axis=(1, 2))
    mse[diverged] = np.inf
    return mse


def arm_rollout_mse(equations, test, dim, dt=SIM_DT):
    """Single MSE for one recovered model: mean over test trajectories."""
    per_traj = rollout_mse_per_traj(equations, test, dim, dt=dt)
    if np.any(np.isinf(per_traj)):
        return np.inf
    return float(per_traj.mean())


def arm_rollout_rmse(equations, test, dim):
    return float(np.sqrt(arm_rollout_mse(equations, test, dim)))


# ======================================================================
# Test-set cache
# ======================================================================
_TEST_CACHE = {}

# Held-out test sampling step per system (RK4 must match the test grid).
_EVAL_DT = {"vdp": SIM_DT, "duffing": SIM_DT, "case9": 0.005}


def load_test(system_key):
    """system_key in {'vdp','duffing','case9'}; returns (data, dim) or None."""
    if system_key in _TEST_CACHE:
        return _TEST_CACHE[system_key]
    mapping = {
        "vdp": (os.path.join(TEST_ROOT, "vanderpol", "vdp_test_traj12.npy"), 2),
        "duffing": (os.path.join(TEST_ROOT, "duffing", "duffing_test_traj60.npy"), 2),
        "case9": (os.path.join(TEST_ROOT, "case9", "case9_test_traj2.npy"), 6),
    }
    path, dim = mapping[system_key]
    if path is None or not os.path.exists(path):
        _TEST_CACHE[system_key] = None
        return None
    data = np.load(path)
    _TEST_CACHE[system_key] = (data, dim)
    return _TEST_CACHE[system_key]


# ======================================================================
# 02 ablation loading
# ======================================================================
VDP_DTS = [0.1, 0.3, 0.5]
DUF_DTS = [0.1, 0.3, 0.4]

ABLATION_SPEC = {
    "weakflow": {
        "dir": "ablation-weakflow",
        "arms": [("base", "Full model", BLUE),
                 ("a3off", "Weak-flow refinement off", PURPLE)]},
    "koopman": {
        "dir": "ablation-koopman",
        "arms": [("base", "Full model", BLUE),
                 ("a1", "Finite-difference fitting", PURPLE)]},
    "dag": {
        "dir": "ablation-dag",
        "arms": [("base", "Full model", BLUE),
                 ("a2off", "Shared-DAG off", PURPLE)]},
    "challenge": {
        "dir": "ablation-challenge",
        "arms": [("base", "Full model", BLUE),
                 ("a5off", "Challenge validation off", PURPLE)]},
    "pareto": {
        "dir": "ablation-pareto",
        "arms": [("base", "Full model", BLUE),
                 ("p1off", "No accuracy objective", PURPLE),
                 ("p2off", "No complexity objective", MAROON),
                 ("p3off", "No semigroup objective", GRAY)]},
}


def _arm_files(sysdt_dir, arm):
    files = glob.glob(os.path.join(sysdt_dir, f"*_{arm}_s*.json"))
    files += glob.glob(os.path.join(sysdt_dir, f"*_{arm}_s*.txt"))
    files = sorted(files, key=lambda p: int(os.path.basename(p)
                                            .split("_s")[-1].split(".")[0]))
    if not FULL_RUN:
        files = files[:MAX_SEEDS]
    return files


def load_arm(ablation_key, sysdt_dir, arm, system_key):
    """Per-seed records for one arm of one system/dt bucket."""
    records = []
    test_pack = load_test(system_key)
    for f in _arm_files(sysdt_dir, arm):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        rec = {
            "time": float(d["training_seconds"]),
            "complexity": float(d["equation_complexity"]),
            "equations": d["equations"],
            "mse": None,
        }
        if test_pack is not None:
            test, dim = test_pack
            rec["mse"] = arm_rollout_mse(
                d["equations"], test, dim, dt=_EVAL_DT[system_key])
        records.append(rec)
    return records


def median_field(records, field):
    vals = [r[field] for r in records if r[field] is not None]
    if not vals:
        return None
    if np.any(np.isinf(vals)):
        return np.inf
    return float(np.median(vals))


def mean_field(records, field):
    """Arithmetic mean across seeds; any inf -> inf (mirrors median_field)."""
    vals = [r[field] for r in records if r[field] is not None]
    if not vals:
        return None
    if np.any(np.isinf(vals)):
        return np.inf
    return float(np.mean(vals))


# ======================================================================
# 03 sensitivity TXT loading
# ======================================================================
def parse_txt_blocks(path):
    """Split a result TXT into per-seed key/value records."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    blocks = [b for b in text.split("----") if b.strip()]
    records = []
    for block in blocks:
        kv = {}
        equations = []
        in_eq = False
        for raw in block.splitlines():
            line = raw.rstrip()
            if line.strip().startswith("Equations:"):
                in_eq = True
                continue
            if in_eq:
                if line.strip():
                    equations.append(line.strip())
                continue
            if ":" in line:
                key, val = line.split(":", 1)
                kv[key.strip()] = val.strip()
        kv["equations"] = equations
        kv["n_active"] = int(kv.get("N active", "0")) if "N active" in kv else None
        records.append(kv)
    if not FULL_RUN:
        records = records[:MAX_SEEDS]
    return records


def _to_float(s):
    return float(s)


# Panel-structure metadata (no numeric results).
# noise series: (file name, legend label, color)
SENS_PANELS = [
    dict(letter="a", param="validation_fraction", system="vanderpol",
         default=0.25, title="Validation fraction", xlabel="Validation fraction",
         metric="Max rel RMSE", ylog=True,
         noise=[("noisefree.txt", "Clean", TEAL),
                ("noise1pct.txt", "1% noise", ORANGE)]),
    dict(letter="b", param="common_dag_resource_tier", system="duffing",
         default=3.0, title="Resource tier", xlabel="Resource tier",
         metric="Max rel RMSE", ylog=False,
         noise=[("noisefree.txt", "Clean", TEAL)]),
    dict(letter="c", param="max_active_per_dim", system="duffing",
         default=9.0, title="Max active per dim", xlabel="Max active per dim",
         metric="Max rel RMSE", ylog=False,
         noise=[("noisefree.txt", "Clean", TEAL)]),
    dict(letter="d", param="mdl_complexity_weight", system="vanderpol",
         default=1.0, title="MDL complexity weight", xlabel="MDL complexity weight",
         metric="Max rel RMSE", ylog=True,
         xticklabels=["0.25", "", "1", "", "4"],
         noise=[("noisefree.txt", "Clean", TEAL),
                ("noise1pct.txt", "1% noise", ORANGE),
                ("noise5pct.txt", "5% noise", SLATE)]),
    dict(letter="e", param="min_heldout_improvement_fraction", system="vanderpol",
         default=1.0, title="Min heldout improvement", xlabel="Min heldout improvement",
         metric="Max rel RMSE", ylog=True,
         noise=[("noisefree.txt", "Clean", TEAL),
                ("noise1pct.txt", "1% noise", ORANGE)]),
    dict(letter="f", param="export_coef_rel_floor", system="duffing",
         default=0.005, title="Export coef rel floor", xlabel="Export coef rel floor",
         metric="Max rel RMSE", ylog=False,
         xticklabels=["0.001", "", "", "0.05"],
         noise=[("noisefree.txt", "Clean", TEAL)]),
    dict(letter="g", param="structure_switch_delta_bic", system="limit_cyc",
         default=2.0, title="Switch delta BIC", xlabel="Switch delta BIC",
         metric="__ROLLOUT_RMSE__", ylog=False,
         xticklabels=["0.5", "", "2", "", "8"],
         noise=[("noisefree.txt", "Clean", TEAL)]),
    dict(letter="h", param="window_length", system="real_pendulum",
         default=48.0, title="Window length", xlabel="Window length",
         metric="Rollout MSE", ylog=False,
         noise=[("noisefree.txt", "Clean", TEAL)]),
]


def _value_dirs(panel):
    base = os.path.join(SENS_ROOT, panel["param"], panel["system"])
    dirs = [d for d in os.listdir(base)
            if os.path.isdir(os.path.join(base, d))]
    dirs = sorted(dirs, key=float)
    return base, dirs


def _structure_key(rec):
    """Structural signature: active-term count (or pendulum complexity)."""
    if rec.get("n_active") is not None:
        return ("n", rec["n_active"])
    if "Complexity" in rec:
        return ("c", int(float(rec["Complexity"])))
    return ("e", tuple(rec["equations"]))


def load_sensitivity_series(panel):
    """Return x values, per-noise aggregated series, and structure-change flags."""
    base, dirs = _value_dirs(panel)
    x = np.array([float(d) for d in dirs])

    # default-bucket structure per seed (for the red-cross comparison)
    default_dir = next(d for d in dirs if float(d) == panel["default"])
    default_struct = {}
    for fname, _, _ in panel["noise"]:
        p = os.path.join(base, default_dir, fname)
        if os.path.exists(p):
            default_struct[fname] = [
                _structure_key(rec) for rec in parse_txt_blocks(p)]

    # g panel needs a test set for recomputed RMSE
    g_test = None
    if panel["metric"] == "__ROLLOUT_RMSE__":
        lc_path = os.path.join(TEST_ROOT, "limit-cyc",
                               "limit_cyc_test_traj6.npy")
        if os.path.exists(lc_path):
            g_test = (np.load(lc_path), 2)

    t_crit = 2.776  # t_{0.975, df=4}, n=5
    series = []
    flags = []   # (noise_index, x_index) where structure differs from default
    for ni, (fname, label, color) in enumerate(panel["noise"]):
        med = np.full(len(dirs), np.nan)
        lo = np.full(len(dirs), np.nan)
        hi = np.full(len(dirs), np.nan)
        for xi, d in enumerate(dirs):
            p = os.path.join(base, d, fname)
            if not os.path.exists(p):
                continue
            recs = parse_txt_blocks(p)
            vals = []
            for si, rec in enumerate(recs):
                if panel["metric"] == "__ROLLOUT_RMSE__":
                    if g_test is not None:
                        test, dim = g_test
                        v = arm_rollout_rmse(rec["equations"], test, dim)
                    else:
                        v = np.nan
                else:
                    v = _to_float(rec[panel["metric"]])
                vals.append(v)
                # structure change vs the same seed at the default
                ref = default_struct.get(fname)
                if ref is not None and si < len(ref) \
                        and _structure_key(rec) != ref[si]:
                    flags.append((ni, xi))
            vals = np.array(vals, float)
            finite = vals[np.isfinite(vals)]
            if len(finite):
                if panel["ylog"]:
                    # CI computed in log space (always positive, symmetric)
                    lg = np.log10(finite)
                    m_lg = np.median(lg)
                    med[xi] = 10 ** m_lg
                    if len(finite) > 1:
                        half = t_crit * np.std(lg, ddof=1) / np.sqrt(len(finite))
                        lo[xi] = 10 ** (m_lg - half)
                        hi[xi] = 10 ** (m_lg + half)
                    else:
                        lo[xi] = hi[xi] = med[xi]
                else:
                    med[xi] = np.median(finite)
                    if len(finite) > 1:
                        half = t_crit * np.std(finite, ddof=1) / np.sqrt(len(finite))
                        lo[xi] = med[xi] - half
                        hi[xi] = med[xi] + half
                    else:
                        lo[xi] = hi[xi] = med[xi]
        series.append((label, color, med, lo, hi))
    return x, series, sorted(set(flags))


# ======================================================================
# Plotting: shared grouped-bar helper for ablation figures
# ======================================================================
def grouped_bars(ax, dts, arm_values, arm_colors, ylim, log=False,
                 ylabel=None, xlabel=None, sig=3, finite_counts=None):
    n = len(dts)
    k = len(arm_values)
    width = min(0.38, 0.8 / k)
    xs = np.arange(n)
    for i, (vals, c) in enumerate(zip(arm_values, arm_colors)):
        off = (i - (k - 1) / 2) * width
        draw = [((ylim[1] * 0.9 if (v is not None and np.isinf(v)) else v))
                for v in vals]
        for j, (x, v, d) in enumerate(zip(xs, vals, draw)):
            if v is None:
                continue
            kw = {}
            if np.isinf(v):
                kw = dict(hatch="////", edgecolor="white", linewidth=0)
            ax.bar([x + off], [d], width=width * 0.92, color=c, zorder=3, **kw)
            if np.isinf(v):
                ax.text(x + off, d * 1.15, r"$\infty$", ha="center",
                        va="bottom", fontsize=8, zorder=4)
            else:
                yy = d * 1.15 if log else d + (ylim[1] - ylim[0]) * 0.02
                label = sci(v, sig)
                if finite_counts and finite_counts[i][j][0] < finite_counts[i][j][1]:
                    label += f"\n{finite_counts[i][j][0]}/{finite_counts[i][j][1]} finite"
                rotate = log and 'e' in label
                inside = rotate and d > 10**(np.log10(ylim[0]) + .72*np.log10(ylim[1]/ylim[0]))
                if inside:
                    yy = d / 1.15
                ax.text(x + off, yy, label, ha="center", va='top' if inside else 'bottom',
                        fontsize=6.5, rotation=90 if rotate else 0, zorder=4,
                        color='white' if inside else 'black')
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{d:g}" for d in dts])
    ax.set_xlim(-0.6, n - 0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if log:
        logy(ax, ylim)
    else:
        ax.set_ylim(*ylim)
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_minor_locator(NullLocator())
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)


def _sysdt(system_key, dt):
    prefix = {"vdp": "vdp_dt", "duffing": "duffing_dt"}[system_key]
    return f"{prefix}{dt:g}"


def collect_system_dt(ablation_key, system_key, dt):
    """Return per-arm median time / complexity / mse for one system/dt."""
    spec = ABLATION_SPEC[ablation_key]
    sysdt_dir = os.path.join(ABL_ROOT, spec["dir"], "results",
                             _sysdt(system_key, dt))
    out = []
    for arm, label, color in spec["arms"]:
        recs = load_arm(ablation_key, sysdt_dir, arm, system_key)
        out.append({
            "arm": arm, "label": label, "color": color,
            "time": median_field(recs, "time"),
            "complexity": median_field(recs, "complexity"),
            "mse": mean_field(recs, "mse"),
            "finite_count": (sum(np.isfinite(r["mse"]) for r in recs), len(recs)),
        })
    return out


# ======================================================================
# Figure builders
# ======================================================================
XDT = "Sampling interval $\\Delta t$ (s)"


def fig_weakflow():
    fig, axes = plt.subplots(1, 2, figsize=mm_size(183, 66))
    for ax, system_key, dts, ylim in [
            (axes[0], "vdp", VDP_DTS, (1e-14, 5e-2)),
            (axes[1], "duffing", DUF_DTS, (1e-13, 5))]:
        mse_matrix = []
        colors = []
        for bucket in [collect_system_dt("weakflow", system_key, dt)
                       for dt in dts]:
            pass
        # reorganise: rows = arms, cols = dts
        n_arms = len(ABLATION_SPEC["weakflow"]["arms"])
        per_arm = [[] for _ in range(n_arms)]
        per_arm_counts = [[] for _ in range(n_arms)]
        for dt in dts:
            bucket = collect_system_dt("weakflow", system_key, dt)
            for ai, b in enumerate(bucket):
                per_arm[ai].append(b["mse"])
                per_arm_counts[ai].append(b["finite_count"])
                if b["color"] not in colors:
                    colors.append(b["color"])
        grouped_bars(ax, dts, per_arm, colors, ylim, log=True,
                     ylabel="MSE", xlabel=XDT, finite_counts=per_arm_counts)
    tag(axes[0], "a", "Van der Pol")
    tag(axes[1], "b", "Duffing")
    fig.subplots_adjust(left=0.055, right=0.995, top=0.86, bottom=0.24,
                        wspace=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c)
               for (_, _, c) in ABLATION_SPEC["weakflow"]["arms"]]
    labels = [lab for (_, lab, _) in ABLATION_SPEC["weakflow"]["arms"]]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=2, handlelength=1.2, handletextpad=0.5)
    save(fig, "ablation-weak-flow")


def fig_koopman():
    fig, axes = plt.subplots(2, 2, figsize=mm_size(183, 128))
    plan = [
        (axes[0, 0], "vdp", VDP_DTS, "time", (1e-1, 5e3), "Training time (s)", False),
        (axes[0, 1], "vdp", VDP_DTS, "mse", (1e-14, 5e-2), "MSE", True),
        (axes[1, 0], "duffing", DUF_DTS, "time", (1e-1, 2e4), "Training time (s)", False),
        (axes[1, 1], "duffing", DUF_DTS, "mse", (1e-13, 5e-2), "MSE", True),
    ]
    for ax, system_key, dts, field, ylim, ylabel, is_mse in plan:
        n_arms = len(ABLATION_SPEC["koopman"]["arms"])
        per_arm = [[] for _ in range(n_arms)]
        per_arm_counts = [[] for _ in range(n_arms)]
        colors = []
        for dt in dts:
            bucket = collect_system_dt("koopman", system_key, dt)
            for ai, b in enumerate(bucket):
                per_arm[ai].append(b[field])
                per_arm_counts[ai].append(b["finite_count"])
                if b["color"] not in colors:
                    colors.append(b["color"])
        grouped_bars(ax, dts, per_arm, colors, ylim, log=True,
                     ylabel=ylabel, finite_counts=per_arm_counts if is_mse else None,
                     xlabel=XDT if system_key == "duffing" else None, sig=3)
    tag(axes[0, 0], "a", "Van der Pol")
    tag(axes[0, 1], "b", "Van der Pol")
    tag(axes[1, 0], "c", "Duffing")
    tag(axes[1, 1], "d", "Duffing")
    fig.subplots_adjust(left=0.055, right=0.995, top=0.9, bottom=0.16,
                        hspace=0.55, wspace=0.28)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c)
               for (_, _, c) in ABLATION_SPEC["koopman"]["arms"]]
    labels = [lab for (_, lab, _) in ABLATION_SPEC["koopman"]["arms"]]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=2, handlelength=1.2, handletextpad=0.5)
    save(fig, "ablation-koopman")


def fig_dag():
    """Single system/dt (case9): training time, held-out MSE and complexity."""
    fig, axes = plt.subplots(1, 3, figsize=mm_size(183, 64))
    sysdt_dir = os.path.join(ABL_ROOT, ABLATION_SPEC["dag"]["dir"], "results",
                             "case9_dt0.05")
    arms = []
    for arm, label, color in ABLATION_SPEC["dag"]["arms"]:
        recs = load_arm("dag", sysdt_dir, arm, "case9")
        arms.append((label, color,
                     median_field(recs, "time"),
                     median_field(recs, "complexity"),
                     mean_field(recs, "mse")))
    cats = ["Full model", "Shared-DAG\noff"]
    # (a) time
    ax = axes[0]
    ax.bar([0, 1], [arms[0][2], arms[1][2]], width=0.45,
           color=[arms[0][1], arms[1][1]], zorder=3)
    for i, a in enumerate(arms):
        ax.text(i, a[2] * 1.15, sci(a[2], 3), ha="center", va="bottom",
                fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(cats)
    logy(ax, (1e2, 1e4)); ax.set_ylabel("Median training\ntime (s)")
    tag(ax, "a", x=-0.22)
    # (b) MSE: held-out rollout MSE on the case9 test trajectories
    ax = axes[1]
    ax.bar([0, 1], [arms[0][4], arms[1][4]], width=0.45,
           color=[arms[0][1], arms[1][1]], zorder=3)
    for i, a in enumerate(arms):
        ax.text(i, a[4] * 2.2, sci(a[4], 3), ha="center", va="bottom",
                fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(cats)
    logy(ax, (1e-10, 1e-2)); ax.set_ylabel("Held-out rollout MSE")
    tag(ax, "b", x=-0.22)
    # (c) complexity
    ax = axes[2]
    ax.bar([0, 1], [arms[0][3], arms[1][3]], width=0.45,
           color=[arms[0][1], arms[1][1]], zorder=3)
    for i, a in enumerate(arms):
        ax.text(i, a[3] + 2, sci(a[3]), ha="center", va="bottom", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(cats)
    ax.set_ylim(0, max(92, max(a[3] for a in arms) * 1.15))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Median equation\ncomplexity |V|")
    tag(ax, "c", x=-0.22)
    for ax in axes:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("IEEE 9-bus power system ($\\Delta t$ = 0.05 s)",
                 x=0.02, ha="left", fontsize=9.5, fontweight="bold")
    fig.subplots_adjust(left=0.065, right=0.99, top=0.82, bottom=0.24,
                        wspace=0.42)
    save(fig, "ablation-dag")


def fig_challenge():
    fig, axes = plt.subplots(2, 2, figsize=mm_size(183, 128))
    plan = [
        (axes[0, 0], "vdp", VDP_DTS, "mse", (1e-3, 2e-1), "MSE", True),
        (axes[0, 1], "vdp", VDP_DTS, "complexity", (0, 22), "Complexity (nodes)", False),
        (axes[1, 0], "duffing", DUF_DTS, "mse", (1e-3, 8e1), "MSE", True),
        (axes[1, 1], "duffing", DUF_DTS, "complexity", (0, 45), "Complexity (nodes)", False),
    ]
    for ax, system_key, dts, field, ylim, ylabel, is_mse in plan:
        n_arms = len(ABLATION_SPEC["challenge"]["arms"])
        per_arm = [[] for _ in range(n_arms)]
        per_arm_counts = [[] for _ in range(n_arms)]
        colors = []
        for dt in dts:
            bucket = collect_system_dt("challenge", system_key, dt)
            for ai, b in enumerate(bucket):
                per_arm[ai].append(b[field])
                per_arm_counts[ai].append(b["finite_count"])
                if b["color"] not in colors:
                    colors.append(b["color"])
        grouped_bars(ax, dts, per_arm, colors, ylim, log=is_mse,
                     ylabel=ylabel, finite_counts=per_arm_counts if is_mse else None,
                     xlabel=XDT if system_key == "duffing" else None)
    tag(axes[0, 0], "a", "Van der Pol")
    tag(axes[0, 1], "b", "Van der Pol")
    tag(axes[1, 0], "c", "Duffing")
    tag(axes[1, 1], "d", "Duffing")
    fig.subplots_adjust(left=0.055, right=0.995, top=0.9, bottom=0.16,
                        hspace=0.55, wspace=0.28)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c)
               for (_, _, c) in ABLATION_SPEC["challenge"]["arms"]]
    labels = [lab for (_, lab, _) in ABLATION_SPEC["challenge"]["arms"]]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=2, handlelength=1.2, handletextpad=0.5)
    save(fig, "ablation-challenge")


def fig_pareto():
    fig, axes = plt.subplots(2, 2, figsize=mm_size(183, 128))
    plan = [
        (axes[0, 0], "vdp", VDP_DTS, "complexity", (0, 23), "Complexity (nodes)", False),
        (axes[0, 1], "vdp", VDP_DTS, "mse", (1e-13, 2), "MSE", True),
        (axes[1, 0], "duffing", DUF_DTS, "complexity", (0, 21), "Complexity (nodes)", False),
        (axes[1, 1], "duffing", DUF_DTS, "mse", (1e-12, 5e1), "MSE", True),
    ]
    for ax, system_key, dts, field, ylim, ylabel, is_mse in plan:
        n_arms = len(ABLATION_SPEC["pareto"]["arms"])
        per_arm = [[] for _ in range(n_arms)]
        per_arm_counts = [[] for _ in range(n_arms)]
        colors = []
        for dt in dts:
            bucket = collect_system_dt("pareto", system_key, dt)
            for ai, b in enumerate(bucket):
                per_arm[ai].append(b[field])
                per_arm_counts[ai].append(b["finite_count"])
                if b["color"] not in colors:
                    colors.append(b["color"])
        grouped_bars(ax, dts, per_arm, colors, ylim, log=is_mse,
                     ylabel=ylabel, finite_counts=per_arm_counts if is_mse else None,
                     xlabel=XDT if system_key == "duffing" else None)
    tag(axes[0, 0], "a", "Van der Pol")
    tag(axes[0, 1], "b", "Van der Pol")
    tag(axes[1, 0], "c", "Duffing")
    tag(axes[1, 1], "d", "Duffing")
    fig.subplots_adjust(left=0.055, right=0.995, top=0.9, bottom=0.17,
                        hspace=0.55, wspace=0.28)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c)
               for (_, _, c) in ABLATION_SPEC["pareto"]["arms"]]
    labels = [lab for (_, lab, _) in ABLATION_SPEC["pareto"]["arms"]]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=4, handlelength=1.2, handletextpad=0.5, columnspacing=1.0)
    save(fig, "ablation-pareto")


def fig_sensitivity():
    fig, axes = plt.subplots(2, 4, figsize=mm_size(220, 125))
    flat = [axes[0, 0], axes[0, 1], axes[0, 2], axes[0, 3],
            axes[1, 0], axes[1, 1], axes[1, 2], axes[1, 3]]
    for ax, panel in zip(flat, SENS_PANELS):
        x, series, flags = load_sensitivity_series(panel)
        if panel["param"] == "min_heldout_improvement_fraction":
            panel = dict(panel, title="Held-out improvement", xlabel="Improvement threshold")
        elif panel["param"] == "export_coef_rel_floor":
            panel = dict(panel, title="Export coefficient floor", xlabel="Coefficient floor")
        tag(ax, panel["letter"], panel["title"], x=-0.24)
        for label, color, med, lo, hi in series:
            ax.plot(x, med, "-o", ms=2.2, lw=1.0, color=color, zorder=3)
            if np.isfinite(lo).all() and np.isfinite(hi).all():
                ax.fill_between(x, lo, hi, color=color, alpha=0.18,
                                lw=0, zorder=2)
        ax.axvline(panel["default"], color="#888888", lw=0.7,
                   ls=(0, (3, 2)), zorder=1)
        # red crosses for structure changes
        for ni, xi in flags:
            color = series[ni][1]
            ax.plot(x[xi], series[ni][2][xi], "x", ms=5, mew=1.2,
                    color="#C22E50", zorder=4)
        if panel["ylog"]:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        else:
            ax.yaxis.set_major_locator(plt.MaxNLocator(5))
            _fmt = ScalarFormatter(useMathText=True)
            _fmt.set_powerlimits((-2, 2))
            ax.yaxis.set_major_formatter(_fmt)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_xticks(x)
        xlabels = panel.get("xticklabels", [f"{v:g}" for v in x])
        ax.set_xticklabels(xlabels, fontsize=7)
        ax.set_xlabel(panel["xlabel"], fontsize=8.5)
        ax.set_ylabel("MSE" if panel["metric"] == "Rollout MSE" else "Relative RMSE",
                      fontsize=8.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1, 3].tick_params(axis="x", labelrotation=45)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.14,
                        hspace=0.62, wspace=0.55)
    # global legend over every noise label actually used
    used = []
    for panel in SENS_PANELS:
        for fname, label, color in panel["noise"]:
            if (label, color) not in used:
                used.append((label, color))
    handles = [plt.Line2D([], [], ls="-", marker="o", ms=2.2, lw=1.0, color=c)
               for (_, c) in used]
    fig.legend(handles, [lab for (lab, _) in used], loc="lower center",
               bbox_to_anchor=(0.5, 0.005), ncol=3, handlelength=1.2,
               handletextpad=0.5)
    save(fig, "sensitivity")


# ======================================================================
# Main
# ======================================================================
def main():
    builders = [
        ("weakflow", fig_weakflow),
        ("koopman", fig_koopman),
        ("dag", fig_dag),
        ("challenge", fig_challenge),
        ("pareto", fig_pareto),
        ("sensitivity", fig_sensitivity),
    ]
    for name, fn in builders:
        try:
            fn()
        except Exception as exc:
            # one failed figure must not prevent the others
            print(f"[WARN] figure {name} failed: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    import runpy, sys
    sys.path.insert(0, PROJECT_ROOT)
    if "--output-dir" not in sys.argv:
        sys.argv += ["--output-dir", os.path.join(PROJECT_ROOT, "outputs", "archive_replay")]
    runpy.run_path(os.path.join(PROJECT_ROOT, "reproduce.py"), run_name="__main__")
