import argparse
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
SYSTEM_FOLDERS = {"duffing": "Duffing", "fixed_point": "Fixed point", "limit_cyc": "Limit Cycle", "vanderpol": "Vanderpol"}
METHOD_ORDER = ["SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL"]
COLORS = ["#4FA8D5", "#d06569", "#C9A1CB", "#D8A0A7", "#F4B36B", "#4AB4B2"]
METHOD_COLORS = dict(zip(METHOD_ORDER, COLORS))
SYSTEM_LABELS = {
    "duffing": "Duffing",
    "fixed_point": "Fixed point",
    "limit_cyc": "Limit cycle",
    "vanderpol": "Van der Pol",
}
METRICS = {
    "mse": {
        "value": "mse", "ylabel": "MSE", "filename": "mse_median_iqr_vs_dt",
    },
    "nmse": {
        "value": "nmse", "ylabel": "NMSE", "filename": "nmse_median_iqr_vs_dt",
    },
    "training_time": {
        "value": "training_time_seconds",
        "ylabel": "Training time (s)", "filename": "training_time_median_iqr_vs_dt",
    },
}


def normalize_system(value):
    return "limit_cyc" if value == "limit_cycle" else value


def load_detail(metric, input_file=None, input_root=None, systems=None):
    """Read one explicit batch CSV or the original per-system tables, never both."""
    spec = METRICS[metric]
    if input_file is not None and input_root is not None:
        raise ValueError("Use either --input or --input-root")
    systems = list(SYSTEM_FOLDERS) if not systems or "all" in systems else systems
    if input_file is not None:
        paths = [Path(input_file)]
    else:
        root = PROJECT_ROOT if input_root is None else Path(input_root)
        batch_name = f"{metric}_by_system_dt_seed_method.csv"
        batch_paths = [root / batch_name, root / f"{metric}_results" / batch_name]
        # Batch tables are selected only by an explicit --input-root.
        batch_path = next((p for p in batch_paths if p.is_file()), None) if input_root is not None else None
        paths = [batch_path] if batch_path is not None else [root / SYSTEM_FOLDERS[s] / "metric_results" / f"{s}_{metric}.csv" for s in systems]
    tables = []
    required = {"system", "dt", "seed", "method", "status", spec["value"]}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {metric} detail CSV: {path}")
        table = pd.read_csv(path)
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        if "equation_file" in table.columns:
            table["equation_file"] = table["equation_file"].map(lambda v: str((path.parent / str(v)).resolve()) if pd.notna(v) and not Path(str(v)).is_absolute() and (path.parent / str(v)).is_file() else v)
        tables.append(table)
    data = pd.concat(tables, ignore_index=True)
    data["system"] = data["system"].map(normalize_system)
    data["dt"] = pd.to_numeric(data["dt"])
    data["seed"] = pd.to_numeric(data["seed"])
    data[spec["value"]] = pd.to_numeric(data[spec["value"]], errors="coerce")
    return data


def filter_detail(data, systems=None, methods=None, dts=None, seeds=None):
    if systems and "all" not in systems:
        data = data[data["system"].isin(systems)]
    if methods and "all" not in methods:
        data = data[data["method"].isin(methods)]
    if dts:
        data = data[np.isclose(data["dt"].to_numpy()[:, None], dts, rtol=0, atol=1e-10).any(axis=1)]
    if seeds:
        data = data[data["seed"].isin(seeds)]
    if data.empty:
        raise ValueError("No rows match the requested system/method/dt/seed filters")
    return data


def add_input_filters(parser):
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--input", type=Path, help="One seed-level metric CSV.")
    inputs.add_argument("--input-root", type=Path, help="Batch metrics root, a metric-results directory, or the original project root.")
    parser.add_argument("--system", action="append", type=normalize_system, choices=["all", *SYSTEM_LABELS], help="Repeat to restrict systems; default: all.")
    parser.add_argument("--method", action="append", choices=["all", *METHOD_ORDER], help="Repeat to restrict methods; default: all.")
    parser.add_argument("--dt", action="append", type=float, help="Repeat to restrict sampling intervals.")
    parser.add_argument("--seed", action="append", type=int, help="Repeat to restrict saved seeds.")


def load_filtered_detail(metric, args):
    data = load_detail(metric, args.input, args.input_root, args.system)
    return filter_detail(data, args.system, args.method, args.dt, args.seed)


def default_output_directory(name):
    return PROJECT_ROOT / "results" / "figures" / f"{name}"


def save_figure(fig, path, dpi):
    path = Path(path)
    image_format = path.suffix.lower().lstrip(".")
    if image_format not in {"svg", "png", "pdf"}:
        raise ValueError("Output must end in .svg, .png or .pdf")
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            fig.savefig(handle, format=image_format, dpi=dpi, bbox_inches="tight")
        if image_format == "svg":
            fig.savefig(path.with_suffix(".pdf"), dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    print(f"Saved {path}")


def summarise_seeds(data, value_column):
    """Return median/IQR for finite values and explicit counts of Inf values."""
    rows = []
    for (system, dt, method), group in data.groupby(["system", "dt", "method"], sort=True):
        values = group.loc[group["status"] == "ok", value_column].to_numpy(dtype=float)
        finite = values[np.isfinite(values) & (values > 0)]
        rows.append({
            "system": system,
            "dt": dt,
            "method": method,
            "median": float(np.median(finite)) if finite.size else np.nan,
            "q25": float(np.quantile(finite, 0.25)) if finite.size else np.nan,
            "q75": float(np.quantile(finite, 0.75)) if finite.size else np.nan,
            "n_finite": int(finite.size),
            "n_inf": int(np.isinf(values).sum()),
            "n_total": int(len(group)),
        })
    return pd.DataFrame(rows)



def draw_method(ax, subset, method):
    """Draw median/IQR and mark settings containing divergent seeds."""
    if subset.empty:
        return
    subset = subset.sort_values("dt")
    x = subset["dt"].to_numpy(dtype=float)
    median = subset["median"].to_numpy(dtype=float)
    q25 = subset["q25"].to_numpy(dtype=float)
    q75 = subset["q75"].to_numpy(dtype=float)
    finite = np.isfinite(median) & (median > 0)
    color = METHOD_COLORS[method]

    if finite.any():
        ax.plot(x[finite], median[finite], "-o", color=color,
                linewidth=6 if method == "SEEK" else 6, markersize=11,
                markerfacecolor="#ffffff", markeredgecolor=color, markeredgewidth=4, zorder=3)
        ax.fill_between(x[finite], q25[finite], q75[finite], color=color, alpha=0.20, linewidth=0, zorder=1)

    divergent = subset["n_inf"].to_numpy(dtype=int) > 0
    ax.scatter(x[divergent & finite], median[divergent & finite], marker="X", s=120,
               color=color, edgecolors="#ffffff", linewidths=1.5, zorder=3)
    # ax.scatter(x[divergent & finite], median[divergent & finite], marker="X", s=10,
    #         color=color, zorder=3)
    all_divergent = divergent & ~finite
    if all_divergent.any():
        ax.scatter(x[all_divergent], np.full(all_divergent.sum(), 0.96), marker="X", s=110,
                   color=color, edgecolors="#ffffff", linewidths=1.0,
                   transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)
        

def legend_handles():
    handles = [
        Line2D([0], [0], color=METHOD_COLORS[method], marker="o", linewidth=5 if method == "SEEK" else 4,
               markersize=10, markerfacecolor="#ffffff", markeredgecolor=METHOD_COLORS[method], markeredgewidth=2.5,
               label=method)
        for method in METHOD_ORDER
    ]
    handles.append(Line2D([0], [0], color="black", marker="X", linestyle="None", markersize=9,
                          label="At least one divergent seed"))
    return handles


def plot_metric(metric, output_dir, image_format, dpi, data=None, output=None, filtered=False):
    spec = METRICS[metric]
    summary = summarise_seeds(load_detail(metric) if data is None else data, spec["value"])
    if output is not None and summary["system"].nunique() != 1:
        raise ValueError("--output requires exactly one system; use --system or --output-dir")

    for system, title in SYSTEM_LABELS.items():
        system_data = summary[summary["system"] == system]
        if system_data.empty:
            continue
        positive = system_data.loc[np.isfinite(system_data["median"]) & (system_data["median"] > 0), "median"]
        if positive.empty:
            print(f"Skipped {metric}/{system}: no finite positive seed values.")
            continue

        fig, ax = plt.subplots(figsize=(6, 4))
        for method in METHOD_ORDER:
            draw_method(ax, system_data[system_data["method"] == method], method)
        # ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=5))
        # ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
        ax.tick_params(axis="x", which="major", labelsize=20, length=5, width=1.5)
        ax.tick_params(axis="y", which="major", labelsize=20, length=5, width=1.5)
        ax.tick_params(axis='y', which='minor', length=0)
        ax.set_yscale("log")
        if filtered:
            ax.set_xticks(sorted(system_data["dt"].unique()))
        elif system == "fixed_point":
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            # ax.set_ylim(1e-8, 50)
            ax.set_yticks([1e-12, 1e-6, 1e-0])
        elif system == "limit_cyc":
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            # ax.set_ylim(1e-8, 50)
            ax.set_yticks([1e-11, 1e-6, 1e-1])
        elif system == "duffing":
            ax.set_xticks([0.1, 0.2, 0.3, 0.4])
            # ax.set_ylim(1e-8, 50)
            ax.set_yticks([1e-9, 1e-5, 1e-1])
        elif system == "vanderpol":
            ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
            # ax.set_ylim(1e-8, 50)
            ax.set_yticks([1e-13, 1e-7, 1e-1])

        for side in ("right", "top"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("black")
            ax.spines[side].set_linewidth(2)
        fig.tight_layout()

        path = output if output is not None else output_dir / f"{spec['filename']}_{system}.{image_format}"
        save_figure(fig, path, dpi)


def main():
    parser = argparse.ArgumentParser(description="Plot median/IQR metrics from per-seed results.")
    parser.add_argument("--metric", choices=[*METRICS, "all"], default="mse")
    add_input_filters(parser)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output-dir", type=Path, help="Directory for new figures; existing files are never replaced.")
    outputs.add_argument("--output", type=Path, help="One new figure file; requires a single metric and system.")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="svg")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    metrics = list(METRICS) if args.metric == "all" else [args.metric]
    if args.output is not None and len(metrics) != 1:
        parser.error("--output requires one --metric")
    output_dir = args.output_dir or default_output_directory("mse")
    try:
        for metric in metrics:
            data = load_filtered_detail(metric, args)
            plot_metric(metric, output_dir, args.format, args.dpi, data, args.output, bool(args.method or args.dt or args.seed))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
