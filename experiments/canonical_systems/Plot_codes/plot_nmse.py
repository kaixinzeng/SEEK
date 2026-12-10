import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from plot_mse import add_input_filters, load_detail, load_filtered_detail, default_output_directory, save_figure


ROOT = Path(__file__).resolve().parent
METHOD_ORDER = ["SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL"]
FILL_COLORS = ["#4FA8D5", "#d06569", "#C9A1CB", "#D8A0A7", "#F4B36B", "#4AB4B2"]
EDGE_COLORS = ["#2C6DA1", "#8E2F34", "#7D4F87", "#8C4B54", "#B36A24", "#247F7D"]
METHOD_FILL_COLORS = dict(zip(METHOD_ORDER, FILL_COLORS))
METHOD_EDGE_COLORS = dict(zip(METHOD_ORDER, EDGE_COLORS))
SYSTEM_LABELS = {
    "duffing": "Duffing",
    "fixed_point": "Fixed point",
    "limit_cyc": "Limit cycle",
    "vanderpol": "Van der Pol",
}
METRICS = {
    "mse": {
        "value": "mse", "ylabel": "Rollout MSE", "filename": "mse_boxplot",
    },
    "nmse": {
        "value": "nmse", "ylabel": "Derivative NMSE", "filename": "nmse_boxplot",
    },
}


def format_dt(dt):
    return f"{dt:g}"


def lighten_color(color, amount=0.2):
    """Return a lighter hex colour by blending ``color`` toward white."""
    rgb = np.array([int(color[index:index + 2], 16) for index in (1, 3, 5)])
    light_rgb = np.rint(rgb + (255 - rgb) * amount).astype(int)
    return "#" + "".join(f"{channel:02X}" for channel in light_rgb)


def draw_boxplot(metric, system, dt, data, output_dir, image_format, dpi, output=None, filtered=False):
    """Save one fixed-order, six-method boxplot for a given system and dt."""
    spec = METRICS[metric]
    subset = data[(data["system"] == system) & np.isclose(data["dt"], dt)]
    if subset.empty:
        return
    methods = [method for method in METHOD_ORDER if method in set(subset["method"])]

    finite_by_method = {}
    inf_counts = {}
    total_counts = {}
    for method in methods:
        method_data = subset[subset["method"] == method]
        values = method_data.loc[method_data["status"] == "ok", spec["value"]].to_numpy(dtype=float)
        finite_by_method[method] = values[np.isfinite(values) & (values > 0)]
        inf_counts[method] = int(np.isinf(values).sum())
        total_counts[method] = int(len(method_data))

    all_finite = np.concatenate([values for values in finite_by_method.values() if values.size]) if any(values.size for values in finite_by_method.values()) else np.array([])
    if not all_finite.size:
        print(f"Skipped {metric}/{system}/dt={dt:g}: no finite positive seed values.")
        return

    fig, ax = plt.subplots(figsize=(4, 3))
    positions = np.arange(1, len(methods) + 1)*0.5
    for position, method in zip(positions, methods):
        values = finite_by_method[method]
        if values.size:
            fill_color = METHOD_FILL_COLORS[method]
            edge_color = METHOD_EDGE_COLORS[method]
            box = ax.boxplot(
                values, positions=[position], widths=0.32, patch_artist=True, showfliers=False,
                medianprops={"color": edge_color, "linewidth": 1.5},  # 2
                whiskerprops={"color": edge_color, "linewidth": 1.5},
                capprops={"color": edge_color, "linewidth": 1.5},
                boxprops={"facecolor": fill_color, "edgecolor": edge_color, "linewidth": 1.5}
            )
            jitter = np.linspace(-0.15, 0.15, values.size) if values.size > 1 else np.array([0.0])
            point_color = lighten_color(fill_color)

    inf_height = float(all_finite.max()) * 2.0
    for position, method in zip(positions, methods):
        if inf_counts[method]:
            ax.scatter(position, inf_height, marker="^", s=20, color=METHOD_EDGE_COLORS[method], zorder=4)
            ax.annotate(f"{inf_counts[method]}/{total_counts[method]}", (position, inf_height), xytext=(0, 6), textcoords="offset points", ha="center", color=METHOD_EDGE_COLORS[method], fontsize=8)


    ax.set_xticks(positions, methods, rotation=90, ha='center', fontsize=10)
    ax.tick_params(axis='x', length=0)

    # ax.set_xticks([])
    ax.set_xlim(positions[0] - 0.35, positions[-1] + 0.35)
    ax.tick_params(axis="y", which="major", labelsize=14, length=3, width=1)
    ax.tick_params(axis='y', which='minor', length=0)
    ax.set_yscale("log")

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for side in ("right", "top"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color("black")
        ax.spines[side].set_linewidth(1.2)
    fig.tight_layout()

    if system == "fixed_point":
        ax.set_ylim(1e-15, 10)
        ax.set_yticks([1e-12, 1e-7, 1e-2])
    elif system == "limit_cyc":
        ax.set_ylim(1e-15, 18)
        ax.set_yticks([1e-12, 1e-7, 1e-2])
    elif system == "duffing":
        ax.set_ylim(1e-13, 5*1e-1)
        ax.set_yticks([1e-11, 1e-7, 1e-3])
    elif system == "vanderpol":
        ax.set_ylim(1e-15, 5)
        ax.set_yticks([1e-12, 1e-7, 1e-2])
    # path = output_dir / metric / system / f"{spec['filename']}_dt{format_dt(dt)}.{image_format}"
    path = output if output is not None else output_dir / system / f"{spec['filename']}_dt{format_dt(dt)}.{image_format}"
    save_figure(fig, path, dpi)


def main():
    parser = argparse.ArgumentParser(description="Plot one MSE/NMSE boxplot per system and dt from seed-level results.")
    parser.add_argument("--metric", choices=[*METRICS, "all"], default="nmse")
    add_input_filters(parser)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output-dir", type=Path, help="Directory for new figures; existing files are never replaced.")
    outputs.add_argument("--output", type=Path, help="One new figure; select one metric, system and dt.")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="svg")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    metrics = list(METRICS) if args.metric == "all" else [args.metric]
    if args.output is not None and len(metrics) != 1:
        parser.error("--output requires one --metric")
    output_dir = args.output_dir or default_output_directory("nmse")
    try:
        for metric in metrics:
            data = load_filtered_detail(metric, args)
            groups = list(data.groupby(["system", "dt"], sort=True))
            if args.output is not None and len(groups) != 1:
                raise ValueError("--output requires exactly one system/dt pair")
            for (system, dt), _ in groups:
                draw_boxplot(metric, system, dt, data, output_dir, args.format, args.dpi, args.output, bool(args.method or args.dt or args.seed))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
