import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from plot_mse import add_input_filters, load_detail, load_filtered_detail, default_output_directory, save_figure


ROOT = Path(__file__).resolve().parent
COLORS = ["#50AAD8", "#d06569", "#C9A1CB", "#D8A0A7", "#F4B36B", "#4AB4B2"]
METHOD_ORDER = ["SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL"]
METHOD_COLORS = dict(zip(METHOD_ORDER, COLORS))
SYSTEM_LABELS = {
    "duffing": "Duffing",
    "fixed_point": "Fixed point",
    "limit_cyc": "Limit cycle",
    "vanderpol": "Van der Pol",
}
METRICS = {
    "mse": {
        "value": "mse", "ylabel": "Rollout MSE", "filename": "mse_max_dt_seed_bars",
        "ok_status_only": True,
    },
    "nmse": {
        "value": "nmse", "ylabel": "Derivative NMSE", "filename": "nmse_max_dt_seed_bars",
        "ok_status_only": True,
    },
    "training_time": {
        "value": "training_time_seconds", "ylabel": "Training time (s)",
        "filename": "training_time",
        "ok_status_only": False,
    },
}


def format_dt(dt):
    return f"{dt:g}"


def aggregate_at_max_dt(data, value_column, system, statistic, ok_status_only):
    """Return one mean/median per method at the largest available dt.

    Metric errors use successful seed results only.  Training time instead uses
    every seed with a finite recorded duration, irrespective of run status.
    """
    system_data = data[data["system"] == system]
    if system_data.empty:
        return pd.DataFrame(), np.nan
    max_dt = float(system_data["dt"].max())
    rows = []
    for method in METHOD_ORDER:
        mask = (
            (system_data["dt"] == max_dt)
            & (system_data["method"] == method)
        )
        if ok_status_only:
            mask &= system_data["status"] == "ok"
        values = system_data.loc[mask, value_column].to_numpy(dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        if not values.size:
            continue
        if statistic == "mean":
            center = float(np.mean(values))
        else:
            center = float(np.median(values))
        rows.append({"method": method, "center": center, "n": values.size})
    return pd.DataFrame(rows), max_dt


def print_non_ok_seed_counts(data, system, max_dt):
    """Print the number of distinct non-successful seeds for each method."""
    system_data = data[(data["system"] == system) & (data["dt"] == max_dt)]
    counts = (
        system_data[system_data["status"] != "ok"]
        .groupby("method")["seed"]
        .nunique()
    )
    # print(f"{system} (dt={format_dt(max_dt)}): non-ok seed counts")
    for method in METHOD_ORDER:
        count = counts.get(method, 0)
        if count > 0:
            print(f"  {method}: {count}")


def plot_metric(metric, statistic, output_dir, image_format, dpi, data=None, output=None, filtered=False):
    spec = METRICS[metric]
    data = load_detail(metric) if data is None else data
    if output is not None and data["system"].nunique() != 1:
        raise ValueError("--output requires exactly one system")
    # metric_dir = output_dir / metric / statistic
    metric_dir = output_dir
    for system, system_label in SYSTEM_LABELS.items():
        summary, max_dt = aggregate_at_max_dt(
            data, spec["value"], system, statistic, spec["ok_status_only"],
        )
        if metric == "training_time" and np.isfinite(max_dt):
            print_non_ok_seed_counts(data, system, max_dt)
        if summary.empty:
            print(f"Skipped {metric}/{system}: no finite positive values at maximum dt.")
            continue

        fig, ax = plt.subplots(figsize=(6, 5))
        x_positions = np.arange(len(summary))
        values = summary["center"].to_numpy(dtype=float)
        bars = ax.bar(
            x_positions, values, width=0.6,
            color=[METHOD_COLORS[method] for method in summary["method"]],
        )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(summary["method"], rotation=90, ha="center", fontsize=18)
        ax.tick_params(axis="x", which="major", length=0, width=1.5)
        # ax.set_xticks([])
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
        ax.tick_params(axis="y", which="major", labelsize=20, length=4, width=1.5)

        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(values) * 0.01,
                    f"{value:.0f}", ha="center", va="bottom", fontsize=20)

        if filtered:
            pass  # Keep the selected values visible without whole-study tick limits.
        elif system == "fixed_point":
            # ax.set_ylim(1e-8, 50)
            ax.set_yticks([8000, 16000, 24000])
            ax.set_yticklabels(['0.8', '1.6', '2.4'])
        elif system == "limit_cyc":
            # ax.set_ylim(1e-8, 50)
            ax.set_yticks([13000, 26000, 39000])
            ax.set_yticklabels(['1.3', '2.6', '3.9'])
        elif system == "duffing":
            # ax.set_ylim(1e-8, 50)
            ax.set_yticks([12000, 24000, 36000])
            ax.set_yticklabels(['1.2', '2.4', '3.6'])
        elif system == "vanderpol":
            # ax.set_ylim(1e-8, 50)
            ax.set_yticks([14000, 28000, 42000])
            ax.set_yticklabels(['1.4', '2.8', '4.2'])

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(2)
        ax.spines["bottom"].set_linewidth(2)
        fig.tight_layout()

        path = output if output is not None else metric_dir / f"{spec['filename']}_{system}_{statistic}.{image_format}"
        save_figure(fig, path, dpi)


def main():
    parser = argparse.ArgumentParser(description="Plot mean or median seed-level bars at each system's maximum dt.")
    parser.add_argument("--metric", choices=[*METRICS, "all"], default="training_time")
    parser.add_argument("--stat", choices=["mean", "median", "both"], default="median")
    add_input_filters(parser)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output-dir", type=Path, help="Directory for new figures; existing files are never replaced.")
    outputs.add_argument("--output", type=Path, help="One new figure; select one metric, statistic and system.")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="svg")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    metrics = list(METRICS) if args.metric == "all" else [args.metric]
    statistics = ["mean", "median"] if args.stat == "both" else [args.stat]
    if args.output is not None and (len(metrics) != 1 or len(statistics) != 1):
        parser.error("--output requires one metric and one statistic")
    output_dir = args.output_dir or default_output_directory("training_time")
    try:
        for metric in metrics:
            data = load_filtered_detail(metric, args)
            for statistic in statistics:
                plot_metric(metric, statistic, output_dir, args.format, args.dpi, data, args.output, bool(args.method or args.dt or args.seed))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
