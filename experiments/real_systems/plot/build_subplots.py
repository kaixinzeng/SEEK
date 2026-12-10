"""Generate independent trajectory, test-MSE, and physical-error panels.

Run from the package root: python plot/build_subplots.py
All output images are ordinary SVG/PNG files.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

from evaluation import run_evaluation as paper_metrics  # noqa: E402
from evaluation import trajectories as trajectory_data  # noqa: E402
from evaluation.run_evaluation import write_csv  # noqa: E402
import plot_comparisons as ef  # noqa: E402
import plot_trajectories as trajectories  # noqa: E402
from utils import result_sources as sources  # noqa: E402


PARTS = ROOT / "figures"
RESULT_ROOTS = {
    "SEEK": "KODIS",
    "EQL": "EQL",
    "PySR": "PySR",
    "SINDy": "SINDy",
    "WSINDy": "WSINDy",
    "PSE": "PSE",
}
SYSTEMS = (
    ("pendulum", "Pendulum"),
    ("wheel", "Wheel_shimmy"),
    ("neural", "Neural_integration"),
    ("flag", "Inverted_Flag"),
)
METHODS = trajectory_data.METHODS


def configure_sources() -> None:
    """Keep selected archives as defaults; honor explicit fresh-result selection."""
    sources.METHOD_RESULT_ROOTS.update(RESULT_ROOTS)


def test_records() -> list[dict]:
    records = paper_metrics.collect_test_records()
    write_csv(PARTS / "test_mse_summary.csv", records)
    return records


def save_svg_and_png(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".svg"), dpi=300, facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), facecolor="white")
    fig.savefig(stem.with_suffix(".png"), dpi=300, facecolor="white")
    plt.close(fig)


def trajectory_parts() -> list[Path]:
    output: list[Path] = []
    for short_name, _ in SYSTEMS:
        spec = trajectory_data.SYSTEMS[short_name]
        print(f"[trajectory panels] {spec.title}", flush=True)
        result = trajectory_data.run_system(
            spec, trajectory_index=0,
            sim_dt=trajectory_data.SIM_DT,
            max_abs=trajectory_data.MAX_ABS,
        )
        for period in spec.periods:
            token = str(period).replace(".", "p")
            destination = PARTS / "trajectories" / f"panel_{short_name}_dt{token}.svg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            trajectories.draw_sampling_period_svg(
                result, period, destination,
                show_ylabel=True, embed_labels=True,
            )
            output.append(destination)
    return output


def physical_parts() -> tuple[list[dict], list[Path]]:
    summary, detail = paper_metrics.collect_physical_records()
    write_csv(PARTS / "physical_summary.csv", summary)
    write_csv(PARTS / "physical_per_trajectory.csv", detail)
    max_rows = ef.max_dt_physical_rows(summary)
    output: list[Path] = []
    for short_name, system in SYSTEMS:
        stem = PARTS / "f" / f"panel_f_{short_name}"
        save_svg_and_png(ef.build_panel_f_external_text(max_rows, system), stem)
        output.append(stem.with_suffix(".svg"))
    return summary, output


def metric_parts(records: list[dict]) -> list[Path]:
    # Exceptional finite MSE/complexity values are placed at the visible
    # boundary and labeled with their true values.
    y_windows = {
        "Pendulum": (0.002, 5.0),
        "Wheel_shimmy": (0.004, 3.0),
        "Neural_integration": (0.008, 0.25),
        "Inverted_Flag": (0.0025, 0.3),
    }
    y_ticks = {
        "Pendulum": (0.01, 0.1, 1.0),
        "Wheel_shimmy": (0.01, 0.1, 1.0),
        "Neural_integration": (0.01, 0.1),
        "Inverted_Flag": (0.01, 0.1),
    }
    x_windows_and_ticks = {
        "Pendulum": ((4.2, 90.0), (5, 10, 20, 50)),
        # EQL has C=5350 here. Keep the five comparable points readable and
        # put EQL on the right boundary with its actual complexity annotated.
        "Wheel_shimmy": ((8.0, 250.0), (10, 30, 100)),
        "Neural_integration": ((12.0, 700.0), (20, 50, 100, 500)),
        "Inverted_Flag": ((10.0, 250.0), (10, 20, 50, 100, 200)),
    }
    for _, system in SYSTEMS:
        x_window, x_ticks = x_windows_and_ticks[system]
        ef.PANEL_E_LIMITS[system] = (x_window, y_windows[system])
        ef.PANEL_E_TICKS[system] = (x_ticks, y_ticks[system])

    original_draw = ef.draw_panel_e_axis

    def draw_without_arrow_glyphs(ax, *args, **kwargs):
        original_draw(ax, *args, **kwargs)
        for annotation in ax.texts:
            label = annotation.get_text()
            if label.startswith(r"$\uparrow$"):
                value = float(label.removeprefix(r"$\uparrow$ "))
                annotation.set_text(ef.scientific_tick_label(value))
                annotation.set_position((0, 13))
                annotation.set_va("bottom")
            elif r"\rightarrow" in label:
                annotation.set_text(label.replace(r"\;\rightarrow", ""))
                annotation.set_position((0, 16))
                annotation.set_ha("center")
                annotation.set_va("bottom")

    ef.draw_panel_e_axis = draw_without_arrow_glyphs
    area = ef.time_area_function(records)
    output: list[Path] = []
    for short_name, system in SYSTEMS:
        stem = PARTS / "e" / f"panel_e_{short_name}"
        save_svg_and_png(ef.build_panel_e_external_text(records, area, system), stem)
        output.append(stem.with_suffix(".svg"))
    ef.draw_panel_e_axis = original_draw
    return output


def main() -> None:
    global PARTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=PARTS,
        help="Directory for independent panels and metric CSVs",
    )
    parser.add_argument(
        "--metrics-only", action="store_true",
        help="Only refresh the four test-MSE/complexity panels and their CSV",
    )
    sources.add_source_arguments(parser)
    args = parser.parse_args()
    PARTS = args.output_dir.resolve()
    sources.configure_from_args(args)
    configure_sources()
    records = test_records()
    if args.metrics_only:
        plots = metric_parts(records)
        print(f"[done] {len(plots)} metric panels in {PARTS}", flush=True)
        return
    trajectory = trajectory_parts()
    physical_rows, f_plots = physical_parts()
    e_plots = metric_parts(records)
    print(
        f"[done] {len(trajectory) + len(e_plots) + len(f_plots)} independent panels "
        f"in {PARTS}; physical rows={len(physical_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
