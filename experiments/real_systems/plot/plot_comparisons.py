"""Render PSE-inspired real-system panels e and f at the largest sampling period.

Panel e adapts the clean accuracy--complexity bubble-map language of PSE Fig. 5:
soft translucent markers, direct labels, generous whitespace, and minimal axes.
Filled circles denote fully valid rollouts, open circles partial validity, and X
markers complete divergence. The current benchmark spans orders of magnitude,
so logarithmic axes are retained. Bubble *area* encodes four order-of-magnitude
classes of training/search time, not uncertainty.

Panel f reports physical-quantity relative errors only for the largest sampling
period of each system. Existing figures are not overwritten.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
FIGURE_CODE = SCRIPT_DIR
if str(FIGURE_CODE) not in sys.path:
    sys.path.insert(0, str(FIGURE_CODE))

import plot_style as metrics  # noqa: E402


SYSTEM_ORDER = (
    "Pendulum",
    "Wheel_shimmy",
    "Neural_integration",
    "Inverted_Flag",
)
METHODS = metrics.METHODS
# Panel f places the proposed method first.  Panel e keeps the historical
# baseline ordering because marker order has no categorical-axis meaning.
F_METHODS = ("SEEK", "PSE", "WSINDy", "SINDy", "PySR", "EQL")
COLORS = metrics.COLORS
MSE_CAP = metrics.MSE_DISPLAY_CAP
BUBBLE_DIAMETER_SCALE = 1.5
PANEL_E_TICK_FONT_SIZE = 12.0

# Four discrete training-time classes make the marker-size differences easier
# to read than a continuous size ramp. Values are Matplotlib scatter areas
# (pt^2) before applying the common diameter scale above.
TIME_AREA_CLASSES = (
    (10.0, 40.0),
    (100.0, 90.0),
    (1000.0, 160.0),
    (np.inf, 250.0),
)

# System-specific display windows keep the scientifically relevant finite
# comparisons readable. Values outside a window are retained as boundary
# markers with their actual values annotated; complete divergence is shown by
# an X at the top boundary. This prevents one extreme method from collapsing
# the remaining five points into a visually indistinguishable cluster.
PANEL_E_LIMITS = {
    "Pendulum": ((4.5, 42.0), (3.0e-3, 10.0)),
    "Wheel_shimmy": ((8.0, 190.0), (1.5e-2, 3.5)),
    # NI uses ordinary logarithmic axes wide enough to include the true WSINDy
    # MSE (3.931) and EQL complexity (381), without clipping or arrows.
    "Neural_integration": ((15.0, 470.0), (5.0e-3, 8.0)),
    "Inverted_Flag": ((10.0, 220.0), (3.5e-3, 1.2e-2)),
}

PANEL_E_TICKS = {
    "Pendulum": ((5, 10, 20, 40), (0.005, 0.05, 0.5, 5.0)),
    "Wheel_shimmy": ((10, 30, 100), (0.02, 0.1, 0.5, 2.0)),
    "Neural_integration": ((20, 40, 80, 160, 320), (0.005, 0.05, 0.5, 5.0)),
    "Inverted_Flag": ((10, 20, 50, 100, 200), (0.004, 0.006, 0.008, 0.012)),
}

SYSTEM_TITLES = {
    "Pendulum": "Pendulum",
    "Wheel_shimmy": "Wheel shimmy",
    "Neural_integration": "Neuronal integration",
    "Inverted_Flag": "Inverted flag",
}
QUANTITY_TITLES = {
    "Pendulum": r"rope length $L$",
    "Wheel_shimmy": r"natural frequency $\omega_n$",
    "Neural_integration": r"steady potential $V_{\mathrm{ss}}$",
    "Inverted_Flag": r"oscillation amplitude $A$",
}

PARTIAL_LABEL_OFFSETS = {
    "Wheel_shimmy": (7, -14),
    "Neural_integration": (7, -14),
}


def time_area_function(_records: list[dict]):
    def area(seconds: float) -> float:
        value = max(0.0, float(seconds))
        for upper, marker_area in TIME_AREA_CLASSES:
            if value < upper:
                return marker_area
        raise RuntimeError("unreachable training-time class")

    return area


def fully_valid(row: dict) -> bool:
    mse = float(row["rollout_mse"])
    return np.isfinite(mse) and mse > 0 and float(row["valid_rate"]) >= 0.999


def marker(row: dict) -> str:
    if fully_valid(row):
        return "o"
    return "o" if float(row["valid_rate"]) > 0 else "X"


def soften_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(which="major", width=0.75, length=3.5, labelsize=7.2)
    ax.tick_params(which="minor", width=0.55, length=2.0)
    ax.grid(False)


def limits_for_system(_rows: list[dict], system: str) -> tuple[tuple[float, float], tuple[float, float]]:
    return PANEL_E_LIMITS[system]


def high_boundary(limits: tuple[float, float], inset_fraction: float = 0.15) -> float:
    """Return an inside-the-axis boundary position in logarithmic coordinates."""
    lower, upper = np.log10(limits)
    return float(10 ** (upper - inset_fraction * (upper - lower)))


def compact_number(value: float) -> str:
    return f"{value:.3g}"


def scientific_tick_label(value: float) -> str:
    """Format a positive tick as a coefficient times a power of ten."""
    exponent = int(np.floor(np.log10(value)))
    coefficient = value / (10.0**exponent)
    if np.isclose(coefficient, 1.0):
        return rf"$10^{{{exponent}}}$"
    return rf"${coefficient:.3g}\times10^{{{exponent}}}$"


def draw_panel_e_axis(
    ax: plt.Axes,
    rows: list[dict],
    index: dict[tuple[str, str, str], dict],
    system: str,
    area_for_time,
) -> None:
    dt = metrics.DT_ORDER[system][-1]
    xlim, ylim = limits_for_system(rows, system)
    x_boundary = high_boundary(xlim)
    y_boundary = high_boundary(ylim)
    standard_ni = system == "Neural_integration"

    for method in METHODS:
        row = index[(system, dt, method)]
        valid = fully_valid(row)
        mark = marker(row)
        color = COLORS[method]
        actual_x = float(row["complexity"])
        actual_y = float(row["rollout_mse"])
        if standard_ni:
            # The ordinary log ranges contain both NI finite outliers, so retain
            # their true coordinates rather than using boundary caps.
            plot_x = min(actual_x, xlim[1])
            plot_y = min(actual_y, ylim[1]) if valid else y_boundary
        else:
            plot_x = x_boundary if actual_x > xlim[1] else actual_x
            plot_y = (y_boundary if actual_y > ylim[1] else actual_y) if valid else y_boundary
        size_scale = BUBBLE_DIAMETER_SCALE if mark == "o" else 1.0
        ax.scatter(
            plot_x,
            plot_y,
            s=area_for_time(float(row["train_seconds"])) * size_scale**2,
            marker=mark,
            facecolor=color if valid else "none",
            edgecolor=color,
            linewidth=1.5 if valid else 1.8,
            alpha=0.68 if valid else 0.92,
            zorder=3,
        )
        rate = float(row["valid_rate"])
        if not valid and rate > 0:
            dx, dy = PARTIAL_LABEL_OFFSETS[system]
            ax.annotate(
                f"{rate:.0%} valid",
                (plot_x, plot_y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.2,
                color="#222222",
                ha="left",
                va="center",
                zorder=4,
            )

        if valid and actual_y > ylim[1]:
            ax.annotate(
                rf"$\uparrow$ {compact_number(actual_y)}",
                (plot_x, plot_y),
                xytext=(0, -11),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=6.0,
                color="#333333",
                zorder=5,
            )
        if actual_x > xlim[1]:
            ax.annotate(
                rf"$C={actual_x:.0f}\;\rightarrow$",
                (plot_x, plot_y),
                xytext=(-7, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=6.0,
                color="#333333",
                zorder=5,
            )

    x_ticks, y_ticks = PANEL_E_TICKS[system]
    if standard_ni:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=10)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        ax.yaxis.set_major_locator(FixedLocator(y_ticks))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10.0, numticks=7))
            axis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(FixedLocator(x_ticks))
        ax.yaxis.set_major_locator(FixedLocator(y_ticks))
    ax.set_xticklabels([compact_number(value) for value in x_ticks])
    ax.set_yticklabels([scientific_tick_label(value) for value in y_ticks])
    if any(not fully_valid(index[(system, dt, method)]) for method in METHODS):
        ax.axhline(y_boundary, color="#B8B8B8", linestyle=(0, (2, 2)), linewidth=0.75)
    ax.set_title(
        rf"{SYSTEM_TITLES[system]}  ($T_s={dt}$ s)",
        fontsize=9.0,
        pad=9,
    )
    ax.set_xlabel("Expression complexity", fontsize=8.0)
    soften_axes(ax)
    # The original trajectory SVGs use larger source fonts before
    # being reduced in the figure layout. At the retained 400 x 243.75 image
    # rectangle, 12 pt renders at about 21 px and matches those legacy panels.
    ax.tick_params(which="major", labelsize=PANEL_E_TICK_FONT_SIZE)


def build_panel_e_external_text(
    rows: list[dict],
    area_for_time,
    system: str,
) -> plt.Figure:
    """Build panel e with titles and axis labels left for figure assembly.

    Axes, numeric ticks, marks, the divergence cap, and validity annotations
    remain in the SVG.  The system title and x/y axis names are intentionally
    omitted so they can be moved independently in the figure layout.
    """
    index = metrics.record_index(rows)
    fig, ax = plt.subplots(1, 1, figsize=(3.2, 1.95), dpi=300)
    draw_panel_e_axis(ax, rows, index, system, area_for_time)
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    # Scientific-notation ticks at the legacy-matched 12 pt size need a wider
    # fixed-canvas margin; otherwise their coefficients are clipped in the figure layout.
    fig.subplots_adjust(left=0.30, right=0.98, bottom=0.15, top=0.90)
    return fig


def max_dt_physical_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for system in SYSTEM_ORDER:
        max_dt = float(metrics.DT_ORDER[system][-1])
        for row in rows:
            if row["system"] == system and math.isclose(
                float(row["sampling_period_s"]), max_dt, rel_tol=0.0, abs_tol=1e-9
            ):
                output.append(row)
    return output


def float_or_nan(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def draw_panel_f_axis(
    ax: plt.Axes,
    rows: list[dict[str, str]],
    system: str,
    *,
    show_ylabel: bool,
) -> None:
    subset = {row["method"]: row for row in rows if row["system"] == system}
    x = np.arange(len(F_METHODS))
    floor = 0.025
    finite_values: list[float] = []
    for position, method in enumerate(F_METHODS):
        row = subset[method]
        value = float_or_nan(row["relative_error_percent"])
        success = int(row["success_count"])
        total = int(row["total_count"])
        # A physical quantity is reported only when every required rollout is
        # valid.  Partial success is not a comparable estimate and is shown as
        # N/A, without a hatched partial bar or a success-count annotation.
        fully_valid = success == total and total > 0
        if np.isfinite(value) and fully_valid:
            finite_values.append(value)
            bar = ax.bar(
                position,
                value,
                width=0.68,
                color=COLORS[method],
                edgecolor="white",
                linewidth=0.65,
                alpha=0.90,
                zorder=2,
            )[0]
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value * 1.15,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                color="#222222",
            )
        else:
            ax.text(
                position,
                floor,
                "N/A",
                ha="center",
                va="bottom",
                fontsize=6.0,
                color=COLORS[method],
                rotation=90,
            )

    upper = max(100.0, max(finite_values, default=1.0) * 2.2)
    ax.set_yscale("log")
    ax.set_ylim(0.02, upper)
    ax.set_xlim(-0.65, len(F_METHODS) - 0.35)
    ax.set_xticks(x, F_METHODS, rotation=25, ha="right", fontsize=6.6)
    ax.set_title(
        f"{SYSTEM_TITLES[system]}\n{QUANTITY_TITLES[system]}",
        fontsize=8.8,
        pad=6,
    )
    ax.set_xlabel(rf"$T_s={metrics.DT_ORDER[system][-1]}$ s", fontsize=7.3)
    if show_ylabel:
        ax.set_ylabel("Relative error (%)", fontsize=8.0)
    soften_axes(ax)


def build_panel_f_external_text(
    rows: list[dict[str, str]],
    system: str,
) -> plt.Figure:
    """Build the physical-error panel with labels retained for portable assembly."""
    fig, ax = plt.subplots(1, 1, figsize=(3.2, 1.85), dpi=300)
    draw_panel_f_axis(ax, rows, system, show_ylabel=False)
    ax.set_title("")
    ax.set_xlabel(rf"$T_s={metrics.DT_ORDER[system][-1]}$ s", fontsize=10)
    ax.set_ylabel("")
    ax.set_xticks(range(len(F_METHODS)), F_METHODS, rotation=45, ha="right", fontsize=10)
    ax.tick_params(axis="y", labelsize=10)
    for text in ax.texts:
        text.set_fontsize(9)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.34, top=0.92)
    return fig

