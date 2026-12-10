"""Draw independent trajectory panels from evaluated model predictions."""
from __future__ import annotations

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.trajectories import METHODS, SystemSpec, expanded_limits

COLORS = {
    "SEEK": "#50AAD8",
    "PSE": "#D06569",
    "WSINDy": "#C9A1CB",
    "SINDy": "#D8A0A7",
    "PySR": "#F4B36B",
    "EQL": "#4AB4B2",
    "Measurements": "#181818",
}
def first_global_exit_index(
    prediction: np.ndarray,
    safety_limits_by_dimension: dict[int, tuple[float, float]],
) -> int | None:
    """Return the first exit across all displayed states, matching the legacy Wheel plot."""
    prediction = np.asarray(prediction, dtype=float)
    invalid = np.zeros(len(prediction), dtype=bool)
    for dimension, (low, high) in safety_limits_by_dimension.items():
        values = prediction[:, dimension]
        invalid |= (~np.isfinite(values)) | (values < low) | (values > high)
    first_invalid = np.flatnonzero(invalid)
    return int(first_invalid[0]) if first_invalid.size else None


def truncate_at_index(values: np.ndarray, cutoff_index: int | None) -> np.ndarray:
    shown = np.asarray(values, dtype=float).copy()
    if cutoff_index is not None:
        shown[cutoff_index:] = np.nan
    return shown


def plot_measurements(ax: plt.Axes, times: np.ndarray, values: np.ndarray) -> None:
    """Draw every original high-resolution sample as one continuous trace."""
    ax.plot(
        times,
        values,
        color=COLORS["Measurements"],
        linewidth=0.95,
        linestyle="-",
        antialiased=True,
        zorder=5,
    )


def style_axis(
    ax: plt.Axes,
    spec: SystemSpec,
    dimension: int,
    reference: np.ndarray,
    show_ylabel: bool,
) -> tuple[tuple[float, float], tuple[float, float]]:
    display_limits = expanded_limits(reference[:, dimension], spec.display_scale)
    safety_limits = display_limits
    ax.set_ylim(*display_limits)
    ax.set_xlim(spec.time_offset, spec.time_offset + spec.horizon)
    if spec.x_ticks:
        ax.set_xticks(spec.x_ticks)
    if show_ylabel:
        ax.set_ylabel(spec.state_labels[dimension], fontsize=10.5, labelpad=4)
    ax.tick_params(axis="both", labelsize=8, length=2.8, width=0.7, pad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)
    return display_limits, safety_limits


def draw_sampling_period_svg(
    result: dict[str, object],
    period: float,
    destination: Path,
    *,
    show_ylabel: bool = True,
    embed_labels: bool = True,
) -> None:
    """Export one independent two-state sampling-period panel.

    The resource is self-contained: both state axes, ticks, the sampling-period
    title, the time label, measurements, and all method trajectories can be
    embedded in the SVG. When ``embed_labels`` is false, the sampling-period
    title, state names, and time symbol are omitted for external annotation
    during figure composition. The axes and tick
    labels are always retained.
    """
    spec: SystemSpec = result["spec"]  # type: ignore[assignment]
    try:
        period_index = list(spec.periods).index(period)
    except ValueError as exc:
        raise ValueError(
            f"Sampling period {period} is not configured for {spec.key}"
        ) from exc

    reference_t = np.asarray(result["reference_t"]) + spec.time_offset
    reference = np.asarray(result["reference"])
    model_t = np.asarray(result["model_t"]) + spec.time_offset
    predictions = result["predictions"]
    safety_limits = {
        dimension: expanded_limits(reference[:, dimension], spec.display_scale)
        for dimension in (0, 1)
    }
    cutoff_indices = {
        method: first_global_exit_index(predictions[period][method], safety_limits)
        for method in METHODS
    }

    fig, axes = plt.subplots(2, 1, figsize=(3.3, 2.1), sharex=True, sharey="row")
    if embed_labels:
        axes[0].set_title(
            rf"$T_s={spec.displayed_periods[period_index]} \mathrm{{s}}$",
            fontsize=10.5,
            pad=3,
        )
    for dimension, ax in enumerate(axes):
        style_axis(
            ax,
            spec,
            dimension,
            reference,
            show_ylabel=embed_labels and show_ylabel,
        )
        for method in METHODS:
            values = predictions[period][method][:, dimension]
            shown = truncate_at_index(values, cutoff_indices[method])
            ax.plot(
                model_t,
                shown,
                color=COLORS[method],
                linewidth=1.15,
                solid_capstyle="round",
                zorder=2,
            )
        plot_measurements(ax, reference_t, reference[:, dimension])
        if dimension == 1:
            if embed_labels:
                ax.set_xlabel(r"$t$", fontsize=10)
        else:
            ax.tick_params(labelbottom=False)

    fig.subplots_adjust(
        left=0.20,
        right=0.95 if not embed_labels else 0.975,
        bottom=0.17,
        top=0.86,
        hspace=0.10,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, format="svg", facecolor="white")
    fig.savefig(destination.with_suffix(".pdf"), facecolor="white")
    fig.savefig(destination.with_suffix(".png"), dpi=220, facecolor="white")
    plt.close(fig)


