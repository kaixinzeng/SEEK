"""Call the supplied node.py/scDiffEq pipeline and crop its clean stream panel."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


RATES = ("05", "06", "10", "15", "30")

# Exact colors already used by the other main-text figures in the supplied
# manuscript draft.  The mapping keeps related HSPC fates visually distinct
# while making Figure 2 part of the paper-wide color system.
PAPER_CELLTYPE_PALETTE = {
    "BMEP": "#2C6DA1",
    "CDP": "#4FA8D5",
    "EEP": "#809B5C",
    "GMP": "#4AB4B2",
    "HSC": "#BDA55D",
    "MKP": "#F4B36B",
    "Myeloblast": "#D06569",
    "Pro-B1": "#D8A0A7",
    "Pro-B2": "#7D4F87",
    "Proerythroblast": "#C9A1CB",
}


def apply_paper_celltype_palette(adata):
    """Replace only display colors; coordinates, labels, and fields are unchanged."""
    labels = [str(value) for value in adata.obs["cluster"].cat.categories]
    missing = [label for label in labels if label not in PAPER_CELLTYPE_PALETTE]
    if missing:
        raise KeyError(f"No manuscript color assigned for cell types: {missing}")
    adata.uns["cluster_colors"] = [PAPER_CELLTYPE_PALETTE[label] for label in labels]
    return adata


def save_celltype_legend(adata, output: Path) -> None:
    """Export the paper-aligned HSPC palette as a horizontal legend strip."""
    output = Path(output)
    clusters = adata.obs["cluster"]
    labels = [str(value) for value in clusters.cat.categories]
    colors = [str(value) for value in adata.uns["cluster_colors"]]
    if len(labels) != len(colors):
        raise ValueError("The supplied cluster labels and cluster colors do not align.")

    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=8,
            markerfacecolor=color,
            markeredgecolor="none",
            label=label,
        )
        for label, color in zip(labels, colors)
    ]
    # Matplotlib fills multi-row legends by columns; interleave the inputs so
    # the displayed rows retain the supplied category order.
    order = [index for column in range(5) for index in (column, column + 5)]
    handles = [handles[index] for index in order]
    labels = [labels[index] for index in order]
    figure, axis = plt.subplots(figsize=(10.0, 1.15))
    axis.set_axis_off()
    axis.legend(
        handles=handles,
        labels=labels,
        loc="center",
        bbox_to_anchor=(0.0, 0.0, 1.0, 1.0),
        mode="expand",
        ncol=5,
        frameon=False,
        fontsize=11,
        handletextpad=0.45,
        columnspacing=1.2,
        borderaxespad=0.0,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    project = Path(__file__).resolve().parents[1]
    parser.add_argument("--source-root", type=Path, default=project / "data")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project / "outputs" / "streamlines" / "figures",
    )
    parser.add_argument(
        "--field-dir",
        type=Path,
        default=project / "outputs" / "streamlines" / "bio_fields",
    )
    parser.add_argument(
        "--legend-output",
        type=Path,
        default=project / "outputs" / "streamlines" / "bio_celltype_legend.pdf",
    )
    parser.add_argument(
        "--scdiffeq-src",
        type=Path,
        default=project / "third_party" / "scDiffEq" / "src",
        help="Pinned scDiffEq source directory bundled with this package.",
    )
    parser.add_argument("--dependency-path", type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() or args.field_dir.exists() or args.legend_output.exists():
        parser.error("Choose fresh output, field and legend paths; existing runs are protected.")
    from check_inputs import require_inputs
    require_inputs(args.source_root, "plots")
    import anndata as ad

    bio_dir = args.source_root / "bio"
    sys.path.insert(0, str(bio_dir))
    if args.dependency_path is not None:
        sys.path.insert(0, str(args.dependency_path))
    from node import SymbolicVectorFieldODE

    scdiffeq_src = args.scdiffeq_src.resolve()
    base = apply_paper_celltype_palette(ad.read_h5ad(bio_dir / "hspc_30.h5ad"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.field_dir.mkdir(parents=True, exist_ok=True)
    save_celltype_legend(base, args.legend_output)
    print(args.legend_output)

    for rate in RATES:
        adata = base.copy()
        model = SymbolicVectorFieldODE(
            adata=adata,
            vector_field_path=bio_dir / f"koopman_out_rate_{rate}.json",
            time_key="time",
            use_key="X_pca",
            ode_solver="rk4",
            ode_steps=4,
        )
        result = model.build_and_plot_streamlines(
            data_key="X_pca",
            embedding_key="X_UMAP",
            point_color_key="ptime",
            point_cmap="viridis",
            colorbar_label="Pseudotime",
            n_neighbors=15,
            point_alpha=0.8,
            vector_batch_size=256,
            scdiffeq_src_root=str(scdiffeq_src),
            save=None,
            show=False,
        )

        plot = result["plot"]
        figure = plot["figure"]
        axes = np.atleast_1d(plot["axes"])
        stream_axis = axes[-1]
        figure.canvas.draw()
        bbox = stream_axis.get_window_extent(figure.canvas.get_renderer())
        bbox = bbox.transformed(figure.dpi_scale_trans.inverted())
        output = args.output_dir / f"bio_streamline_rate_{rate}.pdf"
        figure.savefig(output, format="pdf", bbox_inches=bbox, pad_inches=0)
        plt.close(figure)

        np.savez_compressed(
            args.field_dir / f"rate_{rate}.npz",
            grid=result["X_grid"],
            field=result["V_grid"],
            v_umap=result["V_emb"],
        )
        print(output)


if __name__ == "__main__":
    main()
