"""Export the paper-aligned HSPC cell-type palette as a standalone legend PDF."""

from __future__ import annotations

import argparse
from pathlib import Path


from plot_bio_streamlines import apply_paper_celltype_palette, save_celltype_legend


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=project / "data")
    parser.add_argument(
        "--output",
        type=Path,
        default=project / "figures" / "bio_celltype_legend.pdf",
    )
    args = parser.parse_args()
    from check_inputs import require_inputs
    require_inputs(args.source_root, "legend")
    import anndata as ad

    adata = apply_paper_celltype_palette(
        ad.read_h5ad(args.source_root / "bio" / "hspc_30.h5ad")
    )
    save_celltype_legend(adata, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
