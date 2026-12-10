"""Quantify the positive-pseudotime fraction of each SEEK field."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RATES = ("05", "06", "10", "15", "30")


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, default=project / "data")
    parser.add_argument("--cache-dir", type=Path, default=project / "results" / "bio_fields")
    parser.add_argument("--output", type=Path, default=project / "outputs" / "metrics" / "bio_streamline_metrics.csv")
    args = parser.parse_args()
    from check_inputs import require_inputs
    require_inputs(args.source_root, "metrics")
    import h5py
    from sklearn.neighbors import KNeighborsRegressor

    with h5py.File(args.source_root / "bio" / "hspc_30.h5ad", "r") as data:
        umap = np.asarray(data["obsm/X_UMAP"], dtype=float)[:, :2]
        ptime = np.asarray(data["obs/ptime"], dtype=float)
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Choose a new output file; existing results are protected.")
    ptime_model = KNeighborsRegressor(n_neighbors=40, weights="distance").fit(umap, ptime)

    rows = []
    for rate in RATES:
        cached = np.load(args.cache_dir / f"rate_{rate}.npz")
        grid, field = cached["grid"], cached["field"]
        mesh = np.column_stack([m.ravel() for m in np.meshgrid(grid[0], grid[1])])
        p_grid = ptime_model.predict(mesh).reshape(len(grid[1]), len(grid[0]))
        grad_y, grad_x = np.gradient(p_grid, grid[1], grid[0])
        speed = np.sqrt(field[0] ** 2 + field[1] ** 2)
        grad_norm = np.sqrt(grad_x ** 2 + grad_y ** 2)
        directional_derivative = field[0] * grad_x + field[1] * grad_y
        valid = np.isfinite(directional_derivative) & (speed > 0) & (grad_norm > 0)

        rows.append({
            "rate": rate,
            "sampling_interval": {"05": 0.2, "06": 1 / 6, "10": 0.1, "15": 1 / 15, "30": 1 / 30}[rate],
            "positive_direction_fraction": float(np.mean(directional_derivative[valid] > 0)),
        })

    output = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    with open(args.output.with_suffix(".json"), "w", encoding="utf-8") as stream:
        json.dump(output.to_dict(orient="records"), stream, indent=2)
    print(output.to_string(index=False))
    print(args.output)


if __name__ == "__main__":
    main()
