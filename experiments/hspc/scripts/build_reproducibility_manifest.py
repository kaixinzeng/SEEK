"""Create hashes and structured metadata for the bundled HSPC inputs."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import anndata as ad
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(relative + b"\0" + sha256(path).encode("ascii") + b"\n")
    return digest.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    bio = project / "data" / "bio"
    docs = project / "docs"
    engine = project / "engine" / "seek_hspc_identification.py"
    scdiffeq = project / "third_party" / "scDiffEq"
    files = [
        bio / "hspc_30.h5ad",
        bio / "rollout30.npz",
        bio / "node.py",
        *[bio / f"koopman_out_rate_{rate}.json" for rate in ("05", "06", "10", "15", "30")],
        engine,
    ]

    rows = []
    for path in files:
        rows.append({
            "path": path.relative_to(project).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })
    rows.append({
        "path": "third_party/scDiffEq/",
        "bytes": sum(path.stat().st_size for path in scdiffeq.rglob("*") if path.is_file()),
        "sha256": tree_sha256(scdiffeq),
    })

    with (docs / "INPUT_MANIFEST.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("path", "bytes", "sha256"))
        writer.writeheader()
        writer.writerows(rows)

    adata = ad.read_h5ad(bio / "hspc_30.h5ad", backed="r")
    h5ad = {
        "cells": int(adata.n_obs),
        "genes": int(adata.n_vars),
        "X_pca_shape": list(adata.obsm["X_pca"].shape),
        "X_UMAP_shape": list(adata.obsm["X_UMAP"].shape),
        "obs_columns": list(adata.obs.columns),
        "ptime_range": [float(np.nanmin(adata.obs["ptime"])), float(np.nanmax(adata.obs["ptime"]))],
        "time_values": [float(value) for value in np.unique(adata.obs["time"])],
        "cluster_categories": [str(value) for value in adata.obs["cluster"].cat.categories],
        "cluster_colors_archived": [str(value) for value in adata.uns["cluster_colors"]],
    }
    adata.file.close()

    with np.load(bio / "rollout30.npz", allow_pickle=False) as data:
        rollout = {
            key: {"shape": list(data[key].shape), "dtype": str(data[key].dtype)}
            for key in ("X_rollout", "t", "X0", "init_indices", "init_time")
        }

    rate_records = []
    for rate in ("05", "06", "10", "15", "30"):
        record = json.loads((bio / f"koopman_out_rate_{rate}.json").read_text(encoding="utf-8"))
        rate_records.append({
            "rate": rate,
            "sampling_intervals": int(record["sampling_rate"]),
            "selected_time_indices": record["selected_time_indices"],
            "visible_points": len(record["selected_time_indices"]),
            "dt": float(record["dt"]),
            "train_trajectory_indices": record["train_trajectory_indices"],
            "test_trajectory_indices": record["test_trajectory_indices"],
            "outer_split_seed": int(record["outer_split_seed"]),
            "hyperparameters": record["hyperparameters"],
            "engine_sha256": str(record["engine_sha256"]).lower(),
            "training_seconds": float(record["training_seconds"]),
            "test_error": float(record["test_error"]),
        })

    manifest = {
        "hspc": h5ad,
        "rollout": rollout,
        "rates": rate_records,
        "bundled_engine_sha256": sha256(engine),
        "bundled_engine_matches_archived_rate_30": sha256(engine) == rate_records[-1]["engine_sha256"],
        "scdiffeq_version": "1.1.0",
        "scdiffeq_tree_sha256": tree_sha256(scdiffeq),
        "files": rows,
    }
    (docs / "INPUT_MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(docs / "INPUT_MANIFEST.json")


if __name__ == "__main__":
    main()
