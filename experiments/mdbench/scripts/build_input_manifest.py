"""Describe all 315 archived MDBench inputs and the fixed SEEK configuration."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    source = project / "reproduction" / "source"
    rows = []
    for path in sorted((source / "data" / "ode").rglob("*.npz")):
        stem = path.stem
        if "_snr_" in stem:
            dataset, snr = stem.rsplit("_snr_", 1)
        else:
            dataset, snr = stem, "Clean"
        with np.load(path, allow_pickle=False) as data:
            t = np.asarray(data["t"])
            u = np.asarray(data["u"])
            du = np.asarray(data["du"])
        n_time = int(t.size)
        n_train = int(0.8 * n_time)
        n_test = int(0.2 * n_time)
        rows.append({
            "dataset": dataset,
            "snr": snr,
            "path": path.relative_to(project).as_posix(),
            "sha256": sha256(path),
            "n_time": n_time,
            "n_state": int(u.shape[-1]),
            "t_start": float(t[0]),
            "t_end": float(t[-1]),
            "dt": float(np.median(np.diff(t))),
            "u_shape": "x".join(map(str, u.shape)),
            "du_shape": "x".join(map(str, du.shape)),
            "train_indices": f"0:{n_train}",
            "test_indices": f"{n_time - n_test}:{n_time}",
            "state_order": ";".join(f"u{i}" for i in range(u.shape[-1])),
        })
    if len(rows) != 315:
        raise ValueError(f"expected 315 NPZ files, found {len(rows)}")
    output = project / "configs" / "mdbench_tasks.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "task_count": len(rows),
        "system_count": len({row["dataset"] for row in rows}),
        "conditions": {condition: sum(row["snr"] == condition for row in rows) for condition in ("Clean", "40", "30", "20", "10")},
        "seek_engine_sha256": sha256(source / "seek_engine.py"),
        "seek_adapter_sha256": sha256(source / "mdbench" / "algorithms" / "ode" / "seek" / "regressor.py"),
        "combined_results_sha256": sha256(project / "results" / "mdbench_combined.csv"),
        "archived_source_combined_sha256": sha256(source / "result-fresh" / "combined.csv"),
        "task_manifest": "configs/mdbench_tasks.csv",
    }
    (project / "configs" / "INPUT_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
