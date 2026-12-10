"""Compute manuscript-level MDBench summaries from checked-in records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mdbench_utils import SNR_ORDER, default_combined_csv, load_combined


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--combined", type=Path, default=default_combined_csv())
    parser.add_argument("--recovery", type=Path, default=project / "results" / "mdbench_recovery_audit.csv")
    parser.add_argument("--full-table", type=Path, default=project / "results" / "mdbench_full_table.csv")
    parser.add_argument("--output-dir", type=Path, default=project / "results")
    args = parser.parse_args()

    df = load_combined(args.combined)
    df["nmse"] = pd.to_numeric(df["nmse"], errors="coerce")
    df["complexity"] = pd.to_numeric(df["complexity"], errors="coerce")
    df["train_time"] = pd.to_numeric(df["train_time"], errors="coerce")
    grouped = (
        df.groupby(["snr", "method_label"], as_index=False)
        .agg(
            median_nmse=("nmse", "median"),
            mean_nmse=("nmse", "mean"),
            median_complexity=("complexity", "median"),
            median_train_time_s=("train_time", "median"),
            n=("nmse", "count"),
        )
    )
    grouped["rank_median_nmse"] = grouped.groupby("snr")["median_nmse"].rank(method="min")

    summaries = []
    for snr in SNR_ORDER:
        block = grouped[grouped.snr == snr].sort_values("median_nmse")
        seek = block[block.method_label == "SEEK"].iloc[0]
        better = block[block.median_nmse < seek.median_nmse]
        if int(seek.rank_median_nmse) == 1:
            competitor = block.iloc[1]
            delta = 100.0 * (competitor.median_nmse - seek.median_nmse) / competitor.median_nmse
            comparison = "relative reduction versus second place"
        else:
            competitor = block.iloc[0]
            delta = 100.0 * (seek.median_nmse - competitor.median_nmse) / competitor.median_nmse
            comparison = "relative excess versus best"
        summaries.append(
            {
                "snr": snr,
                "seek_median_nmse": float(seek.median_nmse),
                "seek_rank": int(seek.rank_median_nmse),
                "comparison_method": str(competitor.method_label),
                "comparison_median_nmse": float(competitor.median_nmse),
                "comparison_type": comparison,
                "relative_percent": float(delta),
                "n_methods_better": int(len(better)),
            }
        )

    recovery = pd.read_csv(args.recovery)
    x = int(recovery.full_recovery.sum())
    full_table = pd.read_csv(args.full_table, keep_default_na=False)
    y = int((full_table["PySR"] == r"\checkmark").sum())
    summary = {
        "n_systems": 63,
        "seek_full_recovery": x,
        "best_baseline": "PySR",
        "best_baseline_full_recovery": y,
        "absolute_recovery_gain": x - y,
        "relative_recovery_gain_percent": 100.0 * (x - y) / y,
        "recovery_ratio": x / y,
        "snr_summaries": summaries,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped.to_csv(args.output_dir / "mdbench_summary_by_snr.csv", index=False)
    with open(args.output_dir / "mdbench_summary.json", "w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

