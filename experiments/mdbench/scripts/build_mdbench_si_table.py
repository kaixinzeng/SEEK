"""Build the 63-system SI table consumed directly by si.tex via csvsimple."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from mdbench_utils import dataset_slug, default_combined_csv, default_registry, load_combined, load_ground_truth


BASELINE_FULL_RECOVERY = {
    "SINDy": {1, 2, 3, 6, 9, 23, 24, 25, 28, 43},
    "ESINDy": {1, 2, 6, 9, 23, 24, 25, 28, 43},
    "PySR": {1, 2, 9, 23, 24, 25, 27, 28, 29, 31, 37, 43, 49, 54},
    "Operon": {1, 9, 23, 50},
    "EQL": set(),
    "ODEFormer": {1, 2, 3, 6, 9, 11, 17},
    "End2end": set(),
    "uDSR": {1, 9, 24},
}

METHODS = ["SINDy", "ESINDy", "PySR", "Operon", "EQL", "ODEFormer", "End2end", "uDSR"]


def metric_cell(row) -> str:
    if row is None or not np.isfinite(row.nmse):
        return "--"
    exponent = int(np.rint(np.log10(max(float(row.nmse), 1e-300))))
    complexity = "--" if not np.isfinite(row.complexity) else str(int(round(float(row.complexity))))
    return rf"$10^{{{exponent}}}\,({complexity})$"


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--combined", type=Path, default=default_combined_csv())
    parser.add_argument("--registry", type=Path, default=default_registry())
    parser.add_argument("--recovery", type=Path, default=project / "results" / "mdbench_recovery_audit.csv")
    parser.add_argument("--original-table", type=Path, default=project / "results" / "mdbench_original_tables.csv")
    parser.add_argument("--output", type=Path, default=project / "results" / "mdbench_full_table.csv")
    args = parser.parse_args()

    combined = load_combined(args.combined)
    combined = combined[combined.snr == "Clean"].copy()
    truth = load_ground_truth(args.registry)
    recovery = pd.read_csv(args.recovery).set_index("id")
    original = pd.read_csv(args.original_table, keep_default_na=False).set_index("ID") if args.original_table.exists() else None
    rows = []
    for idx, item in enumerate(truth, start=1):
        slug = dataset_slug(item["name"])
        out = {"ID": f"I{idx}-D{item['dim']}", "Description": item["eq_description"]}
        for method in METHODS:
            if original is not None:
                original_column = "Endtoend" if method == "End2end" else method
                out[method] = original.loc[f"I{idx}-D{item['dim']}", original_column]
            else:
                subset = combined[(combined.dataset == slug) & (combined.method_label == method)]
                record = None if subset.empty else subset.iloc[0]
                out[method] = r"\checkmark" if idx in BASELINE_FULL_RECOVERY[method] else metric_cell(record)
        seek_row = combined[(combined.dataset == slug) & (combined.method_label == "SEEK")]
        seek_record = None if seek_row.empty else seek_row.iloc[0]
        out["SEEKResult"] = r"\checkmark" if bool(recovery.loc[idx, "full_recovery"]) else metric_cell(seek_record)
        rows.append(out)
    table = pd.DataFrame(rows)
    # TeX control-sequence names cannot contain digits; use a safe CSV header.
    table = table.rename(columns={"End2end": "Endtoend"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, encoding="utf-8")
    print(table.to_string(index=False))
    print("\nFull-recovery counts:")
    for method in METHODS:
        column = "Endtoend" if method == "End2end" else method
        print(f"{method}: {int((table[column] == chr(92) + 'checkmark').sum())}/63")
    print(f"SEEK: {int(recovery.full_recovery.sum())}/63")
    print(args.output)


if __name__ == "__main__":
    main()
