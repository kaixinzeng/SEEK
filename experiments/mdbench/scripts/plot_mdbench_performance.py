"""Call the supplied MDBench plotting code to generate the ODE performance PDF."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import mdbench_visualize_results as supplied


def load_supplied_results(path: Path) -> pd.DataFrame:
    """Apply the preprocessing from the supplied script's original main block."""
    results = pd.read_csv(path)
    results = results[~((results.data_type == "pde") & (results.method == "eql"))]
    results = results.dropna(subset=["nmse", "complexity"])
    if results.duplicated(subset=["method", "dataset", "snr"]).any():
        print("Warning: duplicate rows found; applying the supplied de-duplication step.")
        results = results.drop_duplicates(subset=["method", "dataset", "snr"])
    results["dataset"] = (
        results["dataset"]
        .map(supplied.dataset_name_mapping, na_action="ignore")
        .fillna(results["dataset"])
    )
    return results


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=project / "results" / "mdbench_combined.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project / "figures" / "mdbench_performance.pdf",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    supplied.plot_by_method(load_supplied_results(args.results), args.output.parent, "ode")
    generated = args.output.parent / "ode.pdf"
    if generated.resolve() != args.output.resolve():
        generated.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
