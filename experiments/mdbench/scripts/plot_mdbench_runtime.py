"""Call the supplied MDBench plotting code to generate the ODE runtime PDF."""

from __future__ import annotations

import argparse
from pathlib import Path

from plot_mdbench_performance import load_supplied_results
import mdbench_visualize_results as supplied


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
        default=project / "figures" / "mdbench_runtime.pdf",
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    supplied.plot_ode_training_time(load_supplied_results(args.results), args.output.parent)
    generated = args.output.parent / "ode_train_time.pdf"
    if generated.resolve() != args.output.resolve():
        generated.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
