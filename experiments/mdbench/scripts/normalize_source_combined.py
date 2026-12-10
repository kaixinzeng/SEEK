"""Normalize the bundled source-level combined table to the SEEK label."""

from pathlib import Path
import pandas as pd


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    path = project / "reproduction" / "source" / "result-fresh" / "combined.csv"
    table = pd.read_csv(path)
    own = table["method"].astype(str).str.lower() == "seek"
    if int(own.sum()) != 315:
        raise ValueError(f"expected 315 SEEK records, found {int(own.sum())}")
    table.loc[own, "method"] = "SEEK"
    table.to_csv(path, index=False)
    print("Normalized 315 source-level records to SEEK.")


if __name__ == "__main__":
    main()
