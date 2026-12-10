"""Extract MDBench Tables A5--A6 from the official arXiv HTML.

This one-time provenance step preserves check marks, failures, and underlined
partial recoveries exactly as published.  The resulting CSV is bundled with the
paper so ordinary rebuilds do not require network access.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup


METHODS = ["SINDy", "ESINDy", "PySR", "Operon", "EQL", "ODEFormer", "Endtoend", "uDSR"]


def latex_cell(cell) -> str:
    text = cell.get_text(" ", strip=True)
    if text == "✓":
        return r"\checkmark"
    if text in {"-", "--", ""}:
        return "--"
    annotation = cell.find("annotation", attrs={"encoding": "application/x-tex"})
    if annotation is None:
        return text
    math = f"${annotation.get_text(strip=True)}$"
    underlined = cell.find(class_=lambda classes: classes and "ltx_underline" in classes)
    return rf"\underline{{{math}}}" if underlined is not None else math


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, default=project / "tmp" / "mdbench_paper.html")
    parser.add_argument("--output", type=Path, default=project / "results" / "mdbench_original_tables.csv")
    args = parser.parse_args()

    soup = BeautifulSoup(args.html.read_text(encoding="utf-8"), "html.parser")
    rows = []
    for table_id in ("A4.T5.1", "A4.T6.1"):
        table = soup.find("table", id=table_id)
        if table is None:
            raise RuntimeError(f"Official table {table_id} was not found")
        for tr in table.find_all("tr")[1:]:
            cells = tr.find_all("td", recursive=False)
            if len(cells) != 9:
                continue
            row = {"ID": cells[0].get_text(strip=True)}
            row.update({method: latex_cell(cell) for method, cell in zip(METHODS, cells[1:])})
            rows.append(row)
    frame = pd.DataFrame(rows).sort_values("ID", key=lambda s: s.str.extract(r"I(\d+)")[0].astype(int))
    if len(frame) != 63:
        raise RuntimeError(f"Expected 63 ODE rows, extracted {len(frame)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, encoding="utf-8")
    print(frame.to_string(index=False))
    print(args.output)


if __name__ == "__main__":
    main()

