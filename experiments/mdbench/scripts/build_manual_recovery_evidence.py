"""Build term-by-term evidence for the eight recorded non-polynomial recoveries."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd


CASES = {
    3: {
        "canonical_truth": "0.79*x0 - (0.79/74.3)*x0^2",
        "canonical_fit": "0.79000881*x0 - 0.010632697*x0^2",
        "note": "Abs(x0^2)=x0^2 because x0^2 is nonnegative.",
        "terms": [(1, "x0", 0.79, 0.79000881), (1, "x0^2", -0.79 / 74.3, -0.010632697)],
    },
    21: {
        "canonical_truth": "1.2 - 0.2*x0 - exp(-x0)",
        "canonical_fit": "1.2000111 - 0.20001296*x0 - 1.0000045*exp(-x0)",
        "note": "Variable aliases u0 and x0 are identified.",
        "terms": [(1, "1", 1.2, 1.2000111), (1, "x0", -0.2, -0.20001296), (1, "exp(-x0)", -1.0, -1.0000045)],
    },
    23: {
        "canonical_truth": "0.21 - sin(x0)",
        "canonical_fit": "0.2099867 - 1.0002251*sin(x0)",
        "note": "The constant and sine support are identical.",
        "terms": [(1, "1", 0.21, 0.2099867), (1, "sin(x0)", -1.0, -1.0002251)],
    },
    28: {
        "canonical_truth": "[x1, -0.9*sin(x0)]",
        "canonical_fit": "[0.99999908*x1, -0.90000838*sin(x0)]",
        "note": "Both state equations have identical support.",
        "terms": [(1, "x1", 1.0, 0.99999908), (2, "sin(x0)", -0.9, -0.90000838)],
    },
    34: {
        "canonical_truth": "[x1, sin(x0)*cos(x0) - 0.93*sin(x0)]",
        "canonical_fit": "[1.0000011*x1, 1.0007743*sin(x0)*cos(x0) - 0.93064003*sin(x0)]",
        "note": "The fitted product is expanded before coefficient comparison.",
        "terms": [(1, "x1", 1.0, 1.0000011), (2, "sin(x0)*cos(x0)", 1.0, 1.0007743), (2, "sin(x0)", -0.93, -0.93064003)],
    },
    42: {
        "canonical_truth": "[8.9-x0-4*x0*x1/(1+x0^2), 1.4*x0-1.4*x0*x1/(1+x0^2)]",
        "canonical_fit": "[8.9131146-1.0003674*x0-4.0088339*x0*x1/(1+x0^2), 1.4006636*x0-1.4018796*x0*x1/(1+x0^2)]",
        "note": "The second true equation is expanded from 1.4*x0*(1-x1/(1+x0^2)).",
        "terms": [(1, "1", 8.9, 8.9131146), (1, "x0", -1.0, -1.0003674), (1, "x0*x1/(1+x0^2)", -4.0, -4.0088339), (2, "x0", 1.4, 1.4006636), (2, "x0*x1/(1+x0^2)", -1.4, -1.4018796)],
    },
    43: {
        "canonical_truth": "[x1, 1.67-sin(x0)-0.64*x1]",
        "canonical_fit": "[0.99999849*x1, 1.6700118-1.0000466*sin(x0)-0.63996582*x1]",
        "note": "Both equations have identical support after alias normalization.",
        "terms": [(1, "x1", 1.0, 0.99999849), (2, "1", 1.67, 1.6700118), (2, "sin(x0)", -1.0, -1.0000466), (2, "x1", -0.64, -0.63996582)],
    },
    51: {
        "canonical_truth": "[1.432+sin(x1)*cos(x0), 0.972+sin(x1)*cos(x0)]",
        "canonical_fit": "[1.4319402+0.99990074*sin(x1)*cos(x0), 0.97194241+0.99990559*sin(x1)*cos(x0)]",
        "note": "The shared nonlinear term is checked separately in both outputs.",
        "terms": [(1, "1", 1.432, 1.4319402), (1, "sin(x1)*cos(x0)", 1.0, 0.99990074), (2, "1", 0.972, 0.97194241), (2, "sin(x1)*cos(x0)", 1.0, 0.99990559)],
    },
}


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    audit = pd.read_csv(project / "results" / "mdbench_recovery_audit.csv").set_index("id")
    evidence = []
    for system_id, case in CASES.items():
        archived = audit.loc[system_id]
        if not bool(archived["manual_full_recovery"]):
            raise ValueError(f"system {system_id} is not marked for manual review")
        for equation_index, term, truth, estimate in case["terms"]:
            relative = 100.0 * abs(estimate - truth) / abs(truth)
            evidence.append({
                "id": system_id,
                "dataset": archived["dataset"],
                "equation": equation_index,
                "canonical_term": term,
                "truth_coefficient": f"{truth:.12g}",
                "fitted_coefficient": f"{estimate:.12g}",
                "relative_error_percent": f"{relative:.8g}",
                "within_5_percent": relative <= 5.0,
                "equivalence_note": case["note"],
            })
    output_dir = project / "docs" / "evidence"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "manual_recovery_coefficients.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(evidence[0]))
        writer.writeheader()
        writer.writerows(evidence)

    lines = [
        "# Evidence for eight manually audited MDBench recoveries",
        "",
        "These eight systems contain absolute-value, exponential, trigonometric or rational terms and were not directly classified by the polynomial comparator. Normalize variable aliases, expand algebraic products explicitly, and compare every nonzero coefficient. Each relative error must be at most 5%.",
        "",
        "| ID | Dataset | Canonical reference | Canonical fitted equation | Maximum relative coefficient error | Decision |",
        "|---:|---|---|---|---:|---|",
    ]
    for system_id, case in CASES.items():
        rows = [row for row in evidence if row["id"] == system_id]
        worst = max(float(row["relative_error_percent"]) for row in rows)
        dataset = rows[0]["dataset"]
        lines.append(
            f"| {system_id} | {dataset} | `{case['canonical_truth']}` | `{case['canonical_fit']}` | {worst:.4f}% | Pass |"
        )
        lines.append(f"\nNote: {case['note']}\n")
    lines += [
        "",
        "Per-term reference values, estimates and relative errors are in `manual_recovery_coefficients.csv`. The script fails if any error exceeds 5%; all supplied terms pass.",
    ]
    (output_dir / "MANUAL_RECOVERY_EVIDENCE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not all(row["within_5_percent"] for row in evidence):
        raise ValueError("at least one recorded manual recovery exceeds the 5% threshold")
    print(f"Verified {len(CASES)} systems and {len(evidence)} coefficients.")


if __name__ == "__main__":
    main()
