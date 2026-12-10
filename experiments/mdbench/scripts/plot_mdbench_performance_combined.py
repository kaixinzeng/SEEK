"""Rebuild manuscript Figure 4: recovery, field error and parameter estimates.

Reproduce mdbench_performance_SEEK_combined from the archived MDBench CSV
and equation registry. No models are fitted. See ../../../docs/experiments/mdbench.md for usage.
Paths default to this MDBench directory, independently of the working directory.
"""
from __future__ import annotations

import argparse
import ast
import colorsys
import csv
import hashlib
import json
import math
import platform
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogFormatterMathtext
import numpy as np
import sympy as sp

MDBENCH_DIR = Path(__file__).resolve().parents[1]
X, Y = sp.symbols("x y")
METHODS = ["SEEK", "SINDy", "ESINDy", "PySR", "Operon", "EQL", "uDSR", "ODEFormer", "End2end"]
METHOD_CODES = {"SEEK": "SEEK", "sindy": "SINDy", "esindy": "ESINDy", "pysr": "PySR", "operon": "Operon", "eql": "EQL", "dso": "uDSR", "odeformer": "ODEFormer", "e2e": "End2end"}
COLORS = {"SEEK": "#4FA8D5", "SINDy": "#D8A0A7", "ESINDy": "#9877B5", "PySR": "#F4B36B", "Operon": "#809B5C", "EQL": "#4AB4B2", "uDSR": "#BDA55D", "ODEFormer": "#687BC0", "End2end": "#A58D7F"}
RESERVED_COLORS = {"PSE": "#D06569"}
PERFORMANCE_METHOD_ORDER = ['SINDy', 'ESINDy', 'PySR', 'Operon', 'EQL', 'uDSR', 'ODEFormer', 'End2end', 'SEEK']
SNR_COLORS = {'Clean': '#2C6DA1', '40': '#4FA8D5', '30': '#7EBEDD', '20': '#AED5E8', '10': '#D4E8F2'}
SYSTEMS = ["autocatalysis", "language-death-model", "sir-infection", "glycolytic-oscillator"]
PARAMS = {
    "autocatalysis": [("k_e", r"$k_e$", "Effective autocatalytic rate", 0), ("k_minus1", r"$k_{-1}$", "Quadratic inhibition coefficient", 1)],
    "language-death-model": [("c_0", r"$c_0$", "Inflow switching rate", 0), ("c_1", r"$c_1$", "Outflow switching rate", 1)],
    "sir-infection": [("k", r"$k$", "Effective contact coefficient", 0), ("gamma", r"$\gamma$", "Recovery rate", 1)],
    "glycolytic-oscillator": [("a", r"$a$", "Kinetic coefficient", 0), ("b", r"$b$", "Constant influx coefficient", 1)],
}
PARAMETER_DISPLAY_NAMES = {
    'k_e': 'Effective autocatalytic rate',
    'k_minus1': 'Quadratic inhibition rate',
    'c_0': 'Inflow rate',
    'c_1': 'Outflow rate',
    'k': 'Effective contact rate',
    'gamma': 'Recovery rate',
    'a': 'Coupling strength',
    'b': 'Substrate influx rate',
}
NAMES = ["Autocatalysis", "Language death", "SIR infection", "Glycolytic oscillator"]
# Match the manuscript's 31-pica text block, with a restrained figure hierarchy.
# Labels are deliberately smaller than the caption to keep the dense figure balanced.
MANUSCRIPT_WIDTH_IN = 31 * 12 / 72.27
NR = "Target structure not recovered"


def load_archive(path):
    """Validate the archived ODE records before computing either figure block."""
    required = {"dataset", "method", "snr", "data_type", "equation", "nmse", "complexity"}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing archive columns: {sorted(missing)}")
        rows = [row for row in reader if row["data_type"] == "ode"]
    for row in rows:
        if row["method"] == "seek":
            row["method"] = "SEEK"
    seen = set()
    for row in rows:
        key = (row["dataset"], row["method"], row["snr"])
        if key in seen:
            raise ValueError(f"Duplicate system-method-condition record: {key}")
        seen.add(key)
        if row["method"] not in METHOD_CODES:
            raise ValueError(f"Unknown archived method: {row['method']}")
    expected = {(dataset, code, "Clean") for dataset in SYSTEMS for code in METHOD_CODES}
    if expected - seen:
        raise ValueError(f"Missing clean parameter records: {sorted(expected - seen)}")
    return rows


def registry(path):
    """Read literal benchmark definitions without executing the registry module."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "equations" for t in n.targets))
    items = []
    for item in node.elts:
        name = next(ast.literal_eval(v) for k, v in zip(item.keys, item.values) if ast.literal_eval(k) == "name")
        if name.lower().replace(" ", "-") in SYSTEMS:
            items.append(ast.literal_eval(item))
    ground = {r["name"].lower().replace(" ", "-"): r for r in items}
    if len(items) != len(SYSTEMS) or set(ground) != set(SYSTEMS):
        raise ValueError("The registry must contain each of the four target systems once.")
    return ground


def parse_equations(text):
    local = {"u0": X, "u1": Y, "x_0": X, "x_1": Y, "x0": X, "x1": Y,
             "sin": sp.sin, "cos": sp.cos, "exp": sp.exp, "log": sp.log,
             "sqrt": sp.sqrt, "Abs": sp.Abs, "abs": sp.Abs}
    equations = [sp.sympify(p.split("=", 1)[-1].strip().replace("^", "**"), locals=local, rational=True) for p in text.split("|")]
    if any(not e.free_symbols <= {X, Y} for e in equations):
        raise ValueError(f"Unexpected state variable in archived equation: {text}")
    return equations


def reference_equations(record):
    local = {"x_0": X, "x_1": Y}
    local.update({f"c_{i}": sp.Rational(str(v)) for i, v in enumerate(record["consts"][0])})
    return [sp.sympify(p.replace("^", "**"), locals=local, rational=True) for p in record["eq"].split("|")]


def support_matches(equation, reference, dim):
    try:
        variables = (X,) if dim == 1 else (X, Y)
        return set(sp.Poly(equation, *variables).monoms()) == set(sp.Poly(reference, *variables).monoms())
    except sp.PolynomialError:
        return False


def extract_coefficient(equation, powers, dim):
    """Read explicit monomials after exact expansion; do not approximate functions."""
    polynomial, _ = explicit_polynomial_part(equation, dim)
    selected = polynomial.coeff_monomial(powers)
    selected = sp.simplify(selected)
    if selected == 0:
        return None, "No nonzero explicit target monomial after exact algebraic expansion; nonlinear functions are not approximated."
    if selected.free_symbols or selected.is_finite is not True:
        return None, "Target coefficient is not a finite constant."
    return selected, "Coefficient of an explicit polynomial target term after exact algebraic expansion; non-polynomial residuals are retained separately, not approximated."


def explicit_polynomial_part(equation, dim):
    """Partition expanded additive terms, with transcendental/rational terms opaque.

    This is the explicit polynomial component of the archived expression, not
    a Taylor polynomial or fitted projection. No polynomial division is applied
    to non-polynomial rational terms. Its coefficients are diagnostics of target
    terms, not a claim that residual terms have no physical effect.
    """
    variables = (X,) if dim == 1 else (X, Y)
    polynomial_terms, residual_terms = [], []
    for term in sp.Add.make_args(sp.expand(equation)):
        if term.is_polynomial(*variables):
            polynomial_terms.append(term)
        else:
            residual_terms.append(term)
    return sp.Poly(sp.Add(*polynomial_terms), *variables), sp.Add(*residual_terms)


def coefficient_specs(dataset, param):
    return {
        ("autocatalysis", "k_e"): [(0, (1,), 1, "x")],
        ("autocatalysis", "k_minus1"): [(0, (2,), -1, "-x^2")],
        ("sir-infection", "k"): [(0, (1, 1), -1, "-S*I"), (1, (1, 1), 1, "S*I")],
        ("sir-infection", "gamma"): [(1, (0, 1), -1, "-I")],
        ("glycolytic-oscillator", "a"): [(0, (0, 1), 1, "y"), (1, (1, 0), -1, "-x")],
        ("glycolytic-oscillator", "b"): [(1, (0, 0), 1, "1")],
    }.get((dataset, param), [])


def calculate(source_rows, ground, source_label):
    selected = {(r["dataset"], METHOD_CODES[r["method"]]): r for r in source_rows if r["snr"] == "Clean" and r["dataset"] in SYSTEMS}
    assert len(selected) == 36
    results, models = [], []
    for dataset in SYSTEMS:
        gt_record = ground[dataset]
        dim = gt_record["dim"]
        truth_equations = reference_equations(gt_record)
        for method in METHODS:
            raw = selected[(dataset, method)]
            equations = parse_equations(raw["equation"])
            if len(equations) != dim:
                raise ValueError(f"Wrong equation count for {dataset}, {method}: expected {dim}")
            supports = [support_matches(e, g, dim) for e, g in zip(equations, truth_equations)]
            decompositions = [explicit_polynomial_part(e, dim) for e in equations]
            models.append({"dataset": dataset, "method": method, "snr": "Clean", "archived_equation": raw["equation"], "normalized_equations": [str(e) for e in equations], "explicit_polynomial_parts": [str(p.as_expr()) for p, _ in decompositions], "nonpolynomial_residuals": [str(r) for _, r in decompositions], "reference_equations": [str(e) for e in truth_equations], "equation_support_matches": supports})
            for param, label, description, const_index in PARAMS[dataset]:
                true = sp.Rational(str(gt_record["consts"][0][const_index]))
                if dataset == "language-death-model":
                    try:
                        poly, residual = explicit_polynomial_part(equations[0], dim)
                        intercept = poly.coeff_monomial(1)
                        slope = poly.coeff_monomial(X)
                        if not intercept or not slope:
                            estimate, reason = None, "The affine switching-rate component is missing."
                        else:
                            estimate = intercept if param == "c_0" else -slope - intercept
                            reason = "Explicit affine component A+B*x gives c_0=A and c_1=-B-A. Additional polynomial and non-polynomial terms are not approximated and do not count as full equation recovery."
                        if estimate == 0:
                            estimate, reason = None, "The corresponding switching-rate coefficient is zero/absent."
                    except sp.PolynomialError:
                        estimate, reason = None, "The expression is non-polynomial in x, so the affine switching-rate decomposition is not identifiable without approximation."
                    extracted = [(0, "A" if param == "c_0" else "-B-A", estimate, reason)]
                else:
                    extracted = []
                    for eq, powers, sign, term in coefficient_specs(dataset, param):
                        value, reason = extract_coefficient(equations[eq], powers, dim)
                        extracted.append((eq, term, None if value is None else sign * value, reason))
                for eq, term, value, reason in extracted:
                    error = None if value is None else abs(value - true) / abs(true) * 100
                    results.append({"dataset": dataset, "parameter": param, "description": description, "method": method, "condition": "Clean", "equation_index": eq + 1, "target_term_or_mapping": term, "true_value": float(true), "estimate": None if value is None else float(value), "relative_error_percent": None if error is None else float(error), "status": NR if value is None else "Target parameter extractable", "equation_support_matches": supports[eq], "full_system_support_matches": all(supports), "sign_matches_reference": None if value is None else bool(sp.sign(value) == sp.sign(true)), "extraction_reason": reason, "estimate_exact": None if value is None else str(value), "relative_error_percent_exact": None if error is None else str(error), "archived_equation": raw["equation"], "reference_equation": gt_record["eq"], "source_csv": source_label})
    assert len(results) == 90
    assert len({(r['dataset'], r['parameter'], r['method']) for r in results}) == 72
    assert all(r["estimate"] is not None for r in results if r["method"] == "SEEK")
    assert all(r["relative_error_percent"] is None for r in results if r["status"] == NR)
    return results, models


def average_shared_parameters(occurrences):
    """Average signed estimates before taking an absolute relative error."""
    results = []
    for dataset in SYSTEMS:
        for param, _, description, _ in PARAMS[dataset]:
            for method in METHODS:
                group = sorted([r for r in occurrences if (r['dataset'], r['parameter'], r['method']) == (dataset, param, method)], key=lambda r: r['equation_index'])
                expected = 2 if param in ('k', 'a') else 1
                assert len(group) == expected
                available = [sp.Rational(r['estimate_exact']) for r in group if r['estimate'] is not None]
                truth = sp.Rational(str(group[0]['true_value']))
                estimate = sum(available, sp.S(0)) / expected if len(available) == expected else None
                error = None if estimate is None else 100 * abs(estimate - truth) / abs(truth)
                results.append({
                    'dataset': dataset, 'parameter': param, 'description': description,
                    'method': method, 'condition': 'Clean', 'true_value': float(truth),
                    'estimate': None if estimate is None else float(estimate),
                    'relative_error_percent': None if error is None else float(error),
                    'status': NR if estimate is None else 'Target parameter extractable',
                    'aggregation': 'arithmetic mean of signed equation coefficients' if expected == 2 else 'single equation coefficient',
                    'expected_occurrences': expected, 'available_occurrences': len(available),
                    'equation_indices': '|'.join(str(r['equation_index']) for r in group),
                    'component_estimates': '|'.join(NR if r['estimate'] is None else str(r['estimate']) for r in group),
                    'estimate_exact': None if estimate is None else str(estimate),
                    'relative_error_percent_exact': None if error is None else str(error),
                    'full_system_support_matches': all(r['full_system_support_matches'] for r in group),
                    'archived_equation': group[0]['archived_equation'],
                    'source_csv': group[0]['source_csv'],
                })
    assert len(results) == 72
    return results


def save_data(results, occurrences, models, sources, runtime, audit_dir, figure_dir):
    with (audit_dir / 'parameter_coefficient_occurrences.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(occurrences[0]))
        writer.writeheader(); writer.writerows(occurrences)
    with (audit_dir / "parameter_estimates_and_errors.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    keys = [(d, p[0]) for d in SYSTEMS for p in PARAMS[d]]
    headers = [f"{p}_error_percent" for _, p in keys]
    table = []
    for method in METHODS:
        row = {"method": method}
        for (dataset, param), col in zip(keys, headers):
            record = next(r for r in results if (r["dataset"], r["parameter"], r["method"]) == (dataset, param, method))
            row[col] = NR if record["estimate"] is None else record["relative_error_percent"]
        table.append(row)
    with (audit_dir / "relative_error_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["method"] + headers)
        writer.writeheader(); writer.writerows(table)
    audit = {"sources": sources, "runtime": runtime, "method_colors": COLORS, "reserved_colors": RESERVED_COLORS, "models": models, "coefficient_occurrences": occurrences, "results": results}
    (audit_dir / "extraction_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    text = '''MDBench clean physical-parameter comparison

Data and conditions
By default, estimates are read from results/mdbench_combined.csv,
filtered to snr=Clean and the four selected systems. SEEK is the method identifier throughout the supplied archive.
The source and derived method labels both use SEEK.
Truth is obtained from eq and consts in scripts/strogatz_ode.py. Actual inputs,
SHA-256 checksums and runtime versions are recorded in extraction_audit.json.
There is one archived system-condition result per method, not repeated runs.

References
Autocatalysis: dx/dt = k_e*x - k_minus1*x^2; k_e=2.1, k_minus1=0.5.
Language: dx/dt = c_0 - (c_0+c_1)*x; c_0=0.32, c_1=0.28.
SIR: dS/dt = -k*S*I, dI/dt = k*S*I-gamma*I; k=0.4, gamma=0.314.
Glycolytic: dx/dt=-x+a*y+x^2*y, dy/dt=b-a*x-x^2*y; a=2.4, b=0.07.
The glycolytic reference is used exactly as archived, including -a*x in eq. 2.
Physical meanings follow the equations; the SIR and language const_description
strings contain reversed parameter descriptions. No units are invented.

Extraction protocol
Variable aliases u0/x_0/x0 and u1/x_1/x1 are normalized. Decimal strings are
parsed as exact rationals before algebra and relative-error computation.
Relative error (%) = 100*abs(estimate-truth)/abs(truth).
Compare a target coefficient even when other terms are missing or spurious.
Expand products and collect explicit polynomial monomials algebraically.
Separate non-polynomial additive terms as a recorded residual. Do not expand
nonlinear functions in a series and do not divide non-polynomial rational terms
into a polynomial quotient. This reads the explicit polynomial component of the
archived expression; it is not a local or fitted approximation of the model.
For language, derive c_0=A and c_1=-B-A from the explicit affine component A+B*x.
For example, -2.42*x+sin(x)+0.159 has explicit coefficients -2.42 and 0.159,
while sin(x) alone has no explicit linear or constant coefficient. The residual
is retained in the audit and can affect the dynamics; a small explicit-target
coefficient error does not prove physical parameter identifiability of the full
model. Non-polynomial terms and missing/spurious polynomial terms are not fitted
away. No Taylor expansion, local linearization, projection or refitting is used.
Absent target terms are NR, not zero estimates or 100% error. Negative extracted
coefficients remain in the comparison, with their signs recorded in the table.

Shared parameters
k and a appear in both equations. Use the arithmetic mean of their two signed
coefficient estimates as the parameter estimate, then calculate its relative
error. Do not average absolute errors. Both occurrences must be extractable;
if either is missing, report NR for the combined parameter, never substitute 0
or average only the available occurrence. The comparison has 72 method-parameter
records. The 90 original coefficient occurrences are retained separately for audit.
For k these are the S and I state equations; for a these are the x and y state
equations. Each method has one bar per physical parameter.
The two quantities of each system form one labeled panel, with two stacked axes.
The standalone figure uses panels a-d; the combined Figure 4 uses panels d-g.
Each system's two quantity plots share the method labels along the bottom.
Figure width matches the manuscript's 31-pica text block. Use width=\\linewidth
in LaTeX. Use a restrained hierarchy of 6.2-7 pt headings and axis titles,
5.4 pt parameter-axis ticks, 4.8 pt method labels and 4.5 pt numerical annotations.
Values read vertically and NR horizontally; method labels are inclined. The
upper and lower groups are separated by a clear band of whitespace. Figure text is intentionally
smaller than the caption, with proportions matched to the manuscript.

Interpretation
NR means Target structure not recovered (target structure not recovered): there is no explicit
target coefficient occurrence under this extraction protocol. NR is placed just
above the x axis at the corresponding empty bar slot and is not assigned an error.
Its vertical placement is only a layout choice. Extracted parameters do not establish full
equation recovery. equation_support_matches and full_system_support_matches
in the data describe exact functional support only, not coefficient accuracy.
No uncertainty bars are inferred from these single archived outcomes.

Complete recovery panel
Figure 4a reads the clean recovery table passed by --recovery-table. Baseline
decisions retain the original MDBench Tables A5/A6 provenance; SEEK decisions
come from the supplied equation recovery audit. Columns are sorted by state
dimension and system ID, with one column for each of the 63 systems. Method
colors match the parameter panels. The per-system binary matrix, method totals
and input hashes are exported separately. No recovery decision is inferred from
the NMSE boxplots and no baseline is retrained.

Performance panels b-c
Replot the archived derivative-NMSE and expression-complexity distributions
in the supplied mdbench_performance.pdf vertical layout: methods on the horizontal
axis, five boxes per method, NMSE on the left and complexity on the right.
Preserve the supplied method order, with SEEK last. Upper-panel colors continue to encode SNR, using a sequential blue palette
coordinated with the SEEK blue below. The lower colors continue to encode methods.
Use Clean, 40, 30, 20 and 10 dB. Match the supplied performance figure by using
records with both finite NMSE and finite complexity in both panels. Counts of
individually finite values and records retained for plotting are exported separately.
Box quartiles and 1.5-IQR whiskers are computed on the raw metric values, as in
the original; the display axes are logarithmic. All outliers are displayed.
There are no duplicate method-dataset-condition records or nonpositive finite
metrics in the archived CSV. Counts and box statistics are exported for audit. The new upper-panel reference
is SEEK_MDBench_HSPC_tex_package_final_20261104/figures/mdbench_performance.pdf;
only its layout and style are needed, so rebuilding does not require that PDF.

Colors
SEEK, SINDy, PySR and EQL retain the canonical-system manuscript colors,
with color constants included directly in this script. Additional MDBench baselines
receive distinct supplementary colors. PSE retains its reserved #D06569 color,
but is not included because it is not in the current MDBench comparison.

Files
mdbench_physical_parameter_errors_clean.pdf: vector figure for manuscript use.
mdbench_physical_parameter_errors_clean.png: high-resolution figure.
mdbench_physical_parameter_errors_clean.svg: editable vector figure.
relative_error_comparison.csv: compact method-by-coefficient comparison.
complete_recovery_matrix.csv: 63 system rows and nine method recovery flags.
complete_recovery_counts.csv: method totals with literature/audit source labels.
figure4_audit.json: panel mapping, recovery totals and input/script hashes.
parameter_estimates_and_errors.csv: estimates, truth, errors and source evidence.
parameter_coefficient_occurrences.csv: the 90 original equation-specific coefficients.
extraction_audit.json: original equations, full extraction records and source hashes.
figure_caption.tex: suggested English caption and exact extraction caveat.
mdbench_performance_SEEK_combined.pdf/png/svg: performance panels above parameter errors.
performance_box_statistics.csv: metric-specific finite counts, quartiles and whiskers.
combined_figure_caption.tex: caption for the complete figure.
scripts/plot_mdbench_performance_combined.py: analysis and figure source.
'''
    (audit_dir / "calculation_notes.txt").write_text(text, encoding="utf-8")
    caption = r'''\caption{Physical-parameter coefficient errors on four MDBench systems under clean observations.
Relative errors are $100|\hat\theta-\theta|/|\theta|$, using the archived discovered equations and the generating constants supplied with MDBench.
Panels a--d show autocatalysis, language death, SIR infection and a glycolytic oscillator, respectively; each system panel contains two stacked quantity comparisons for SEEK and the eight MDBench baselines.
Each quantity heading gives the physical-quantity name, symbol and generating reference value supplied with MDBench.
For $k$ and $a$, the arithmetic mean of the two signed equation-specific coefficients is used as the estimate before computing the relative error; absolute errors are not averaged.
Both occurrences must be extractable; otherwise the parameter is marked NR.
Each quantity is represented by one coefficient estimate per method.
NR denotes an absent explicit target coefficient after exact algebraic expansion, and is placed just above the horizontal axis in the corresponding empty bar position without an assigned numerical error.
Coefficients of explicit polynomial target terms are retained even if other terms are missing or spurious; non-polynomial residual terms are recorded separately without approximation.
Thus a finite coefficient error does not imply recovery of the complete governing equation or physical identifiability of its parameters.
No Taylor approximation, projection or refitting is used.}
'''
    (figure_dir / "figure_caption.tex").write_text(caption, encoding="utf-8")
    return table


def format_value(v):
    if v >= 100: return f"{v:.0f}"
    if v >= 10: return f"{v:.1f}"
    if v >= .01: return f"{v:.3g}"
    return f"{v:.1e}".replace("e-0", "e-").replace("e+0", "e+")


def configure_plot(font_family):
    plt.rcParams.update({"font.family": font_family, "font.size": 6.5, "axes.linewidth": .5,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "mathtext.fontset": "stix", "savefig.facecolor": "white",
                         "axes.grid": False, "svg.hashsalt": "mdbench-seek-combined"})


def draw_parameter_axes(axes, results, ground, panel_offset=0):
    for col, dataset in enumerate(SYSTEMS):
        for row, (param, label, description, const_index) in enumerate(PARAMS[dataset]):
            ax = axes[row, col]
            records = [r for r in results if r["dataset"] == dataset and r["parameter"] == param]
            truth = ground[dataset]["consts"][0][const_index]
            vals = [r["relative_error_percent"] for r in records if r["relative_error_percent"] is not None]
            low_exp = math.floor(math.log10(min(v for v in vals if v > 0))) - 1
            low = 10. ** low_exp
            max_log = math.log10(max(vals))
            high = 10. ** (max_log + max(.8, .42 * (max_log - low_exp)))
            ax.set_yscale("log")
            ax.set_ylim(low, high)
            ax.set_xlim(-.62, 8.62)
            tick_exponents = np.unique(np.rint(np.linspace(low_exp, math.ceil(max_log), 3)).astype(int))
            ax.set_yticks(10. ** tick_exponents)
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.minorticks_off()
            ax.grid(False)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("black")
            ax.tick_params(axis="y", length=1.8, pad=2, labelsize=5.4)
            ax.tick_params(axis="x", length=0, pad=3)
            value_labels = []
            for index, method in enumerate(METHODS):
                record = next(r for r in records if r["method"] == method)
                err = record["relative_error_percent"]
                if err is None:
                    ax.text(index, .025, "NR", transform=ax.get_xaxis_transform(),
                            ha="center", va="bottom", fontsize=4.2,
                            color="#30343A", clip_on=False)
                else:
                    ax.bar(index, err-low, bottom=low, width=.62, color=COLORS[method],
                           edgecolor=COLORS[method], linewidth=.45, zorder=3)
                    value_labels.append(ax.annotate(format_value(err), (index, err),
                                xytext=(0, 1.8), textcoords="offset points",
                                ha="center", va="bottom", fontsize=4.5, rotation=90,
                                color="#353A40", zorder=5))
            ax._parameter_value_labels = value_labels
            ax.set_xticks(range(len(METHODS)), METHODS, rotation=58, ha="right", fontsize=4.8)
            ax.tick_params(axis='x', labelbottom=(row == 1))
            reference_label = f"${label.strip('$')} = {truth:g}$"
            ax.set_title(f"{PARAMETER_DISPLAY_NAMES[param]}\n{reference_label}", fontsize=6.2, pad=4, linespacing=1.1)
            if row == 0:
                ax.text(-.16, 1.56, chr(97 + panel_offset + col), transform=ax.transAxes,
                        fontweight="bold", fontsize=8, ha="left", va="center")
                ax.text(.5, 1.56, NAMES[col], transform=ax.transAxes, ha="center", va="center", fontsize=7, fontweight="normal")
            if col == 0: ax.set_ylabel("Relative error (%)", fontsize=6.2, labelpad=3)

    # Keep numerical labels within the plot width and separate any intersections.
    # This only adjusts text offsets; values, bars and logarithmic scales are unchanged.
    figure = axes[0, 0].figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    pad = .6 * figure.dpi / 72
    for ax in axes.flat:
        placed = []
        for label in ax._parameter_value_labels:
            box = label.get_window_extent(renderer)
            shift = max(0, ax.bbox.x0 + pad - box.x0) - max(0, box.x1 - ax.bbox.x1 + pad)
            if shift:
                dx, dy = label.get_position()
                label.set_position((dx + shift * 72 / figure.dpi, dy))
            for _ in range(12):
                box = label.get_window_extent(renderer).padded(pad)
                if not any(box.overlaps(previous) for previous in placed):
                    break
                dx, dy = label.get_position()
                label.set_position((dx, dy + 1.5))
            placed.append(label.get_window_extent(renderer).padded(pad))


def make_system_panels(fig, *, left, right, bottom, top):
    """One outer panel per system, with two independently scaled quantity axes."""
    systems = fig.add_gridspec(1, 4, left=left, right=right, bottom=bottom,
                              top=top, wspace=.26)
    axes = np.empty((2, 4), dtype=object)
    for col in range(4):
        quantities = systems[0, col].subgridspec(2, 1, hspace=.64)
        for row in range(2):
            axes[row, col] = fig.add_subplot(quantities[row, 0])
    return axes


def save_figure(fig, name, figure_dir):
    stem = figure_dir / name
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(stem.with_suffix(".png"), dpi=250)
    plt.close(fig)


def plot(results, ground, figure_dir):
    fig = plt.figure(figsize=(MANUSCRIPT_WIDTH_IN, 2.78))
    axes = make_system_panels(fig, left=.085, right=.99, bottom=.167, top=.806)
    draw_parameter_axes(axes, results, ground)
    save_figure(fig, "mdbench_physical_parameter_errors_clean", figure_dir)


def performance_groups(raw):
    """Match the supplied vertical performance plot's paired-record filtering."""
    from matplotlib.cbook import boxplot_stats
    snrs = ['Clean', '40', '30', '20', '10']
    groups, summary = {}, []
    for metric in ['nmse', 'complexity']:
        for snr in snrs:
            for method in METHODS:
                records = [r for r in raw if r['snr'] == snr and METHOD_CODES[r['method']] == method]
                numbers = []
                n_metric_finite = 0
                for row in records:
                    try:
                        value = float(row[metric])
                    except (ValueError, TypeError):
                        continue
                    if math.isfinite(value):
                        n_metric_finite += 1
                        if value <= 0:
                            raise ValueError(f"Logarithmic {metric} axis requires positive values: {row['dataset']}, {method}, {snr}")
                        try:
                            both_finite = all(math.isfinite(float(row[key])) for key in ('nmse', 'complexity'))
                        except (ValueError, TypeError):
                            both_finite = False
                        if not both_finite:
                            continue
                        numbers.append(value)
                if not numbers:
                    raise ValueError(f"No finite {metric} records for {method}, {snr}")
                stats = boxplot_stats(numbers, whis=1.5)[0]
                groups[(metric, snr, method)] = stats
                summary.append({'metric': metric, 'snr': snr, 'method': method,
                    'n_archived': len(records), 'n_finite': n_metric_finite,
                    'n_nonfinite': len(records)-n_metric_finite,
                    'n_plotted': len(numbers), 'n_excluded_missing_pair': n_metric_finite-len(numbers),
                    'q1': stats['q1'], 'median': stats['med'], 'q3': stats['q3'],
                    'whisker_low': stats['whislo'], 'whisker_high': stats['whishi'],
                    'n_outliers': len(stats['fliers']),
                    'minimum': min(numbers), 'maximum': max(numbers)})
    if any(r['n_plotted'] != 63 for r in summary if r['method'] == 'SEEK'):
        raise ValueError("The manuscript figure expects 63 finite SEEK records per metric and noise level.")
    return groups, summary


def draw_performance_axes(axes, groups, summary, panel_offset=0):
    """Supplied mdbench_performance.pdf layout, with manuscript-sized typography."""
    snrs = ['Clean', '40', '30', '20', '10']
    offsets = np.linspace(-.32, .32, len(snrs))
    for panel, (ax, metric, label) in enumerate(zip(axes, ['nmse', 'complexity'], ['Vector-field NMSE', 'Expression complexity'])):
        for method_index, method in enumerate(PERFORMANCE_METHOD_ORDER):
            for noise_index, snr in enumerate(snrs):
                ax.bxp([groups[(metric, snr, method)]], positions=[method_index+offsets[noise_index]],
                    widths=.1344, vert=True, patch_artist=True,
                    manage_ticks=False, showfliers=True,
                    boxprops={'facecolor': performance_color(snr), 'edgecolor': '#3F3F3F', 'linewidth': .32},
                    medianprops={'color': '#3F3F3F', 'linewidth': .32},
                    whiskerprops={'color': '#3F3F3F', 'linewidth': .32},
                    capprops={'color': '#3F3F3F', 'linewidth': .32},
                    flierprops={'marker': 'o', 'markersize': .75, 'markerfacecolor': '#3F3F3F',
                                'markeredgecolor': '#3F3F3F', 'markeredgewidth': .25})
        values = [r for r in summary if r['metric'] == metric]
        min_value = min(r['minimum'] for r in values)
        max_value = max(r['maximum'] for r in values)
        ax.set_yscale('log')
        padding = .05 * (math.log10(max_value)-math.log10(min_value))
        ax.set_ylim(10**(math.log10(min_value)-padding), 10**(math.log10(max_value)+padding))
        ax.set_xlim(-.5, len(PERFORMANCE_METHOD_ORDER)-.5)
        ax.set_xticks(range(len(PERFORMANCE_METHOD_ORDER)), PERFORMANCE_METHOD_ORDER,
                      rotation=28, ha='right', fontsize=4.8)
        ax.set_xlabel('Method', fontsize=6.2, labelpad=3, color='#30343A')
        ax.set_ylabel(label, fontsize=6.2, labelpad=3, color='#30343A')
        ax.set_yticks([10.**e for e in [-9, -4, 1, 6, 11, 16]] if metric == 'nmse' else [1, 10, 100, 1000])
        ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
        ax.minorticks_off()
        ax.tick_params(axis='y', labelsize=5.4, length=0, pad=3, colors='#30343A')
        ax.tick_params(axis='x', labelsize=4.8, length=0, pad=3, colors='#30343A')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#DDE1E6', linewidth=.3)
        ax.grid(axis='x', visible=False)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('#AAB0B6')
            spine.set_linewidth(.32)
        ax.text(-.09, 1.065, chr(97+panel_offset+panel), transform=ax.transAxes, fontsize=8, fontweight='bold')


def performance_color(snr):
    # Seaborn's default 0.75 saturation in the supplied performance PDF.
    h, lightness, saturation = colorsys.rgb_to_hls(*matplotlib.colors.to_rgb(SNR_COLORS[snr]))
    return colorsys.hls_to_rgb(h, lightness, .75*saturation)


def load_recovery_table(path):
    """Read the published clean recovery decisions, preserving their sources.

    Baseline decisions come from the original MDBench Tables A5/A6; SEEK decisions
    come from the equation recovery audit. They are separate from the run records
    used for the NMSE, complexity and parameter panels.
    """
    columns = {method: {'SEEK': 'SEEKResult', 'End2end': 'Endtoend'}.get(method, method)
               for method in METHODS}
    with path.open(newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        missing = {'ID', *columns.values()} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing recovery table columns: {sorted(missing)}')
        rows = list(reader)
    parsed = []
    for row in rows:
        match = re.fullmatch(r'I(\d+)-D([1-4])', row['ID'])
        if match is None:
            raise ValueError(f"Invalid recovery system ID: {row['ID']!r}")
        parsed.append((int(match[1]), int(match[2]), row))
    if len(parsed) != 63 or sorted(item[0] for item in parsed) != list(range(1, 64)):
        raise ValueError('Recovery table must contain systems 1 through 63 exactly once.')
    parsed.sort(key=lambda item: (item[1], item[0]))
    ids = [row['ID'] for _, _, row in parsed]
    dims = np.array([dim for _, dim, _ in parsed])
    recovered = np.array([[row[columns[method]].strip() == r'\checkmark'
                           for _, _, row in parsed] for method in METHODS], dtype=bool)
    return ids, dims, recovered


def save_recovery_data(ids, dims, recovered, sources, audit_dir):
    with (audit_dir / 'complete_recovery_matrix.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['ID', 'dimension', *METHODS])
        for column, (system_id, dim) in enumerate(zip(ids, dims)):
            writer.writerow([system_id, int(dim), *recovered[:, column].astype(int)])
    counts = {method: int(n) for method, n in zip(METHODS, recovered.sum(axis=1))}
    with (audit_dir / 'complete_recovery_counts.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['method', 'recovered', 'total', 'decision_source'])
        for method, count in counts.items():
            writer.writerow([method, count, len(ids),
                             'SEEK equation recovery audit' if method == 'SEEK' else 'MDBench Tables A5/A6'])
    audit = {
        'figure': 'Main Figure 4', 'training': False, 'systems': len(ids),
        'recovery_counts': counts, 'sources': sources,
        'panels': {'a': 'Complete clean-system recovery by dimension and total',
                   'b': 'Vector-field NMSE', 'c': 'Expression complexity',
                   'd': 'Autocatalysis', 'e': 'Language death',
                   'f': 'SIR infection', 'g': 'Glycolytic oscillator'},
        'row_totals_style': 'black numbers at row ends; no total bars',
        'source_boundary': 'Baseline recovery decisions use original Tables A5/A6; SEEK decisions use the equation audit. Panels b-g use archived run records, not the literature recovery table.'}
    (audit_dir / 'figure4_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    return counts


def draw_recovery_panel(fig, ids, dims, recovered, *, height):
    """Main_1123 Figure 4a: one recovery map, with black row-end totals."""
    base, panel_height = 4.85, 1.78
    axes = fig.add_axes([.125, (base + .18*panel_height)/height,
                         .835, .64*panel_height/height])
    xs = np.arange(len(ids)) + (dims - 1)*.9
    total_x = xs[-1] + 5.0
    axes.set(xlim=(-.6, total_x+3), ylim=(8.65, -1.25))
    axes.axis('off')
    counts = recovered.sum(axis=1)
    for i, method in enumerate(METHODS):
        axes.text(-1.8, i, method, ha='right', va='center', fontsize=6.4, color='#222222')
        for j, x in enumerate(xs):
            axes.add_patch(Rectangle((x-.42, i-.31), .84, .62,
                facecolor=COLORS[method] if recovered[i, j] else '#f0f0f2', edgecolor='none'))
        axes.text(total_x, i, str(int(counts[i])), ha='center', va='center', fontsize=6.5, color='black')
    for dim in sorted(set(dims)):
        xx = xs[dims == dim]
        axes.plot([xx[0]-.42, xx[-1]+.42], [-.70, -.70], color='#abb1b9', linewidth=.55)
        axes.text((xx[0]+xx[-1])/2, -.93, str(dim), fontsize=6.4, ha='center', va='bottom')
    axes.text(total_x, -.93, f'Total / {len(ids)}', fontsize=6.4, ha='center', va='bottom')
    fig.text(.125, (base+.855*panel_height)/height, 'State dimension', fontsize=6.4)
    y = (base+.93*panel_height)/height
    fig.text(.04, y, 'a', fontsize=8, fontweight='bold')
    fig.text(.09, y, 'Complete-equation recovery', fontsize=7, fontweight='normal')
    fig.text(.125, (base+.045*panel_height)/height,
             'One column per system; coloured cells indicate complete recovery.', fontsize=6.2)
    assert len(axes.patches) == len(ids)*len(METHODS)
    assert [int(t.get_text()) for t in axes.texts if t.get_position()[0] == total_x and t.get_position()[1] >= 0] == list(counts)


def plot_combined(results, ground, groups, summary, figure_dir, recovery):
    height = 6.65
    fig = plt.figure(figsize=(MANUSCRIPT_WIDTH_IN, height))
    draw_recovery_panel(fig, *recovery, height=height)
    # Absolute point positions keep the lower panels at their approved size.
    top = fig.add_gridspec(1, 2, left=.09, right=.99,
                           bottom=246/(72*height), top=313/(72*height), wspace=.28)
    performance_axes = [fig.add_subplot(top[0, i]) for i in range(2)]
    draw_performance_axes(performance_axes, groups, summary, panel_offset=1)
    parameter_axes = make_system_panels(fig, left=.085, right=.99,
                                        bottom=(.09*5.15)/height, top=(.435*5.15)/height)
    draw_parameter_axes(parameter_axes, results, ground, panel_offset=3)
    handles = [Patch(facecolor=performance_color(s), edgecolor='#3F3F3F', linewidth=.32, label=s) for s in SNR_COLORS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54, 4.78/height), ncol=5,
               title='SNR (dB)', title_fontsize=6.2, frameon=False, fontsize=6.2,
               columnspacing=1.6, handlelength=1.6, handletextpad=.55)
    save_figure(fig, 'mdbench_performance_SEEK_combined', figure_dir)
    caption = r'''\caption{Complete-equation recovery, accuracy and parameter estimates on MDBench.
\textbf{a}, Recovery on clean data. Columns represent the 63 systems, grouped by state dimension; coloured cells mark complete recovery and numbers at the end of each row give totals. Recovery requires correct support in every equation and all nonzero coefficients within 5\% of reference values. Method colours match \textbf{d--g}. Baseline recovery decisions are transcribed from the original MDBench Tables A5/A6; SEEK decisions use the supplied equation audit.
\textbf{b,c}, Vector-field NMSE and recovered-expression complexity across 63 systems at each noise level. Both panels use archived run records with finite NMSE and complexity. Boxes show medians and interquartile ranges; whiskers extend to the most extreme observations within 1.5 times the interquartile range, and points mark outliers. Each observation represents a system--condition result, rather than an independent repeat. SEEK contributes 63 results to each distribution; baselines contribute 41--63. Both vertical axes are logarithmic.
\textbf{d--g}, Relative errors of eight parameters under clean observations: autocatalysis (\textbf{d}), language death (\textbf{e}), SIR infection (\textbf{f}) and a glycolytic oscillator (\textbf{g}). Errors are $100|\hat\theta-\theta|/|\theta|$. For $k$ and $a$, two signed equation-specific estimates are averaged before computing the error, and both must be extractable. NR denotes an unextractable coefficient, without an assigned numerical error. Extractable target coefficients are compared even when other terms are missing or spurious; this does not establish complete-equation recovery. Parameter-error axes are logarithmic.}
\label{fig:mdbench-performance}
'''
    (figure_dir / 'combined_figure_caption.tex').write_text(caption, encoding="utf-8")
    return summary


def source_record(path, role):
    """Use portable path labels; hashes identify inputs outside the archive too."""
    try:
        label = path.relative_to(MDBENCH_DIR).as_posix()
    except ValueError:
        label = path.name
    return {"role": role, "path": label, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=MDBENCH_DIR / "results/mdbench_combined.csv",
                        help="Archived combined CSV (default: MDBench/results/mdbench_combined.csv)")
    parser.add_argument("--registry", type=Path, default=MDBENCH_DIR / "scripts/strogatz_ode.py",
                        help="Literal benchmark equation registry (default: MDBench/scripts/strogatz_ode.py)")
    parser.add_argument("--recovery-table", type=Path, default=MDBENCH_DIR / "results/mdbench_full_table.csv",
                        help="Rebuilt clean recovery table for Figure 4a; baseline columns retain literature provenance")
    parser.add_argument("--output-dir", type=Path, default=MDBENCH_DIR / "figures",
                        help="PDF/PNG/SVG figures and LaTeX captions (default: MDBench/figures)")
    parser.add_argument("--audit-dir", type=Path, default=MDBENCH_DIR / "results/physical_parameter_analysis_clean",
                        help="Derived CSV, JSON audit and calculation notes")
    parser.add_argument("--font-family", default="Arial",
                        help="Figure font; falls back to DejaVu Sans if unavailable (default: Arial)")
    args = parser.parse_args(argv)
    source = args.results.resolve()
    registry_path = args.registry.resolve()
    recovery_path = args.recovery_table.resolve()
    figure_dir = args.output_dir.resolve()
    audit_dir = args.audit_dir.resolve()
    sources = [source_record(source, "archived_results"),
               source_record(registry_path, "reference_equations"),
               source_record(Path(__file__).resolve(), "analysis_script"),
               source_record(recovery_path, "clean_recovery_table")]
    recovery = load_recovery_table(recovery_path)
    raw = load_archive(source)
    ground = registry(registry_path)
    occurrences, models = calculate(raw, ground, sources[0]["path"])
    rows = average_shared_parameters(occurrences)
    groups, statistics = performance_groups(raw)

    try:
        font_path = font_manager.findfont(args.font_family, fallback_to_default=False)
        font_family = args.font_family
    except ValueError:
        font_family = "DejaVu Sans"
        font_path = font_manager.findfont(font_family, fallback_to_default=False)
        print(f"Font {args.font_family!r} unavailable; using {font_family!r}.")
    runtime = {"python": platform.python_version(), "numpy": np.__version__,
               "matplotlib": matplotlib.__version__, "sympy": sp.__version__,
               "font_requested": args.font_family, "font_used": font_family,
               "font_file": Path(font_path).name,
               "font_sha256": hashlib.sha256(Path(font_path).read_bytes()).hexdigest(),
               "png_dpi": 250, "figure_width_inches": MANUSCRIPT_WIDTH_IN,
               "performance_layout": "vertical",
               "performance_record_filter": "both NMSE and complexity finite"}
    configure_plot(font_family)
    figure_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    table = save_data(rows, occurrences, models, sources, runtime, audit_dir, figure_dir)
    with (audit_dir / "performance_box_statistics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(statistics[0]))
        writer.writeheader()
        writer.writerows(statistics)
    plot(rows, ground, figure_dir)
    recovery_counts = save_recovery_data(*recovery, sources, audit_dir)
    plot_combined(rows, ground, groups, statistics, figure_dir, recovery)
    print(json.dumps({"coefficient_occurrences": len(occurrences), "parameter_estimates": len(rows),
                      "extracted": sum(r["estimate"] is not None for r in rows),
                      "NR": sum(r["estimate"] is None for r in rows),
                      "performance_boxes": len(statistics), "recovery_counts": recovery_counts, "font": font_family,
                      "figure_dir": str(figure_dir), "audit_dir": str(audit_dir),
                      "SEEK": next(r for r in table if r["method"] == "SEEK")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
