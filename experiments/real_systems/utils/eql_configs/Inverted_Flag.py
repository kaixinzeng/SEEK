#!/usr/bin/env python3
"""MDBench EQL-L0 entry point for the Inverted Flag ODE experiment.

The shared implementation lives in ``EQL.py`` so all experiments use
the same MDBench EQL architecture, L0 optimization, and numerical derivative.
Only this experiment's data and parameter grid are defined here.
"""

from __future__ import annotations

import sys
from pathlib import Path


MODULE_DIR = Path(__file__).resolve().parents[2]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from EQL import (
    ExperimentConfig,
    MDBENCH_FUNCTION_LIBRARY_1,
    MDBENCH_FUNCTION_LIBRARY_2,
    MDBENCH_OPERATOR_SET,
    main,
)


# Search every EQL composition depth through the depth used for the
# seven-degree SINDy reference, with both original MDBench function libraries.
HYPERPARAMETER_GRID = {
    "n_iter": (10_000,),
    "reg": (1e-4, 1e-3, 1e-2, 5e-2),
    "n_layers": (1, 2, 3),
    "functions": (MDBENCH_FUNCTION_LIBRARY_1, MDBENCH_FUNCTION_LIBRARY_2),
}


INVERTED_FLAG_CONFIG = ExperimentConfig(
    name="Inverted Flag",
    default_data=Path("data/4d_dt0.1.npy"),
    default_dt=0.1,
    default_outdir=Path("results/EQL-MDBench"),
    default_state_names=("x1", "x2", "x3", "x4"),
    hyperparameter_grid=HYPERPARAMETER_GRID,
    allowed_operators=MDBENCH_OPERATOR_SET,
    single_run_n_iter=10_000,
    single_run_reg=1e-3,
    single_run_n_layers=3,
    single_run_functions=MDBENCH_FUNCTION_LIBRARY_1,
)


if __name__ == "__main__":
    main(INVERTED_FLAG_CONFIG)
