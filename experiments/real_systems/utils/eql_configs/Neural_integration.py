#!/usr/bin/env python3
"""MDBench EQL-L0 entry point for the Neural Integration ODE experiment.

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


# Search every EQL composition depth through the depth used for the existing
# SR3 comparison, with both original MDBench function libraries.
HYPERPARAMETER_GRID = {
    "n_iter": (10_000,),
    "reg": (1e-4, 1e-3, 1e-2, 5e-2),
    "n_layers": (1, 2),
    "functions": (MDBENCH_FUNCTION_LIBRARY_1, MDBENCH_FUNCTION_LIBRARY_2),
}


NEURAL_INTEGRATION_CONFIG = ExperimentConfig(
    name="Neural Integration",
    default_data=Path("data/NWB_traj2_states=3_t=1.6_zscore_dt0.01.npy"),
    default_dt=0.01,
    default_outdir=Path("results/EQL-MDBench"),
    default_state_names=("x1", "x2", "x3"),
    hyperparameter_grid=HYPERPARAMETER_GRID,
    allowed_operators=MDBENCH_OPERATOR_SET,
    single_run_n_iter=10_000,
    single_run_reg=1e-3,
    single_run_n_layers=2,
    single_run_functions=MDBENCH_FUNCTION_LIBRARY_1,
)


if __name__ == "__main__":
    main(NEURAL_INTEGRATION_CONFIG)
