#!/usr/bin/env python3
"""Corrected classical power-grid identification datasets (3/5/7/10 machines).

Derived from generate_power_data_v8_Sep17_V1 (3).py; corrections dated 2026-10-06.
All output time grids and derivatives use physical seconds. --formulation delta
uses angular speed deviation in rad/s; mixed/perunit use absolute speed in pu.
--case 9,14,57,39 corresponds to 3,5,7,10 machines. Other original embedded
networks are retained as source material but are not enabled in this release.
This is a classical reduced benchmark, not a full exciter/governor simulation.

Example:
python generate_power_data_fixed.py --case 9,14,57,39 --trajectories 100 \
    --t-span 0 10 --n-points 1001 --seed 42 --snr "" --stability-check
"""

# Set thread limits before importing NumPy: this machine exhibited severe OpenBLAS contention.
# For n >= 119, one dgesv took about 16 s; a single thread reduced this to milliseconds.
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np
from scipy.integrate import solve_ivp
import argparse, json, os
from dataclasses import dataclass, field
from typing import Callable, Optional
from datetime import datetime
# ══════════════════════════════════════════════════════════════════════════════
# Parameter configuration is driven by the SystemSpec registry.
# ══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SystemSpec:
    key: str                        # Case identifier (bus count)
    name: str                       # System name
    source: str                     # Parameter source (textbook, paper or network)
    n_gen: int
    kind: str                       # 'textbook' | 'pandapower' | 'athay79' | 'synthetic'
# Textbook: embedded reduced parameters; Y_G uses internal-node Kron reduction on a 10/10 system base.
    Y_G: Optional[np.ndarray] = None
    E: Optional[np.ndarray] = None
    delta_eq: Optional[np.ndarray] = None
# pandapower: derive network parameters; H, x'd and D use the target base.
    pp_case: Optional[str] = None
    base_mva: Optional[float] = None   # System base; defaults to pandapower net.sn_mva.
    H: Optional[np.ndarray] = None
    xd_sys: Optional[np.ndarray] = None
    D: Optional[np.ndarray] = None
    # One-based buses associated with H/x'd/D in the source table order.
    # Match by bus rather than gen-table order to avoid assigning dynamics to the wrong generator.
    dyn_buses: Optional[list] = None
    # Synthetic parameter factories (68/145 random networks) are for scalability tests only.
    factory: Optional[Callable] = None
    # Athay79: embedded network (v5).
    embedded: Optional[Callable] = None
    # Generator permutation: desired state order, mapping each new position to an original index.
    # Example: pandapower uses [gen-table entries..., slack last]; the case9 textbook puts slack first.
    ###-------------------
    # machine_order=[2,0,1]: new[0]=old[2] (slack), new[1]=old[0], new[2]=old[1].
    # Thus original machines 3, 1, 2 become new positions 0, 1, 2.
    ###-------------------
    machine_order: Optional[list] = None
    note: str = ''


def _get_case9_params():
    """3-machine 9-bus Anderson & Fouad textbook model; reduced Y_G and H derived from M."""
    n_gen = 3
    Y_G = np.array([
        [1.3652-11.6041j, -1.0882+5.9759j,  0.2770-1.1679j],
        [-1.0882+5.9759j,  1.3675-11.6074j, -0.2793-1.1665j],
        [0.2770-1.1679j, -0.2793-1.1665j,   0.0023-6.8203j]])
    H = np.array([23.6, 6.4, 3.0])   # H = M*omega_s/2, using the textbook M values.
    E = np.array([1.0566, 1.0502, 1.0170])
    D = np.array([1.0, 1.0, 1.0])
    delta_eq = np.array([0.0, 0.32, 0.62])
    P_m = _compute_pe(delta_eq, Y_G, E)
    return Y_G, H, D, P_m, E, n_gen, delta_eq


def _get_kundur_4a_params():
    """4-machine 11-bus Kundur two-area textbook model (inter-area oscillations)."""
    n_gen = 4
    Y_G = np.array([
        [1.6516-12.6997j, 0.8453-4.9643j,  0.2879-1.2121j,  0.2104-1.0233j],
        [0.8453-4.9643j,  1.6516-12.6997j, 0.2104-1.0233j,  0.2879-1.2121j],
        [0.2879-1.2121j,  0.2104-1.0233j,  1.6516-12.6997j, 0.8453-4.9643j],
        [0.2104-1.0233j,  0.2879-1.2121j,  0.8453-4.9643j,  1.6516-12.6997j]])
    H = np.array([6.5, 6.5, 6.175, 6.175])
    E = np.array([1.03, 1.01, 1.03, 1.01])
    D = np.array([1.0, 1.0, 1.0, 1.0])
    delta_eq = np.array([0.15, 0.05, -0.10, -0.25])
    P_m = _compute_pe(delta_eq, Y_G, E)
    return Y_G, H, D, P_m, E, n_gen, delta_eq


# KIOS published dynamic parameters on the 100 MVA system base.
# Source: KIOS Research Center, University of Cyprus, "IEEE 14/30/57-bus modified
# test system" tables (https://www.kios.ucy.ac.cy/testsystems/). The source values
# use machine rated bases: H_sys=H_mach*S_rated/100; x'd_sys=x'd_mach*100/S_rated, with consistent voltage bases.
# D_sys=D_mach*S_rated/100 (generator D=2.0; synchronous condenser D=0.0).

# case14: 5 machines at buses 1,2,3,6,8; KIOS and pandapower machines match.
#   S_rated = [448, 100, 40, 25, 25] MVA
_KIOS14_H  = np.array([2.656*448, 4.985*100, 1.520*40, 1.200*25, 1.200*25]) / 100.0
_KIOS14_XD = np.array([0.265, 0.220, 0.343, 0.304, 0.304]) * 100.0 / np.array([448,100,40,25,25])
_KIOS14_D  = np.array([2.0*448, 2.0*100, 0.0*40, 0.0*25, 0.0*25]) / 100.0

# case30: 6 machines at pandapower buses 1,2,13,22,23,27.
# KIOS machine buses 1,2,5,8,11,13 differ; map by generation rank:
# bus1 (largest output) -> 270 MVA, bus2 -> 51.2 MVA, remaining machines -> 40/40/25/25 MVA.
_KIOS30_H  = np.array([4.130*270, 5.078*51.2, 1.520*40, 1.520*40,
                       1.200*25, 1.200*25]) / 100.0
_KIOS30_XD = np.array([0.256*270, 0.209*51.2, 0.343*40, 0.343*40,
                       0.304*25, 0.304*25]) / 100.0
_KIOS30_D  = np.array([2.0*270, 2.0*51.2, 0.0*40, 0.0*40,
                       0.0*25, 0.0*25]) / 100.0

# case57: 7 machines at buses 1,2,3,6,8,9,12; KIOS and pandapower machines match.
# Buses 1,8,12: 512 MVA generators (H=2.6309, x'd=0.270, D=2.0).
# Bus 3: 51.2 MVA generator (H=5.078, x'd=0.209, D=2.0).
# Buses 2,6,9: 25 MVA synchronous condensers (H=1.2, x'd=0.304, D=0.0).
_KIOS57_H  = np.array([2.6309*512, 1.2*25, 5.078*51.2, 1.2*25,
                       2.6309*512, 1.2*25, 2.6309*512]) / 100.0
_KIOS57_XD = np.array([0.270,0.304,0.209,0.304,0.270,0.304,0.270]) * 100.0 / np.array([512,25,51.2,25,512,25,512])
_KIOS57_D  = np.array([2.0*512, 0.0*25, 2.0*51.2, 0.0*25,
                       2.0*512, 0.0*25, 2.0*512]) / 100.0


# PST data16m.m: embedded IEEE 68-bus 16-machine NETS-NYPS network.
# Source: PST (Power System Toolbox, J.H. Chow / G. Rogers), pdata/data16m.m.
#   "16 Machine System Data, 86 transmission lines, 68 buses. Data are extracted
#    from the GE final report 'Singular Perturbations, Coherency and Aggregation
#    of Dynamic Systems,' pp.6-42, July 1981."
# Also see G. Rogers, Power System Oscillations (Kluwer, 2000), and
# B. Pal & B. Chaudhuri, Robust Control in Power Systems (2005), appendix.
# Base: 100 MVA. Bus Vm/Va are initial guesses; solve the load flow with Newton-Raphson.
# Line charging b is total susceptance (PST ybus.m uses b/2 at each end, as in MATPOWER).

# bus: (num, Vm_setpoint, Pg_pu, Pd_pu, Qd_pu, type)  type: 1=slack, 2=PV, 3=PQ
_PST68_BUS = [
# bus: (num, Vm_setpoint, Pg_pu, Pd_pu, Qd_pu, type)  type: 1=slack, 2=PV, 3=PQ
    (1, 1, 0.0, 2.527, 1.1856, 3),
    (2, 1, 0.0, 0.0, 0.0, 3),
    (3, 1, 0.0, 3.22, 0.02, 3),
    (4, 1, 0.0, 5.0, 1.84, 3),
    (5, 1, 0.0, 0.0, 0.0, 3),
    (6, 1, 0.0, 0.0, 0.0, 3),
    (7, 1, 0.0, 2.34, 0.84, 3),
    (8, 1, 0.0, 5.22, 1.77, 3),
    (9, 1, 0.0, 1.04, 1.25, 3),
    (10, 1, 0.0, 0.0, 0.0, 3),
    (11, 1, 0.0, 0.0, 0.0, 3),
    (12, 1, 0.0, 0.09, 0.88, 3),
    (13, 1, 0.0, 0.0, 0.0, 3),
    (14, 1, 0.0, 0.0, 0.0, 3),
    (15, 1, 0.0, 3.2, 1.53, 3),
    (16, 1, 0.0, 3.29, 0.32, 3),
    (17, 1, 0.0, 0.0, 0.0, 3),
    (18, 1, 0.0, 1.58, 0.3, 3),
    (19, 1, 0.0, 0.0, 0.0, 3),
    (20, 1, 0.0, 6.8, 1.03, 3),
    (21, 1, 0.0, 2.74, 1.15, 3),
    (22, 1, 0.0, 0.0, 0.0, 3),
    (23, 1, 0.0, 2.48, 0.85, 3),
    (24, 1, 0.0, 3.09, -0.92, 3),
    (25, 1, 0.0, 2.24, 0.47, 3),
    (26, 1, 0.0, 1.39, 0.17, 3),
    (27, 1, 0.0, 2.81, 0.76, 3),
    (28, 1, 0.0, 2.06, 0.28, 3),
    (29, 1, 0.0, 2.84, 0.27, 3),
    (30, 1, 0.0, 0.0, 0.0, 3),
    (31, 1, 0.0, 0.0, 0.0, 3),
    (32, 1, 0.0, 0.0, 0.0, 3),
    (33, 1, 0.0, 1.12, 0.0, 3),
    (34, 1, 0.0, 0.0, 0.0, 3),
    (35, 1, 0.0, 0.0, 0.0, 3),
    (36, 1, 0.0, 1.02, -0.1946, 3),
    (37, 1, 0.0, 60.0, 3.0, 3),
    (38, 1, 0.0, 0.0, 0.0, 3),
    (39, 1, 0.0, 2.67, 0.126, 3),
    (40, 1, 0.0, 0.6563, 0.2353, 3),
    (41, 1, 0.0, 10.0, 2.5, 3),
    (42, 1, 0.0, 11.5, 2.5, 3),
    (43, 1, 0.0, 0.0, 0.0, 3),
    (44, 1, 0.0, 2.6755, 0.0484, 3),
    (45, 1, 0.0, 2.08, 0.21, 3),
    (46, 1, 0.0, 1.507, 0.285, 3),
    (47, 1, 0.0, 2.0312, 0.3259, 3),
    (48, 1, 0.0, 2.412, 0.022, 3),
    (49, 1, 0.0, 1.64, 0.29, 3),
    (50, 1, 0.0, 1.0, -1.47, 3),
    (51, 1, 0.0, 3.37, -1.22, 3),
    (52, 1, 0.0, 24.7, 1.23, 3),
    (53, 1.045, 2.5, 0.0, 0.0, 2),
    (54, 0.98, 5.45, 0.0, 0.0, 2),
    (55, 0.983, 6.5, 0.0, 0.0, 2),
    (56, 0.997, 6.32, 0.0, 0.0, 2),
    (57, 1.011, 5.052, 0.0, 0.0, 2),
    (58, 1.05, 7.0, 0.0, 0.0, 2),
    (59, 1.063, 5.6, 0.0, 0.0, 2),
    (60, 1.03, 5.4, 0.0, 0.0, 2),
    (61, 1.025, 8.0, 0.0, 0.0, 2),
    (62, 1.01, 5.0, 0.0, 0.0, 2),
    (63, 1, 10.0, 0.0, 0.0, 2),
    (64, 1.016, 13.5, 0.0, 0.0, 2),
    (65, 1.011, 35.91, 0.0, 0.0, 1),
    (66, 1, 17.85, 0.0, 0.0, 2),
    (67, 1, 10.0, 0.0, 0.0, 2),
    (68, 1, 40.0, 0.0, 0.0, 2),
]

# line: (from, to, r_pu, x_pu, b_total_pu, tap)
_PST68_LINE = [
# line: (from, to, r_pu, x_pu, b_total_pu, tap)
    (1, 2, 0.0035, 0.0411, 0.6987, 0.0),
    (1, 30, 0.0008, 0.0074, 0.48, 0.0),
    (2, 3, 0.0013, 0.0151, 0.2572, 0.0),
    (2, 25, 0.007, 0.0086, 0.146, 0.0),
    (2, 53, 0.0, 0.0181, 0.0, 1.025),
    (3, 4, 0.0013, 0.0213, 0.2214, 0.0),
    (3, 18, 0.0011, 0.0133, 0.2138, 0.0),
    (4, 5, 0.0008, 0.0128, 0.1342, 0.0),
    (4, 14, 0.0008, 0.0129, 0.1382, 0.0),
    (5, 6, 0.0002, 0.0026, 0.0434, 0.0),
    (5, 8, 0.0008, 0.0112, 0.1476, 0.0),
    (6, 7, 0.0006, 0.0092, 0.113, 0.0),
    (6, 11, 0.0007, 0.0082, 0.1389, 0.0),
    (6, 54, 0.0, 0.025, 0.0, 1.07),
    (7, 8, 0.0004, 0.0046, 0.078, 0.0),
    (8, 9, 0.0023, 0.0363, 0.3804, 0.0),
    (9, 30, 0.0019, 0.0183, 0.29, 0.0),
    (10, 11, 0.0004, 0.0043, 0.0729, 0.0),
    (10, 13, 0.0004, 0.0043, 0.0729, 0.0),
    (10, 55, 0.0, 0.02, 0.0, 1.07),
    (12, 11, 0.0016, 0.0435, 0.0, 1.06),
    (12, 13, 0.0016, 0.0435, 0.0, 1.06),
    (13, 14, 0.0009, 0.0101, 0.1723, 0.0),
    (14, 15, 0.0018, 0.0217, 0.366, 0.0),
    (15, 16, 0.0009, 0.0094, 0.171, 0.0),
    (16, 17, 0.0007, 0.0089, 0.1342, 0.0),
    (16, 19, 0.0016, 0.0195, 0.304, 0.0),
    (16, 21, 0.0008, 0.0135, 0.2548, 0.0),
    (16, 24, 0.0003, 0.0059, 0.068, 0.0),
    (17, 18, 0.0007, 0.0082, 0.1319, 0.0),
    (17, 27, 0.0013, 0.0173, 0.3216, 0.0),
    (19, 20, 0.0007, 0.0138, 0.0, 1.06),
    (19, 56, 0.0007, 0.0142, 0.0, 1.07),
    (20, 57, 0.0009, 0.018, 0.0, 1.009),
    (21, 22, 0.0008, 0.014, 0.2565, 0.0),
    (22, 23, 0.0006, 0.0096, 0.1846, 0.0),
    (22, 58, 0.0, 0.0143, 0.0, 1.025),
    (23, 24, 0.0022, 0.035, 0.361, 0.0),
    (23, 59, 0.0005, 0.0272, 0.0, 0.0),
    (25, 26, 0.0032, 0.0323, 0.531, 0.0),
    (25, 60, 0.0006, 0.0232, 0.0, 1.025),
    (26, 27, 0.0014, 0.0147, 0.2396, 0.0),
    (26, 28, 0.0043, 0.0474, 0.7802, 0.0),
    (26, 29, 0.0057, 0.0625, 1.029, 0.0),
    (28, 29, 0.0014, 0.0151, 0.249, 0.0),
    (29, 61, 0.0008, 0.0156, 0.0, 1.025),
    (9, 30, 0.0019, 0.0183, 0.29, 0.0),
    (9, 36, 0.0022, 0.0196, 0.34, 0.0),
    (9, 36, 0.0022, 0.0196, 0.34, 0.0),
    (36, 37, 0.0005, 0.0045, 0.32, 0.0),
    (34, 36, 0.0033, 0.0111, 1.45, 0.0),
    (35, 34, 0.0001, 0.0074, 0.0, 0.946),
    (33, 34, 0.0011, 0.0157, 0.202, 0.0),
    (32, 33, 0.0008, 0.0099, 0.168, 0.0),
    (30, 31, 0.0013, 0.0187, 0.333, 0.0),
    (30, 32, 0.0024, 0.0288, 0.488, 0.0),
    (1, 31, 0.0016, 0.0163, 0.25, 0.0),
    (31, 38, 0.0011, 0.0147, 0.247, 0.0),
    (33, 38, 0.0036, 0.0444, 0.693, 0.0),
    (38, 46, 0.0022, 0.0284, 0.43, 0.0),
    (46, 49, 0.0018, 0.0274, 0.27, 0.0),
    (1, 47, 0.0013, 0.0188, 1.31, 0.0),
    (47, 48, 0.0025, 0.0268, 0.4, 0.0),
    (47, 48, 0.0025, 0.0268, 0.4, 0.0),
    (48, 40, 0.002, 0.022, 1.28, 0.0),
    (35, 45, 0.0007, 0.0175, 1.39, 0.0),
    (37, 43, 0.0005, 0.0276, 0.0, 0.0),
    (43, 44, 0.0001, 0.0011, 0.0, 0.0),
    (44, 45, 0.0025, 0.073, 0.0, 0.0),
    (39, 44, 0.0, 0.0411, 0.0, 0.0),
    (39, 45, 0.0, 0.0839, 0.0, 0.0),
    (45, 51, 0.0004, 0.0105, 0.72, 0.0),
    (50, 52, 0.0012, 0.0288, 2.06, 0.0),
    (50, 51, 0.0009, 0.0221, 1.62, 0.0),
    (49, 52, 0.0076, 0.1141, 1.16, 0.0),
    (52, 42, 0.004, 0.06, 2.25, 0.0),
    (42, 41, 0.004, 0.06, 2.25, 0.0),
    (41, 40, 0.006, 0.084, 3.15, 0.0),
    (31, 62, 0.0, 0.026, 0.0, 1.04),
    (32, 63, 0.0, 0.013, 0.0, 1.04),
    (36, 64, 0.0, 0.0075, 0.0, 1.04),
    (37, 65, 0.0, 0.0033, 0.0, 1.04),
    (41, 66, 0.0, 0.0015, 0.0, 1.0),
    (42, 67, 0.0, 0.0015, 0.0, 1.0),
    (52, 68, 0.0, 0.003, 0.0, 1.0),
    (1, 27, 0.032, 0.32, 0.41, 1.0),
]

# mac: (bus, base_mva, x'd_pu, H_s, d_o); convert machine-base H/x'd to 100 MVA.
_PST68_MAC = [
# mac: (bus, base_mva, x'd_pu, H_s, d_o); convert machine-base H/x'd to 100 MVA.
    (53, 100, 0.031, 42.0, 0.0),
    (54, 100, 0.0697, 30.2, 0.0),
    (55, 100, 0.0531, 35.8, 0.0),
    (56, 100, 0.0436, 28.6, 0.0),
    (57, 100, 0.066, 26.0, 0.0),
    (58, 100, 0.05, 34.8, 0.0),
    (59, 100, 0.049, 26.4, 0.0),
    (60, 100, 0.057, 24.3, 0.0),
    (61, 100, 0.057, 34.5, 0.0),
    (62, 100, 0.0457, 31.0, 0.0),
    (63, 100, 0.018, 28.2, 0.0),
    (64, 100, 0.031, 92.3, 0.0),
    (65, 200, 0.0055, 248.0, 0.0),
    (66, 100, 0.00285, 300.0, 0.0),
    (67, 100, 0.00285, 300.0, 0.0),
    (68, 200, 0.0071, 225.0, 0.0),
]


# ══════════════════════════════════════════════════════════════════════════════
# Unified pandapower reduction (v6): internal nodes, impedance loads, load-flow Q.
# ══════════════════════════════════════════════════════════════════════════════

def _params_from_pandapower(pp_case, n_gen, H, xd_sys, D,
                            freq=60.0, damping_override=None, base_mva=None,
                            dyn_buses=None):
    """Convert a pandapower network to classical-model parameters (v6).

    - Y_bus: use the internal admittance matrix after runpp, including transformer taps.
    - Convert constant-power loads to constant impedances at the solved operating point.
    - Reduce to generator internal nodes through x'd branches, not terminal buses.
    - E'/delta_eq = V_t + j*x'd*I_g; I_g uses solved P and res_gen/res_ext_grid Q.
    - P_m uses scheduled power (solved res_ext_grid value for slack), preserving equilibrium.
    - base_mva is the target system base (default pandapower sn_mva). For GW-scale
      networks such as case145, increase the base to avoid very large E' with x'd=0.1.
      H is kinetic energy divided by system capacity, in seconds; H/xd_sys/D/P_m share the target base.
    - dyn_buses lists the one-based buses for H/xd_sys/D in source-table order;
      reorder by bus to match the pipeline and retain the correct machine assignments.
    """
    import pandapower as pp
    import pandapower.networks as pn

    net = getattr(pn, pp_case)()
    try:
        pp.runpp(net, init='flat')
    except Exception:
        pp.runpp(net, init='dc')

    # Terminal buses: combine ext_grid and gen, keeping gen-table entries first.
    gen_buses = list(int(b) for b in net.gen.bus.values)
    slack_bus = None
    if len(net.ext_grid) > 0:
        slack_bus = int(net.ext_grid.bus.values[0])
        if slack_bus not in gen_buses:
            gen_buses.append(slack_bus)
    n_gen_net = len(gen_buses)
    if n_gen_net != n_gen:
        raise ValueError(f'{pp_case}: network generator count {n_gen_net} != declared {n_gen}')

    # Reorder dynamic parameters from source-table bus order to pipeline order.
    if dyn_buses is not None:
        if len(dyn_buses) != n_gen:
            raise ValueError(f'{pp_case}: dyn_buses length {len(dyn_buses)} != generator count {n_gen}')
        remap = [dyn_buses.index(b + 1) for b in gen_buses]  # gen_buses 0-indexed
        if H is not None:
            H = np.asarray(H)[remap]
        if xd_sys is not None:
            xd_sys = np.asarray(xd_sys)[remap]
        if D is not None:
            D = np.asarray(D)[remap]

    base_net = float(net.sn_mva)
    base = float(base_mva) if base_mva else base_net
    # scale = base / base_net          # Target base / pandapower base.
    ######
    scale = base_net / base
    # Y_bus = np.asarray(ppci['internal']['Ybus'].todense()) * scale
    # Internal pandapower Y_bus includes taps and charging; convert base_net per-unit values to base.
    ######

    ppci = net._ppc

    # if 'internal' in ppci and 'Ybus' in ppci['internal']:
    #     Y_bus = np.asarray(ppci['internal']['Ybus'].todense()) * scale
    # else:  # Fallback manual reconstruction would ignore taps.
    #     Y_bus = _rebuild_ybus(net) * scale
    if 'internal' in ppci and 'Ybus' in ppci['internal']:
        Y_bus = np.asarray(ppci['internal']['Ybus'].todense()) * scale
    else:
        raise RuntimeError("Cannot obtain internal pandapower Ybus; check runpp completion and the pandapower version.")
    # Convert constant-power loads to impedances at the solved point, on the target base.
    # Internal Ybus already contains bus shunts (ppc Gs/Bs); do not add them twice.
    vm = net.res_bus.vm_pu.values.astype(float)
    for _, r in net.load.iterrows():
        b = int(r.bus)
        pd, qd = float(r.p_mw) / base, float(r.q_mvar) / base
        if pd == 0.0 and qd == 0.0:
            continue
        Y_bus[b, b] += (pd - 1j * qd) / max(vm[b]**2, 1e-12)

    # Reduce to internal nodes n_bus..n_bus+n_gen-1, connected to terminal buses through j*x'd.
    n_bus = len(net.bus)
    xd = np.ones(n_gen) * 0.1 if xd_sys is None else np.asarray(xd_sys, dtype=float)
    Y_aug = np.zeros((n_bus + n_gen, n_bus + n_gen), dtype=complex)
    Y_aug[:n_bus, :n_bus] = Y_bus
    for k in range(n_gen):
        y_mach = 1.0 / (1j * xd[k])
        tb = gen_buses[k]
        ib = n_bus + k
        Y_aug[tb, tb] += y_mach
        Y_aug[ib, ib] += y_mach
        Y_aug[tb, ib] -= y_mach
        Y_aug[ib, tb] -= y_mach
    internal = np.arange(n_bus, n_bus + n_gen)
    reduced = np.setdiff1d(np.arange(n_bus + n_gen), internal)
    Y_GG = Y_aug[np.ix_(internal, internal)]
    Y_GL = Y_aug[np.ix_(internal, reduced)]
    Y_LG = Y_aug[np.ix_(reduced, internal)]
    Y_LL = Y_aug[np.ix_(reduced, reduced)]
    try:
        Y_G = Y_GG - Y_GL @ np.linalg.solve(Y_LL, Y_LG)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("Kron reduction failed: singular eliminated-node matrix") from exc

    # Scheduled generation and solved load flow.
    P_m = np.zeros(n_gen)
    Q_solved = np.zeros(n_gen)
    for k, b in enumerate(gen_buses):
        P_m[k] = float(net.gen.p_mw.iloc[net.gen.bus.values.tolist().index(b)]) / base \
                 if b in list(net.gen.bus.values) else 0.0
    for k, b in enumerate(gen_buses):
        if b in list(net.gen.bus.values):
            idx = net.gen.bus.values.tolist().index(b)
            Q_solved[k] = float(net.res_gen.q_mvar.iloc[idx]) / base
        elif b == slack_bus:
            P_m[k] = float(net.res_ext_grid.p_mw.iloc[0]) / base
            Q_solved[k] = float(net.res_ext_grid.q_mvar.iloc[0]) / base

    # Recover internal voltages: E' = V_t + j*x'd*I_g.
    Vt = np.array([vm[b] * np.exp(1j * np.deg2rad(net.res_bus.va_degree.iloc[b])) for b in gen_buses])
    Sg = P_m + 1j * Q_solved
    Ig = np.conj(Sg / Vt)
    E_int = Vt + 1j * xd * Ig
    E = np.abs(E_int)
    delta_eq = np.angle(E_int)

    # Dynamic parameters: published system-base values, or defaults H=3+5*P_g, x'd=0.1, D=2.0.
    if H is None:
        H = np.array([3.0 + 5.0 * max(p, 0.0) for p in P_m])
    else:
        H = np.asarray(H, dtype=float).copy()
    if D is None:
        D = np.full(n_gen, 2.0)
    else:
        D = np.asarray(D, dtype=float).copy()
    if damping_override is not None:
        D = np.full(n_gen, float(damping_override))

    return Y_G, H, D, P_m, E, n_gen, delta_eq


# def _rebuild_ybus(net):
#     """Fallback Y_bus reconstruction that ignores transformer taps."""
#     w_s = 2.0 * np.pi * 60.0
#     n_bus = len(net.bus)
#     Y = np.zeros((n_bus, n_bus), dtype=complex)
#     for _, r in net.line.iterrows():
#         fb, tb = int(r.from_bus), int(r.to_bus)
#         z = r.r_ohm_per_km * r.length_km + 1j * r.x_ohm_per_km * r.length_km
#         y = 1.0 / z if abs(z) > 1e-12 else 0
#         b = r.c_nf_per_km * r.length_km * 1e-9 * w_s
#         Y[fb, fb] += y + 1j * b / 2
#         Y[tb, tb] += y + 1j * b / 2
#         Y[fb, tb] -= y
#         Y[tb, fb] -= y
#     for _, r in net.trafo.iterrows():
#         fb, tb = int(r.hv_bus), int(r.lv_bus)
#         y = 1.0 / (r.vkr_percent / 100 + 1j * r.vk_percent / 100) \
#             if abs(r.vkr_percent + 1j * r.vk_percent) > 1e-12 else 0
#         Y[fb, fb] += y
#         Y[tb, tb] += y
#         Y[fb, tb] -= y
#         Y[tb, fb] -= y
#     return Y


# ══════════════════════════════════════════════════════════════════════════════
# Embedded Athay 1979 network (v5, unchanged).
# ══════════════════════════════════════════════════════════════════════════════

_ATH79_BUS = [
    (1, 1.0393836, -13.536602), (2, 1.0484941, -9.7852666),
    (3, 1.0307077, -12.276384), (4, 1.00446, -12.626734),
    (5, 1.0060063, -11.192339), (6, 1.0082256, -10.40833),
    (7, 0.99839728, -12.755626), (8, 0.99787232, -13.335844),
    (9, 1.038332, -14.178442), (10, 1.0178431, -8.170875),
    (11, 1.0133858, -8.9369663), (12, 1.000815, -8.9988236),
    (13, 1.014923, -8.9299272), (14, 1.012319, -10.715295),
    (15, 1.0161854, -11.345399), (16, 1.0325203, -10.033348),
    (17, 1.0342365, -11.116436), (18, 1.0315726, -11.986168),
    (19, 1.0501068, -5.4100729), (20, 0.99101054, -6.8211783),
    (21, 1.0323192, -7.6287461), (22, 1.0501427, -3.1831199),
    (23, 1.0451451, -3.3812763), (24, 1.038001, -9.9137585),
    (25, 1.0576827, -8.3692354), (26, 1.0525613, -9.4387696),
    (27, 1.0383449, -11.362152), (28, 1.0503737, -5.9283592),
    (29, 1.0501149, -3.1698741), (30, 1.0499, -7.3704746),
    (31, 0.9820, 0.0), (32, 0.9841, -0.1884374),
    (33, 0.9972, -0.19317445), (34, 1.0123, -1.631119),
    (35, 1.0494, 1.7765069), (36, 1.0636, 4.4684374),
    (37, 1.0275, -1.5828988), (38, 1.0265, 3.8928177),
    (39, 1.0300, -14.535256),
]
_ATH79_GEN = [
    (30, 250.0, 161.762), (31, 677.871, 221.574), (32, 650.0, 206.965),
    (33, 632.0, 108.293), (34, 508.0, 166.688), (35, 650.0, 210.661),
    (36, 560.0, 100.165), (37, 540.0, -1.36945), (38, 830.0, 21.7327),
    (39, 1000.0, 78.4674),
]
_ATH79_LOAD = [
    (1, 97.6, 44.2), (2, 0.0, 0.0), (3, 322.0, 2.4), (4, 500.0, 184.0),
    (5, 0.0, 0.0), (6, 0.0, 0.0), (7, 233.8, 84.0), (8, 522.0, 176.6),
    (9, 6.5, -66.6), (10, 0.0, 0.0), (11, 0.0, 0.0), (12, 8.53, 88.0),
    (13, 0.0, 0.0), (14, 0.0, 0.0), (15, 320.0, 153.0), (16, 329.0, 32.3),
    (17, 0.0, 0.0), (18, 158.0, 30.0), (19, 0.0, 0.0), (20, 680.0, 103.0),
    (21, 274.0, 115.0), (22, 0.0, 0.0), (23, 247.5, 84.6), (24, 308.6, -92.2),
    (25, 224.0, 47.2), (26, 139.0, 17.0), (27, 281.0, 75.5), (28, 206.0, 27.6),
    (29, 283.5, 26.9), (30, 0.0, 0.0), (31, 9.2, 4.6), (32, 0.0, 0.0),
    (33, 0.0, 0.0), (34, 0.0, 0.0), (35, 0.0, 0.0), (36, 0.0, 0.0),
    (37, 0.0, 0.0), (38, 0.0, 0.0), (39, 1104.0, 250.0),
]
_ATH79_H = [42.0, 30.3, 35.8, 28.6, 26.0, 34.8, 26.4, 24.3, 34.5, 500.0]
_ATH79_XD = [0.0310, 0.0697, 0.0531, 0.0436, 0.1320,
             0.0500, 0.0490, 0.0570, 0.0570, 0.0060]
_ATH79_BRANCH = [
    (1, 2, 0.0035, 0.0411, 0.6987, 0.0), (1, 39, 0.001, 0.025, 0.75, 0.0),
    (2, 3, 0.0013, 0.0151, 0.2572, 0.0), (2, 25, 0.007, 0.0086, 0.146, 0.0),
    (2, 30, 0.0, 0.0181, 0.0, 1.025), (3, 4, 0.0013, 0.0213, 0.2214, 0.0),
    (3, 18, 0.0011, 0.0133, 0.2138, 0.0), (4, 5, 0.0008, 0.0128, 0.1342, 0.0),
    (4, 14, 0.0008, 0.0129, 0.1382, 0.0), (5, 6, 0.0002, 0.0026, 0.0434, 0.0),
    (5, 8, 0.0008, 0.0112, 0.1476, 0.0), (6, 7, 0.0006, 0.0092, 0.113, 0.0),
    (6, 11, 0.0007, 0.0082, 0.1389, 0.0), (6, 31, 0.0, 0.025, 0.0, 1.07),
    (7, 8, 0.0004, 0.0046, 0.078, 0.0), (8, 9, 0.0023, 0.0363, 0.3804, 0.0),
    (9, 39, 0.001, 0.025, 1.2, 0.0), (10, 11, 0.0004, 0.0043, 0.0729, 0.0),
    (10, 13, 0.0004, 0.0043, 0.0729, 0.0), (10, 32, 0.0, 0.02, 0.0, 1.07),
    (12, 11, 0.0016, 0.0435, 0.0, 1.006), (12, 13, 0.0016, 0.0435, 0.0, 1.006),
    (13, 14, 0.0009, 0.0101, 0.1723, 0.0), (14, 15, 0.0018, 0.0217, 0.366, 0.0),
    (15, 16, 0.0009, 0.0094, 0.171, 0.0), (16, 17, 0.0007, 0.0089, 0.1342, 0.0),
    (16, 19, 0.0016, 0.0195, 0.304, 0.0), (16, 21, 0.0008, 0.0135, 0.2548, 0.0),
    (16, 24, 0.0003, 0.0059, 0.068, 0.0), (17, 18, 0.0007, 0.0082, 0.1319, 0.0),
    (17, 27, 0.0013, 0.0173, 0.3216, 0.0), (19, 20, 0.0007, 0.0138, 0.0, 1.06),
    (19, 33, 0.0007, 0.0142, 0.0, 1.07), (20, 34, 0.0009, 0.018, 0.0, 1.009),
    (21, 22, 0.0008, 0.014, 0.2565, 0.0), (22, 23, 0.0006, 0.0096, 0.1846, 0.0),
    (22, 35, 0.0, 0.0143, 0.0, 1.025), (23, 24, 0.0022, 0.035, 0.361, 0.0),
    (23, 36, 0.0005, 0.0272, 0.0, 1.0), (25, 26, 0.0032, 0.0323, 0.531, 0.0),
    (25, 37, 0.0006, 0.0232, 0.0, 1.025), (26, 27, 0.0014, 0.0147, 0.2396, 0.0),
    (26, 28, 0.0043, 0.0474, 0.7802, 0.0), (26, 29, 0.0057, 0.0625, 1.029, 0.0),
    (28, 29, 0.0014, 0.0151, 0.249, 0.0), (29, 38, 0.0008, 0.0156, 0.0, 1.025),
]
_ATH79_BASE_MVA = 100.0


def _build_ath79_ybus():
    n_bus = 39
    Y = np.zeros((n_bus, n_bus), dtype=complex)
    for fb, tb, r, x, b, ratio in _ATH79_BRANCH:
        y = 1.0 / (r + 1j * x)
        t = ratio if ratio > 1e-12 else 1.0
        ysh = 1j * b / 2.0
        f, tt = fb - 1, tb - 1
        Y[f, f] += (y + ysh) / t**2
        Y[tt, tt] += y + ysh
        Y[f, tt] -= y / t
        Y[tt, f] -= y / t
    return Y


def _get_case39_athay79_params(damping=0.0):
    """Athay 1979 / Pai 1989 IEEE 39-bus model with the complete embedded network (v5)."""
    n_gen = 10
    Y_bus = _build_ath79_ybus()
    for b, pd, qd in _ATH79_LOAD:
        if pd == 0.0 and qd == 0.0:
            continue
        k = b - 1
        y_load = (pd - 1j * qd) / (_ATH79_BASE_MVA * abs(_ATH79_BUS[b - 1][1])**2)
        Y_bus[k, k] += y_load
    Y_aug = np.zeros((39 + n_gen, 39 + n_gen), dtype=complex)
    Y_aug[:39, :39] = Y_bus
    for k in range(n_gen):
        y_mach = 1.0 / (1j * _ATH79_XD[k])
        tb = int(_ATH79_GEN[k][0]) - 1
        ib = 39 + k
        Y_aug[tb, tb] += y_mach
        Y_aug[ib, ib] += y_mach
        Y_aug[tb, ib] -= y_mach
        Y_aug[ib, tb] -= y_mach
    internal = np.arange(39, 39 + n_gen)
    reduced = np.setdiff1d(np.arange(39 + n_gen), internal)
    Y_GG = Y_aug[np.ix_(internal, internal)]
    Y_GL = Y_aug[np.ix_(internal, reduced)]
    Y_LG = Y_aug[np.ix_(reduced, internal)]
    Y_LL = Y_aug[np.ix_(reduced, reduced)]
    try:
        Y_G = Y_GG - Y_GL @ np.linalg.solve(Y_LL, Y_LG)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("Kron reduction failed: singular eliminated-node matrix") from exc

    bus_all = {b: (vm, va) for b, vm, va in _ATH79_BUS}
    gen_bus_idx = [b for b, _, _ in _ATH79_GEN]
    Vm = np.array([bus_all[b][0] for b in gen_bus_idx])
    Va = np.array([bus_all[b][1] for b in gen_bus_idx])
    Vt = Vm * np.exp(1j * np.deg2rad(Va))
    Pg = np.array([pg for _, pg, _ in _ATH79_GEN]) / _ATH79_BASE_MVA
    Qg = np.array([qg for _, _, qg in _ATH79_GEN]) / _ATH79_BASE_MVA
    Sg = Pg + 1j * Qg
    Ig = np.conj(Sg / Vt)
    E_int = Vt + 1j * np.asarray(_ATH79_XD) * Ig
    E = np.abs(E_int)
    delta_eq = np.angle(E_int)
    H = np.array(_ATH79_H)
    D = np.full(n_gen, float(damping))
    P_m = Pg
    return Y_G, H, D, P_m, E, n_gen, delta_eq


def _get_case39_legacy_params():
    """Legacy v4: manually specified 13-branch Y_G for case39."""
    n_gen = 10
    H = np.array([42.0, 30.3, 35.8, 28.6, 26.0, 34.8, 26.4, 24.3, 34.5, 42.0])
    E = np.array([1.030, 1.020, 1.010, 1.015, 1.008, 1.012, 1.005, 1.010, 1.040, 1.035])
    D = np.full(n_gen, 0.5)
    G, B = np.zeros((n_gen, n_gen)), np.zeros((n_gen, n_gen))
    g_self = [0.058, 0.064, 0.059, 0.052, 0.055, 0.060, 0.050, 0.048, 0.045, 0.055]
    b_self = [-2.25, -2.09, -2.30, -2.15, -2.19, -2.27, -2.11, -2.07, -2.01, -2.18]
    for i in range(n_gen):
        G[i, i], B[i, i] = g_self[i], b_self[i]
    for i, j, gij, bij in [
        (0, 1, 0.008, 0.040), (0, 8, 0.005, 0.036), (1, 2, 0.007, 0.038),
        (2, 3, 0.009, 0.045), (2, 4, 0.006, 0.033), (3, 4, 0.010, 0.050),
        (3, 5, 0.005, 0.028), (4, 6, 0.007, 0.035), (5, 6, 0.011, 0.052),
        (6, 7, 0.008, 0.043), (7, 8, 0.009, 0.048), (8, 9, 0.006, 0.037), (0, 9, 0.004, 0.022)]:
        G[i, j] = G[j, i] = gij
        B[i, j] = B[j, i] = bij
    Y_G = G + 1j * B
    delta_eq = np.array([0.25, 0.18, 0.20, 0.15, 0.12, 0.18, 0.14, 0.10, 0.22, -0.05])
    P_m = _compute_pe(delta_eq, Y_G, E)
    return Y_G, H, D, P_m, E, n_gen, delta_eq


def _get_case68_params():
    """16-machine 68-bus synthetic Y_G (identical in v4/v5)."""
    n_gen = 16
    rng = np.random.RandomState(68)
    H = np.array([23.64, 6.40, 7.16, 5.72, 5.20, 6.96, 5.28, 4.86, 6.90,
                  8.40, 17.00, 13.80, 7.20, 50.00, 30.00, 40.00])
    E = np.array([1.045, 0.980, 1.010, 1.020, 1.030, 1.025, 1.015, 1.010,
                  1.035, 0.990, 1.050, 1.040, 1.020, 0.960, 1.030, 1.010])
    D = np.full(n_gen, 0.5)
    G, B = np.zeros((n_gen, n_gen)), np.zeros((n_gen, n_gen))
    for i in range(n_gen):
        G[i, i], B[i, i] = rng.uniform(0.001, 0.005), -rng.uniform(1.5, 4.5)
    areas = [[0, 1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15]]
    def _same(i, j):
        return any(i in a and j in a for a in areas)
    for i in range(n_gen):
        for j in range(i + 1, n_gen):
            gij, bij = (rng.uniform(0.003, 0.015), rng.uniform(0.20, 0.80)) \
                       if _same(i, j) else \
                       (rng.uniform(0.0005, 0.003), rng.uniform(0.03, 0.18))
            G[i, j] = G[j, i] = gij
            B[i, j] = B[j, i] = bij
    Y_G = G + 1j * B
    delta_eq = np.array([0.30, 0.22, 0.25, 0.20, 0.18, 0.24, 0.19, 0.16, 0.28,
                         -0.05, -0.12, -0.08, -0.15, -0.02, 0.05, -0.10])
    P_m = _compute_pe(delta_eq, Y_G, E)
    return Y_G, H, D, P_m, E, n_gen, delta_eq


def _get_case145_params():
    """50-machine 145-bus synthetic Y_G (identical in v4/v5)."""
    n_gen = 50
    rng = np.random.RandomState(42)
    H = rng.uniform(3.0, 8.0, n_gen)
    E = rng.uniform(0.95, 1.10, n_gen)
    D = np.full(n_gen, 0.5)
    G, B = np.zeros((n_gen, n_gen)), np.zeros((n_gen, n_gen))
    for i in range(n_gen):
        G[i, i], B[i, i] = rng.uniform(0.01, 0.10), -rng.uniform(1.0, 5.0)
    for i in range(n_gen):
        for j in range(i + 1, min(i + 4, n_gen)):
            if rng.rand() < 0.6:
                y = rng.uniform(0.001, 0.02) + 1j * rng.uniform(0.01, 0.15)
                G[i, j] = G[j, i] = np.real(y)
                B[i, j] = B[j, i] = np.imag(y)
    Y_G = G + 1j * B
    delta_eq = rng.uniform(-0.3, 0.3, n_gen)
    delta_eq[0] = 0.0
    P_m = _compute_pe(delta_eq, Y_G, E)
    return Y_G, H, D, P_m, E, n_gen, delta_eq


def _build_ybus_from_pu(n_bus, lines, load_shunts=None):
    """Build admittance from (f,t,r,x,b_total,tap); taps are at the from side, as in PST/MATPOWER."""
    Y = np.zeros((n_bus, n_bus), dtype=complex)
    for f, t, r, x, b, tap in lines:
        y = 1.0 / (r + 1j * x)
        tr = tap if tap > 1e-12 else 1.0
        ysh = 1j * b / 2.0
        Y[f - 1, f - 1] += (y + ysh) / tr**2
        Y[t - 1, t - 1] += y + ysh
        Y[f - 1, t - 1] -= y / tr
        Y[t - 1, f - 1] -= y / tr
    if load_shunts is not None:
        for k, yl in enumerate(load_shunts):
            Y[k, k] += yl
    return Y


def _solve_power_flow(n_bus, Y, bus_data, tol=1e-11, max_iter=60):
    """Polar Newton-Raphson load flow. bus_data: list of (idx, Vm, Pg, Pd, Qd, type).

    type: 1=slack, 2=PV (fixed Vm, specified P), 3=PQ. Return complex arrays (V, S_inj).

    Update theta <- theta+dtheta and V <- V*(1+dv), where dv=deltaV/V; use d/dlnV Jacobian columns.
    Standard formulas use G=Re(Y), B=Im(Y), theta_ij=theta_i-theta_j and Vi=abs(V_i).
      dP/dθ:   diag −Q_i−B_ii·Vi²        off  ViVj(G sinθij − B cosθij)
      dP/dlnV: diag  P_i+G_ii·Vi²        off  ViVj(G cosθij + B sinθij)
      dQ/dθ:   diag  P_i−G_ii·Vi²        off −ViVj(G cosθij + B sinθij)
      dQ/dlnV: diag  Q_i−B_ii·Vi²        off  ViVj(G sinθij − B cosθij)
    """
    V = np.ones(n_bus, dtype=complex)
    P_spec = np.zeros(n_bus)
    for idx, vm, pg, pd, qd, ty in bus_data:
        V[idx] = vm
        P_spec[idx] = pg - pd
    is_pq = np.array([ty == 3 for _, _, _, _, _, ty in bus_data], dtype=bool)
    q_spec = np.zeros(n_bus)
    for idx, vm, pg, pd, qd, ty in bus_data:
        if ty == 3:
            q_spec[idx] = -qd
    slack = [i for i, (idx, vm, pg, pd, qd, ty) in enumerate(bus_data) if ty == 1][0]

    free = [i for i in range(n_bus) if i != slack]
    p_rows = free
    q_rows = [i for i in free if is_pq[i]]
    n_p = len(p_rows)
    n_q = len(q_rows)

    for _ in range(max_iter):
        I = Y @ V
        S = V * np.conj(I)
        dP = P_spec[p_rows] - S[p_rows].real
        dQ = q_spec[q_rows] - S[q_rows].imag
        if max(np.max(np.abs(dP)), np.max(np.abs(dQ))) < tol:
            break
        ang = np.angle(V)
        mag = np.abs(V)
        G = Y.real
        B = Y.imag
        J = np.zeros((n_p + n_q, n_p + n_q))
        for a, i in enumerate(p_rows):
            for b_, j in enumerate(p_rows):
                if i == j:
                    J[a, b_] = -S[i].imag - mag[i]**2 * B[i, i]
                else:
                    J[a, b_] = mag[i] * mag[j] * (G[i, j] * np.sin(ang[i] - ang[j])
                                                  - B[i, j] * np.cos(ang[i] - ang[j]))
        for a, i in enumerate(p_rows):
            for b_, j in enumerate(q_rows):
                if i == j:
                    J[a, n_p + b_] = S[i].real + mag[i]**2 * G[i, i]
                else:
                    J[a, n_p + b_] = mag[i] * mag[j] * (G[i, j] * np.cos(ang[i] - ang[j])
                                                        + B[i, j] * np.sin(ang[i] - ang[j]))
        for a, i in enumerate(q_rows):
            for b_, j in enumerate(p_rows):
                if i == j:
                    J[n_p + a, b_] = S[i].real - mag[i]**2 * G[i, i]
                else:
                    J[n_p + a, b_] = -mag[i] * mag[j] * (G[i, j] * np.cos(ang[i] - ang[j])
                                                         + B[i, j] * np.sin(ang[i] - ang[j]))
        for a, i in enumerate(q_rows):
            for b_, j in enumerate(q_rows):
                if i == j:
                    J[n_p + a, n_p + b_] = S[i].imag - mag[i]**2 * B[i, i]
                else:
                    J[n_p + a, n_p + b_] = mag[i] * mag[j] * (G[i, j] * np.sin(ang[i] - ang[j])
                                                              - B[i, j] * np.cos(ang[i] - ang[j]))
        dx = np.linalg.solve(J, np.concatenate([dP, dQ]))
        for a, i in enumerate(p_rows):
            V[i] *= np.exp(1j * dx[a])
        for a, i in enumerate(q_rows):
            V[i] *= (1.0 + dx[n_p + a])
    else:
        raise RuntimeError('Newton-Raphson load flow did not converge')

    S = V * np.conj(Y @ V)
    S_inj = np.zeros(n_bus, dtype=complex)
    for idx, vm, pg, pd, qd, ty in bus_data:
        if ty == 1:
            S_inj[idx] = S[idx]                      # Slack: solved injection.
        elif ty == 2:
            S_inj[idx] = (pg - pd) + 1j * S[idx].imag
        else:
            S_inj[idx] = S[idx]
    return V, S_inj


def _get_case68_pst_params(damping=0.0):
    """IEEE 68-bus 16-machine NETS-NYPS network embedded from PST data16m.m.

    - Solve load flow with Newton-Raphson; PST V/theta values are initial guesses.
    - Convert loads to impedance, then Kron-reduce to internal nodes through x'd.
    - Convert machine-base H/x'd from mac_con to the 100 MVA system base:
        H = [42, 30.2, ..., 92.3, 496, 300, 300, 450] s
        (m13/m16 use 200 MVA: 248/225 -> 496/450).
    - D=0 in the classical model (d_o=0); --damping can override it.
    """
    n_bus = 68
    n_gen = 16
    base = 100.0

    gen_bus_rows = [(b, vm, pg, pd, qd, ty) for b, vm, pg, pd, qd, ty in _PST68_BUS if ty in (1, 2)]
    gen_buses = [b - 1 for b, _, _, _, _, _ in gen_bus_rows]          # 0-indexed
    slack_bus = [b - 1 for b, _, _, _, _, ty in _PST68_BUS if ty == 1][0]

    # Load flow.
    bus_data = [(b - 1, vm, pg, pd, qd, ty) for b, vm, pg, pd, qd, ty in _PST68_BUS]
    Y_bus = _build_ybus_from_pu(n_bus, _PST68_LINE)
    V_sol, S_inj = _solve_power_flow(n_bus, Y_bus, bus_data)
    vm_all = np.abs(V_sol)

    # Impedance loads at the solved point; _PST68_BUS loads are already per-unit.
    load_shunts = np.zeros(n_bus, dtype=complex)
    for b, vm, pg, pd, qd, ty in _PST68_BUS:
        if pd != 0.0 or qd != 0.0:
            load_shunts[b - 1] = (pd - 1j * qd) / (vm_all[b - 1]**2)
    Y_bus = _build_ybus_from_pu(n_bus, _PST68_LINE, load_shunts)

    # Internal-node reduction.
    xd = np.array([xd_pu * mva / base for _, mva, xd_pu, _, _ in _PST68_MAC])
    H = np.array([h * mva / base for _, mva, _, h, _ in _PST68_MAC])
    D = np.zeros(n_gen) if damping == 0.0 else np.full(n_gen, float(damping))
    Y_aug = np.zeros((n_bus + n_gen, n_bus + n_gen), dtype=complex)
    Y_aug[:n_bus, :n_bus] = Y_bus
    for k in range(n_gen):
        y_mach = 1.0 / (1j * xd[k])
        tb = gen_buses[k]
        ib = n_bus + k
        Y_aug[tb, tb] += y_mach
        Y_aug[ib, ib] += y_mach
        Y_aug[tb, ib] -= y_mach
        Y_aug[ib, tb] -= y_mach
    internal = np.arange(n_bus, n_bus + n_gen)
    reduced = np.setdiff1d(np.arange(n_bus + n_gen), internal)
    Y_GG = Y_aug[np.ix_(internal, internal)]
    Y_GL = Y_aug[np.ix_(internal, reduced)]
    Y_LG = Y_aug[np.ix_(reduced, internal)]
    Y_LL = Y_aug[np.ix_(reduced, reduced)]
    try:
        Y_G = Y_GG - Y_GL @ np.linalg.solve(Y_LL, Y_LG)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("Kron reduction failed: singular eliminated-node matrix") from exc

    # Recover E' = V_t + j*x'd*I_g using solved Q.
    Vt = V_sol[gen_buses]
    P_m = np.array([S_inj[b].real for b in gen_buses])
    Q_solved = np.array([S_inj[b].imag for b in gen_buses])
    Sg = P_m + 1j * Q_solved
    Ig = np.conj(Sg / Vt)
    E_int = Vt + 1j * xd * Ig
    E = np.abs(E_int)
    delta_eq = np.angle(E_int)

    return Y_G, H, D, P_m, E, n_gen, delta_eq


# PST data2a.m: embedded Kundur two-area four-machine network.
# Source: PST (Power System Toolbox), pdata/data2a.m, "Two Area Test Case";
# Kundur, Power System Stability and Control (1994), Chapter 12.
# Textbook schedule P_m=[7.0,7.0,7.16,7.16] pu (700/700/716/716 MW).
# H=6.5/6.5/6.175/6.175 s on the commonly used 100 MVA base; x'd=0.3 pu.
# D=0 in the classical model (PST d_o=0).
# Bus101 is a synchronous condenser (PV, P=0, V=1.05); convert it to impedance after load flow.

_KUNDUR_BUS = [
    # (num, Vm_set, Pg_pu, Pd_pu, Qd_pu, type)  type: 1=slack, 2=PV, 3=PQ
    (1, 1.03, 7.0, 0.0, 0.0, 1),
    (2, 1.01, 7.0, 0.0, 0.0, 2),
    (3, 1.0, 0.0, 0.0, 0.0, 3),
    (4, 1.0, 0.0, 9.76, 1.0, 3),
    (10, 1.0, 0.0, 0.0, 0.0, 3),
    (11, 1.03, 7.16, 0.0, 0.0, 2),
    (12, 1.01, 7.0, 0.0, 0.0, 2),
    (13, 1.0, 0.0, 0.0, 0.0, 3),
    (14, 1.0, 0.0, 17.67, 1.0, 3),
    (20, 1.0, 0.0, 0.0, 0.0, 3),
    (101, 1.05, 0.0, 0.0, 0.0, 2),   # Synchronous condenser (SVC), P=0.
    (110, 1.0, 0.0, 0.0, 0.0, 3),
    (120, 1.0, 0.0, 0.0, 0.0, 3),
]

_KUNDUR_LINE = [
    # (from, to, r_pu, x_pu, b_total_pu, tap)
    (1, 10, 0.0, 0.0167, 0.0, 1.0), (2, 20, 0.0, 0.0167, 0.0, 1.0),
    (3, 4, 0.0, 0.005, 0.0, 1.0), (3, 20, 0.001, 0.01, 0.0175, 1.0),
    (3, 101, 0.011, 0.11, 0.1925, 1.0), (3, 101, 0.011, 0.11, 0.1925, 1.0),
    (10, 20, 0.0025, 0.025, 0.0437, 1.0), (11, 110, 0.0, 0.0167, 0.0, 1.0),
    (12, 120, 0.0, 0.0167, 0.0, 1.0), (13, 14, 0.0, 0.005, 0.0, 1.0),
    (13, 101, 0.011, 0.11, 0.1925, 1.0), (13, 101, 0.011, 0.11, 0.1925, 1.0),
    (13, 120, 0.001, 0.01, 0.0175, 1.0), (110, 120, 0.0025, 0.025, 0.0437, 1.0),
]

# mac: (bus, x'd_pu, H_s); all are 900 MVA machines with published system-base x'd/H.
_KUNDUR_MAC = [(1, 0.3, 6.5), (2, 0.3, 6.5), (11, 0.3, 6.175), (12, 0.3, 6.175)]

# Textbook schedule: gen1@bus1 (slack), gen2@bus2, gen3@bus11, gen4@bus12.
_KUNDUR_PM_BOOK = [7.0, 7.0, 7.16, 7.16]


def _get_case4_pst_params(damping=0.0):
    """Kundur two-area four-machine model: embedded PST data2a.m with textbook dispatch.

    - Solve Newton-Raphson load flow including condenser bus101.
    - Convert loads/condenser to impedance and Kron-reduce through x'd, preserving equilibrium.
    - Textbook P_m=[7.0,7.0,7.16,7.16]; slack uses solved power, approximately 7.0.
    - H=[6.5,6.5,6.175,6.175], x'd=0.3, D=0 (classical model).
    """
    # Renumber only the 13 connected buses from sparse source indices 1..120.
    bus_nums = sorted({b for b, _, _, _, _, _ in _KUNDUR_BUS})
    n_bus = len(bus_nums)
    n_gen = 4
    base = 100.0
    renum = {b: i for i, b in enumerate(bus_nums)}

    mach_buses = [renum[b] for b, _, _ in _KUNDUR_MAC]  # [bus1, bus2, bus11, bus12]
    slack_bus = renum[1]

    # PV: four generators (textbook P except slack) and condenser101 (P=0); all others PQ.
    bus_data = []
    for b in bus_nums:
        vm0, pg, pd, qd, ty = 1.0, 0.0, 0.0, 0.0, 3
        for row in _KUNDUR_BUS:
            if row[0] == b:
                vm0, pg, pd, qd, ty = row[1], row[2], row[3], row[4], row[5]
        if b in [m for m, _, _ in _KUNDUR_MAC]:
            k = [m for m, _, _ in _KUNDUR_MAC].index(b)
            if b == 1:
                ty = 1  # Slack P is determined by load flow.
            else:
                pg = _KUNDUR_PM_BOOK[k]
                ty = 2
        bus_data.append((renum[b], vm0, pg, pd, qd, ty))
    # _build_ybus_from_pu expects one-based bus numbers (f-1/t-1); add one after renumbering.
    lines = [(renum[f] + 1, renum[t] + 1, r, x, b, tap)
             for f, t, r, x, b, tap in _KUNDUR_LINE]
    Y_bus = _build_ybus_from_pu(n_bus, lines)
    V_sol, S_inj = _solve_power_flow(n_bus, Y_bus, bus_data)
    vm_all = np.abs(V_sol)

    # Convert loads to impedance.
    for b, vm, pg, pd, qd, ty in _KUNDUR_BUS:
        if pd != 0.0 or qd != 0.0:
            Y_bus[renum[b], renum[b]] += (pd - 1j * qd) / vm_all[renum[b]]**2
    # Condenser101 solved Q is injection +j*q; equivalent admittance y=+j*q/abs(V)**2.
    # Sign: injected current conj(S/V)=-j*q*V/abs(V)**2, so y*V=-I.
    q_svc = S_inj[renum[101]].imag
    if abs(q_svc) > 1e-9:
        # Y_bus[renum[101], renum[101]] += +1j * q_svc / vm_all[renum[101]]**2
        Y_bus[renum[101], renum[101]] += -1j * q_svc / vm_all[renum[101]] ** 2
    # Internal-node reduction through x'd.
    xd = np.array([xd_pu for _, xd_pu, _ in _KUNDUR_MAC])
    H = np.array([h for _, _, h in _KUNDUR_MAC])
    D = np.zeros(n_gen) if damping == 0.0 else np.full(n_gen, float(damping))
    Y_aug = np.zeros((n_bus + n_gen, n_bus + n_gen), dtype=complex)
    Y_aug[:n_bus, :n_bus] = Y_bus
    for k in range(n_gen):
        y_mach = 1.0 / (1j * xd[k])
        tb = mach_buses[k]
        ib = n_bus + k
        Y_aug[tb, tb] += y_mach
        Y_aug[ib, ib] += y_mach
        Y_aug[tb, ib] -= y_mach
        Y_aug[ib, tb] -= y_mach
    internal = np.arange(n_bus, n_bus + n_gen)
    reduced = np.setdiff1d(np.arange(n_bus + n_gen), internal)
    Y_GG = Y_aug[np.ix_(internal, internal)]
    Y_GL = Y_aug[np.ix_(internal, reduced)]
    Y_LG = Y_aug[np.ix_(reduced, internal)]
    Y_LL = Y_aug[np.ix_(reduced, reduced)]
    try:
        Y_G = Y_GG - Y_GL @ np.linalg.solve(Y_LL, Y_LG)
    except np.linalg.LinAlgError as exc:
        raise RuntimeError("Kron reduction failed: singular eliminated-node matrix") from exc

    # Recover E' = V_t+j*x'd*I_g, using solved slack P.
    Vt = V_sol[mach_buses]
    P_m = np.array(_KUNDUR_PM_BOOK, dtype=float)
    P_m[0] = S_inj[slack_bus].real  # Solved slack injection (approximately textbook 7.0).
    Q_solved = np.array([S_inj[b].imag for b in mach_buses])
    Sg = P_m + 1j * Q_solved
    Ig = np.conj(Sg / Vt)
    E_int = Vt + 1j * xd * Ig
    E = np.abs(E_int)
    delta_eq = np.angle(E_int)

    return Y_G, H, D, P_m, E, n_gen, delta_eq


# Unified system registry: the single parameter source.
SYSTEM_SPECS = {
# Three-machine Anderson & Fouad case: pandapower case9 network and textbook-type dynamic parameters.
    '9': SystemSpec(
        key='9', name='IEEE 3-machine 9-bus classical reduced benchmark',
        n_gen=3, kind='pandapower',
        source='pandapower case9 network + Anderson-Fouad-type H/xd; custom default D=50; not verified exact textbook operating point',
        pp_case='case9',
        H=np.array([23.64, 6.4, 3.01]),
        xd_sys=np.array([0.0608, 0.1198, 0.1813]),
        # D=np.zeros(3),
        D=np.array([50.0, 50.0, 50.0]),  # D_i=50 as specified in Ping Zuowei, PhD thesis, Section 3.4.1.
        dyn_buses=[1, 2, 3],
        machine_order=[2, 0, 1]),
    '9legacy': SystemSpec(
        key='9legacy', name='IEEE 3-machine 9-bus (v4 legacy: self-consistent P_m)',
        n_gen=3, kind='textbook',
        source='v4/v5 legacy: textbook Kron-reduced Y_G and self-consistent P_m (not textbook dispatch)',
        factory=_get_case9_params),
    '4': SystemSpec(
        key='4', name='Kundur 2-area 4-machine (PST data2a.m textbook dispatch)',
        n_gen=4, kind='pst4',
        source=('Embedded PST pdata/data2a.m network (Two Area Test Case, Kundur 1994 Chapter 12); '
                'P_m=textbook dispatch [7.0,7.0,7.16,7.16] pu; H=[6.5,6.5,6.175,6.175] s; '
                "x'd=0.3 pu, D=0 (classical model); solved load flow with impedance loads/condenser"),
        factory=lambda: _get_case4_pst_params(damping=DAMPING_OVERRIDE)),
    '4legacy': SystemSpec(
        key='4legacy', name='Kundur 2-area 4-machine (v4 legacy: self-consistent P_m)',
        n_gen=4, kind='textbook',
        source='v4/v5 legacy: hard-coded textbook Y_G and self-consistent P_m (not textbook dispatch)',
        factory=_get_kundur_4a_params),
    '14': SystemSpec(
        key='14', name='IEEE 5-machine 14-bus', n_gen=5, kind='pandapower',
        source='pandapower case14 network + KIOS machine parameters converted to 100 MVA, consistent voltage-base assumption; classical reduced hybrid model',
        pp_case='case14', H=_KIOS14_H, xd_sys=_KIOS14_XD, D=_KIOS14_D,
        dyn_buses=[1, 2, 3, 6, 8]),
    '30': SystemSpec(
        key='30', name='IEEE 6-machine 30-bus', n_gen=6, kind='pandapower',
        source='pandapower case30 network and KIOS published dynamic parameters mapped by generation rank',
        pp_case='case30', H=_KIOS30_H, xd_sys=_KIOS30_XD, D=_KIOS30_D,
        dyn_buses=[1, 2, 13, 27, 22, 23]),
    '57': SystemSpec(
        key='57', name='IEEE 7-machine 57-bus', n_gen=7, kind='pandapower',
        source='pandapower case57 network + KIOS machine parameters converted to 100 MVA, consistent voltage-base assumption; classical reduced hybrid model',
        pp_case='case57', H=_KIOS57_H, xd_sys=_KIOS57_XD, D=_KIOS57_D,
        dyn_buses=[1, 2, 3, 6, 8, 9, 12]),

    # '39': SystemSpec(
    #     key='39', name='IEEE 10-machine 39-bus New England (Athay 1979 / Pai 1989)',
    #     n_gen=10, kind='athay79',
    #     source='Embedded solved MATPOWER case39 load flow; H/xd from Pai 1989 Appendix A; P_m=scheduled dispatch',
    #     embedded=_get_case39_athay79_params),
    '39': SystemSpec(
        key='39', name='IEEE 10-machine 39-bus New England (Athay 1979 / Pai 1989)',
        n_gen=10, kind='athay79',
        source='Embedded solved MATPOWER case39 load flow; H/xd from Pai 1989 Appendix A; '
               'P_m=scheduled dispatch; default D=0 (undamped classical model); --damping explicitly overrides it',
        embedded=lambda damping=0.0: _get_case39_athay79_params(
            damping=(0.0 if damping == 0.0 else damping))),    # Preserve the explicit damping override.
    '39legacy': SystemSpec(
        key='39legacy', name='IEEE 10-machine 39-bus (v4 manual Y_G, reproduction only)',
        n_gen=10, kind='synthetic',
        source='v4 manually specified 13-branch Y_G (not a complete network reduction)',
        factory=_get_case39_legacy_params),
    '68': SystemSpec(
        key='68', name='IEEE 16-machine 68-bus NETS-NYPS (PST data16m.m)',
        n_gen=16, kind='pst68',
        source='PST pdata/data16m.m: 68 buses and 86 branches, GE report 1981 / Rogers 2000',
        factory=lambda: _get_case68_pst_params(damping=DAMPING_OVERRIDE)),
    '145': SystemSpec(
        key='145', name='IEEE 50-machine 145-bus (synthetic Y_G, scalability tests only)',
        n_gen=50, kind='synthetic',
        source='Synthetic random band-coupled Y_G; extracting the real pandapower case145 network is not viable; see source comments',
        factory=_get_case145_params),
    '68synth': SystemSpec(
        key='68synth', name='IEEE 16-machine 68-bus (synthetic Y_G, reproduction only)',
        n_gen=16, kind='synthetic',
        source='Synthetic random area-coupled Y_G, not a real network',
        factory=_get_case68_params),
    '145synth': SystemSpec(
        key='145synth', name='IEEE 50-machine 145-bus (synthetic Y_G, reproduction only)',
        n_gen=50, kind='synthetic',
        source='Synthetic random band-coupled Y_G, not a real network',
        factory=_get_case145_params),
}

DAMPING_OVERRIDE = 0.0  # Set by --damping and read by spec.factory closures.

# Aliases by generator count: three through seven machines.
GEN_ALIASES = {'3g': '9', '4g': '4', '5g': '14', '6g': '30', '7g': '57', '10g': '39'}


def resolve_case(case_id: str) -> str:
    return GEN_ALIASES.get(case_id, case_id)


def _apply_machine_order(order, Y_G, H, D, P_m, E, deq):
    """Permute generators by machine_order, applying the same permutation to both Y_G axes."""
    if order is None:
        return Y_G, H, D, P_m, E, deq
    o = np.asarray(order, dtype=int)
    return (Y_G[np.ix_(o, o)], H[o], D[o], P_m[o], E[o], deq[o])


def get_system_params(spec: SystemSpec, damping_override: Optional[float] = None):
    """Unified parameter entry: all systems obtain (Y_G,H,D,P_m,E,n_gen,delta_eq) here."""
    if spec.kind == 'textbook':
        Y_G, H, D, P_m, E, ng, deq = spec.factory()
        if damping_override is not None:
            D = np.full(ng, float(damping_override))
    elif spec.kind == 'athay79':
        Y_G, H, D, P_m, E, ng, deq = spec.embedded(damping=0.0 if damping_override is None else damping_override)
    elif spec.kind in ('synthetic', 'pst68', 'pst4'):
        if spec.factory is None:
            raise ValueError(f'case {spec.key}: {spec.kind} spec is missing its factory')
        Y_G, H, D, P_m, E, ng, deq = spec.factory()
    elif spec.kind == 'pandapower':
        Y_G, H, D, P_m, E, ng, deq = _params_from_pandapower(
            spec.pp_case, spec.n_gen, spec.H, spec.xd_sys, spec.D,
            damping_override=damping_override, base_mva=spec.base_mva,
            dyn_buses=spec.dyn_buses)
    else:
        raise ValueError(f'case {spec.key}: unknown kind {spec.kind}')
    if damping_override is not None:
        D = np.full(ng, float(damping_override))
    Y_G, H, D, P_m, E, deq = _apply_machine_order(
        spec.machine_order, Y_G, H, D, P_m, E, deq)
    return Y_G, H, D, P_m, E, ng, deq


# ══════════════════════════════════════════════════════════════════════════════
# Shared equilibrium, ODE, trajectories, ground truth and export (v5, including the sine antisymmetry fix).
# ══════════════════════════════════════════════════════════════════════════════

def _compute_pe(delta, Y_G, E):
    d = np.asarray(delta)
    G = np.real(Y_G)
    B = np.imag(Y_G)
    pe = E**2 * np.diag(G)
    dd = d[:, None] - d[None, :]
    pmut = np.outer(E, E) * (G * np.cos(dd) + B * np.sin(dd))
    np.fill_diagonal(pmut, 0.0)
    return pe + pmut.sum(axis=1)


def _self_consistent_params(Y_G, H, E, delta_eq, D):
    P_m = _compute_pe(delta_eq, Y_G, E)
    return P_m, delta_eq, D


def _gen_buses_for(spec):
    """Return the one-based generator-to-bus mapping for state-vector metadata.

    pandapower: [gen-table order..., ext_grid/slack last], matching _params_from_pandapower.
    athay79/68: terminal buses 30-39 / 53-68 in machine order.
    Textbook/synthetic systems have no network bus mapping and return an empty list.
    """
    if spec.kind == 'pandapower':
        import pandapower.networks as pn
        net = getattr(pn, spec.pp_case)()
        gb = [int(b) + 1 for b in net.gen.bus.values]
        if len(net.ext_grid) > 0:
            sb = int(net.ext_grid.bus.values[0]) + 1
            if sb not in gb:
                gb.append(sb)
        if spec.machine_order is not None:
            gb = [gb[i] for i in spec.machine_order]
        return gb
    if spec.kind == 'athay79':
        return [b for b, _, _ in _ATH79_GEN]
    if spec.key == '4':   # Kundur PST data2a bus indices: area1=1,2; area2=11,12.
        return [b for b, _, _ in _KUNDUR_MAC]
    if spec.key == '68':
        return [b for b, _, _, _, _ in _PST68_MAC]
    return []

import re


def swing_dynamics(indep, x, Y_G, H, D, P_m, E, formulation='delta', w_s=2*np.pi*60):
    """Classical near-synchronous model; independent variable is seconds.

    delta: second half is electrical angular speed deviation v, rad/s.
    mixed/perunit: second half is absolute speed omega, pu; both use seconds.
    H is kinetic energy/system MVA; D is power pu per speed-deviation pu.
    """
    n = len(H)
    angle, speed = x[:n], x[n:]
    Pe = _compute_pe(angle, Y_G, E)
    if formulation in ('mixed', 'perunit'):
        nu = speed - 1.0
        return np.concatenate([w_s*nu, (P_m-Pe-D*nu)/(2*H)])
    if formulation == 'delta':
        return np.concatenate([speed, (w_s*(P_m-Pe)-D*speed)/(2*H)])
    raise ValueError(f'Unknown formulation: {formulation}')


def _output_permutation(n, interleave=False):
    if interleave:
        return np.column_stack([np.arange(n), np.arange(n, 2*n)]).ravel()
    return np.arange(2*n)


def generate_trajectories(Y_G, H, D, P_m, E, n_gen, formulation='delta',
                          n_trajectories=100, t_span=(0, 10), n_points=1001,
                          noise_std=0.0, seed=42, delta_eq=None, freq=60.0,
                          interleave=False, dperturb=0.01,
                          speed_perturb_hz=0.01, noise_seed=None,
                          rtol=1e-8, atol=1e-10):
    if n_points < 2 or t_span[1] <= t_span[0] or n_trajectories < 1:
        raise ValueError('Require at least 2 points, positive duration and trajectory count')
    if freq <= 0 or min(dperturb, speed_perturb_hz, noise_std) < 0:
        raise ValueError('Frequency must be positive; perturbations/noise nonnegative')
    if np.any(np.asarray(H) <= 0) or np.any(np.asarray(D) < 0):
        raise ValueError('H must be positive; D must be nonnegative')
    delta_eq = np.zeros(n_gen) if delta_eq is None else np.asarray(delta_eq)
    w_s = 2*np.pi*freq
    rng = np.random.RandomState(seed)
    rng_noise = np.random.default_rng(np.random.SeedSequence(
        [seed if noise_seed is None else noise_seed, 1001]))
    t_eval = np.linspace(*t_span, n_points)
    idx = _output_permutation(n_gen, interleave)
    trajectories = []
    for ti in range(n_trajectories):
        d0 = delta_eq + rng.uniform(-dperturb, dperturb, n_gen)
        df = rng.uniform(-speed_perturb_hz, speed_perturb_hz, n_gen)
        speed0 = 2*np.pi*df if formulation == 'delta' else 1.0 + df/freq
        x0 = np.concatenate([d0, speed0])
        args = (Y_G, H, D, P_m, E, formulation, w_s)
        sol = solve_ivp(swing_dynamics, tuple(t_span), x0, args=args,
                        method='LSODA', t_eval=t_eval, rtol=rtol, atol=atol,
                        max_step=float(t_eval[1]-t_eval[0])/2)
        if not sol.success or sol.y.shape != (2*n_gen, n_points) or not np.isfinite(sol.y).all():
            # Fail explicitly instead of silently changing the requested dataset size.
            raise RuntimeError(f'Trajectory {ti} failed: {getattr(sol, "message", "incomplete/nonfinite result")}')
        clean = sol.y.T.copy()
        derivative = np.stack([swing_dynamics(t, u, *args) for t, u in zip(sol.t, clean)])
        observed = clean + rng_noise.normal(0, noise_std, clean.shape) if noise_std else clean.copy()
        trajectories.append({'t': sol.t.copy(), 'u': observed[:,idx],
                             'u_clean': clean[:,idx], 'dx': derivative[:,idx],
                             'trajectory_id': ti})
        if (ti+1) % max(1, n_trajectories//10) == 0:
            print(f'  Generated {ti+1}/{n_trajectories} trajectories')
    return trajectories


def compute_ground_truth(Y_G, H, D, P_m, E, n_gen, formulation='delta', freq=60.0,
                         interleave=False):
    """Exact coefficients of the corrected vector field in output coordinates."""
    w_s = 2*np.pi*freq
    n, d = n_gen, 2*n_gen
    names = ['1'] + [f'x({i+1})' for i in range(d)]
    for i in range(n):
        for j in range(i+1, n):
            names += [f'sin(x({i+1})-x({j+1}))', f'cos(x({i+1})-x({j+1}))']
    lookup = {name: k for k,name in enumerate(names)}
    C = np.zeros((len(names), d))
    for i in range(n):
        if formulation == 'delta':
            C[lookup[f'x({n+i+1})'],i] = 1.0
            power_factor = w_s/(2*H[i])
            C[0,n+i] = (P_m[i]-E[i]**2*Y_G[i,i].real)*power_factor
        elif formulation in ('mixed', 'perunit'):
            C[0,i] = -w_s
            C[lookup[f'x({n+i+1})'],i] = w_s
            power_factor = 1/(2*H[i])
            C[0,n+i] = (P_m[i]-E[i]**2*Y_G[i,i].real+D[i])*power_factor
        else:
            raise ValueError(f'Unknown formulation: {formulation}')
        C[lookup[f'x({n+i+1})'],n+i] = -D[i]/(2*H[i])
        for j in range(n):
            if i == j:
                continue
            a,b = min(i,j),max(i,j)
            C[lookup[f'cos(x({a+1})-x({b+1}))'],n+i] = -E[i]*E[j]*Y_G[i,j].real*power_factor
            C[lookup[f'sin(x({a+1})-x({b+1}))'],n+i] = (1 if i>j else -1)*E[i]*E[j]*Y_G[i,j].imag*power_factor
    idx = _output_permutation(n, interleave)
    inverse = np.argsort(idx)
    names = [re.sub(r'x\((\d+)\)', lambda m: f'x({inverse[int(m[1])-1]+1})', nm) for nm in names]
    C = C[:,idx]
    speed_names = [f'v{i+1}' if formulation == 'delta' else f'omega_pu{i+1}' for i in range(n)]
    state_names = np.array([f'delta{i+1}' for i in range(n)] + speed_names)[idx].tolist()
    units = np.array(['rad']*n + (['rad/s']*n if formulation=='delta' else ['pu']*n))[idx].tolist()
    info = {'method': 'corrected_classical_physics', 'model_version': 'v9_physical_time',
            'state_dimension': d, 'n_generators': n, 'formulation': formulation,
            'n_terms': len(names), 'interleave': interleave, 'state_names': state_names,
            'state_units': units, 'time_unit': 's', 'output_to_block_order': idx.tolist(),
            'basis': '1 + linear + sin(angle_i-angle_j) + cos(angle_i-angle_j)'}
    return C, names, info


def save_ground_truth(C, names, info, outdir, case_name):
    os.makedirs(outdir, exist_ok=True)
    np.savez(f'{outdir}/case{case_name}_ground_truth.npz', C_true=C,
             feature_names=np.array(names), state_names=np.array(info['state_names']))
    with open(f'{outdir}/case{case_name}_ground_truth.json', 'w', encoding='utf-8') as f:
        json.dump({'C_true': C.tolist(), 'feature_names': names, 'info': info}, f, ensure_ascii=False, indent=2)
    lines = []
    for eq in range(C.shape[1]):
        rhs = ' '.join(f'{C[k,eq]:+.16e}*{names[k]}' for k in range(len(names)) if C[k,eq] != 0) or '0'
        lines.append(f'dx({eq+1})/dt = {rhs}')
    with open(f'{outdir}/case{case_name}_ground_truth.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines)+'\n')
    print(f'  Ground truth: {C.shape[1]} states, {len(names)} features, physical seconds')


def save_dataset(trajectories, outdir, case_name, snr_levels=None, save_u_npy=True,
                 noise_seed=42):
    """dx always means clean latent ODE derivative; observed estimate has its own key."""
    os.makedirs(outdir, exist_ok=True)
    if not trajectories:
        raise ValueError('No trajectories to save')
    t = trajectories[0]['t']
    if not all(np.array_equal(tr['t'],t) for tr in trajectories):
        raise ValueError('All trajectories must have the same time grid')
    clean = np.stack([tr['u_clean'] for tr in trajectories])
    observed = np.stack([tr['u'] for tr in trajectories])
    dx = np.stack([tr['dx'] for tr in trajectories])
    np.savez(f'{outdir}/case{case_name}.npz', t=t, u=observed, u_clean=clean,
             u_noisy=observed, dx=dx, dx_clean=dx,
             dx_estimated=np.gradient(observed,t,axis=1),
             trajectory_ids=np.array([tr['trajectory_id'] for tr in trajectories]))
    if save_u_npy:
        np.save(f'{outdir}/case{case_name}_u.npy', observed)
    print(f'  Saved: case{case_name}.npz, shape={observed.shape}')
    centered = clean-clean.mean(axis=1,keepdims=True)
    signal_rms = np.sqrt(np.mean(centered**2,axis=1,keepdims=True))
    noise_info = {}
    for snr in snr_levels or []:
        # Derive the stream from the level, not the iteration order.
        level_bytes = np.frombuffer(np.float64(snr).tobytes(), dtype=np.uint32).tolist()
        rng = np.random.default_rng(np.random.SeedSequence([noise_seed,2002,*level_bytes]))
        sigma = signal_rms*10**(-float(snr)/20)
        noisy = clean+rng.normal(size=clean.shape)*sigma
        label = format(float(snr),'g')
        prefix = f'{outdir}/case{case_name}_snr_{label}'
        np.savez(prefix+'.npz', t=t, u=noisy, u_clean=clean, u_noisy=noisy,
                 dx=dx, dx_clean=dx, dx_estimated=np.gradient(noisy,t,axis=1),
                 noise_sigma=sigma, snr_db=float(snr),
                 snr_definition='per trajectory/channel centered clean-state power')
        if save_u_npy:
            np.save(prefix+'_u.npy', noisy)
        noise_info[label] = {'file': os.path.basename(prefix+'.npz'),
                             'npy_file': os.path.basename(prefix+'_u.npy'),
                             'sigma_min': float(sigma.min()), 'sigma_max': float(sigma.max())}
        print(f'  Saved: case{case_name}_snr_{label}.npz (+_u.npy)')
    return noise_info


def check_stability(trajectories, n_gen, threshold=0.5, formulation='delta', freq=60.0,
                     interleave=False, angle_threshold=np.pi):
    """Finite-horizon diagnostic, not a proof of asymptotic stability.

    threshold is maximum absolute frequency deviation in Hz.
    angle_threshold is maximum deviation of any pairwise angle from its initial value.
    """
    inverse = np.argsort(_output_permutation(n_gen,interleave))
    max_frequency = 0.0
    max_angle_change = 0.0
    finite = True
    for tr in trajectories:
        u = tr['u_clean'][:,inverse]
        finite = finite and bool(np.isfinite(u).all())
        speed = u[:,n_gen:]
        df = speed/(2*np.pi) if formulation=='delta' else (speed-1)*freq
        max_frequency = max(max_frequency,float(np.max(np.abs(df))))
        angle = u[:,:n_gen]
        pair = angle[:,:,None]-angle[:,None,:]
        max_angle_change = max(max_angle_change,float(np.max(np.abs(pair-pair[0]))))
    ok = finite and max_frequency <= threshold and max_angle_change <= angle_threshold
    return {'passed': bool(ok), 'max_abs_frequency_deviation_hz': max_frequency,
            'max_pair_angle_change_rad': max_angle_change, 'finite': finite,
            'frequency_threshold_hz': threshold, 'angle_change_threshold_rad': angle_threshold,
            'interpretation': 'finite-horizon diagnostic; no filtering; not a stability proof'}


def _linearized_modes(Y_G, H, D, E, deq, freq):
    """Small-signal diagnostic in [angle, pu speed-deviation] coordinates."""
    n = len(H)
    dd = deq[:,None]-deq[None,:]
    off = np.outer(E,E)*(Y_G.real*np.sin(dd)-Y_G.imag*np.cos(dd))
    np.fill_diagonal(off,0)
    K = off.copy()
    np.fill_diagonal(K,-off.sum(axis=1))
    J = np.block([[np.zeros((n,n)),2*np.pi*freq*np.eye(n)],
                  [-K/(2*H[:,None]),-np.diag(D/(2*H))]])
    eig = np.linalg.eigvals(J)
    # Remove one angle-shift symmetry eigenvalue, not all small/unstable modes.
    remaining = np.delete(eig,np.argmin(np.abs(eig)))
    oscillatory = sorted(float(v.imag/(2*np.pi)) for v in remaining if v.imag>1e-7)
    return {'eigenvalues_real': eig.real.tolist(), 'eigenvalues_imag': eig.imag.tolist(),
            'max_real_part_excluding_angle_shift': float(remaining.real.max()),
            'oscillatory_frequencies_hz': oscillatory,
            'note': 'near-zero eigenvalues require numerical interpretation; no automatic filtering'}


def main():
    p = argparse.ArgumentParser(description='Corrected classical grid identification datasets; physical seconds')
    p.add_argument('--case',default='9',help='9/14/57/39 or 3g/5g/7g/10g, comma separated')
    p.add_argument('--formulation',default='delta',choices=['delta','mixed','perunit'],
                   help='delta=rad/s speed deviation; mixed/perunit=absolute pu speed; all output seconds')
    p.add_argument('--trajectories',type=int,default=100)
    p.add_argument('--t-span',type=float,nargs=2,default=[0,10])
    p.add_argument('--n-points',type=int,default=1001)
    p.add_argument('--snr',default='10,20,30,40',help='Centered per-channel SNR levels; empty string disables')
    p.add_argument('--noise-std',type=float,default=0,help='Absolute measurement std in each output coordinate unit')
    p.add_argument('--output-dir',default=None)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--noise-seed',type=int,default=None)
    p.add_argument('--interleave',action='store_true')
    p.add_argument('--dperturb',type=float,default=.01)
    p.add_argument('--speed-perturb-hz',type=float,default=.01)
    p.add_argument('--freq',type=float,default=60)
    p.add_argument('--damping',type=float,default=None,help='None=case default; zero explicitly disables damping')
    p.add_argument('--stability-check',action='store_true')
    p.add_argument('--max-frequency-deviation-hz',type=float,default=.5)
    p.add_argument('--max-pair-angle-change-rad',type=float,default=np.pi)
    p.add_argument('--allow-self-consistent',action='store_true',help='Explicitly permit replacing imbalanced P_m')
    p.add_argument('--rtol',type=float,default=1e-8)
    p.add_argument('--atol',type=float,default=1e-10)
    args = p.parse_args()
    cases = [resolve_case(c.strip()) for c in args.case.split(',')]
    if any(c not in ('9','14','57','39') for c in cases):
        p.error('This corrected release supports only 3/5/7/10 machines: 9,14,57,39')
    if (args.n_points<2 or args.trajectories<1 or args.t_span[1]<=args.t_span[0]
            or args.freq<=0 or min(args.dperturb,args.speed_perturb_hz,args.noise_std)<0
            or args.seed<0 or (args.noise_seed is not None and args.noise_seed<0)
            or (args.damping is not None and args.damping<0)
            or min(args.rtol,args.atol,args.max_frequency_deviation_hz,args.max_pair_angle_change_rad)<=0):
        p.error('Invalid duration, sample count, frequency, seed, perturbation, damping or tolerance')
    snrs = [float(s.strip()) for s in args.snr.split(',') if s.strip()]
    if not all(np.isfinite(v) for v in snrs):
        p.error('SNR levels must be finite')
    root = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)),'power_data_fixed')
    timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S_%f')
    noise_seed = args.seed if args.noise_seed is None else args.noise_seed
    dt = (args.t_span[1]-args.t_span[0])/(args.n_points-1)
    print(f'Physical-time datasets | cases={cases} | formulation={args.formulation} | dt={dt:.12g}s')
    for cn in cases:
        spec = SYSTEM_SPECS[cn]
        Y,H,D,P,E,n,deq = get_system_params(spec,damping_override=args.damping)
        original_P = P.copy()
        err = float(np.max(np.abs(_compute_pe(deq,Y,E)-P)))
        corrected = False
        if err>1e-4:
            if not args.allow_self_consistent:
                raise RuntimeError(f'case{cn}: equilibrium residual={err:.3e}pu; check data/base/power flow')
            P = _compute_pe(deq,Y,E)
            corrected = True
            print(f'  [WARN] Explicit self-consistent P_m replacement for case{cn}')
        print(f'case{cn}: generators={n}, equilibrium residual={err:.3e}pu, D={D.tolist()}')
        modes = _linearized_modes(Y,H,D,E,deq,args.freq)
        trajectories = generate_trajectories(Y,H,D,P,E,n,formulation=args.formulation,
            n_trajectories=args.trajectories,t_span=tuple(args.t_span),n_points=args.n_points,
            noise_std=args.noise_std,seed=args.seed,delta_eq=deq,freq=args.freq,
            interleave=args.interleave,dperturb=args.dperturb,speed_perturb_hz=args.speed_perturb_hz,
            noise_seed=noise_seed,rtol=args.rtol,atol=args.atol)
        name = '39_athay79' if cn=='39' else cn
        out = os.path.join(root,f'case{name}_{timestamp}')
        os.makedirs(out,exist_ok=False)
        noise_info = save_dataset(trajectories,out,name,snrs,noise_seed=noise_seed)
        C,names,info = compute_ground_truth(Y,H,D,P,E,n,args.formulation,args.freq,args.interleave)
        save_ground_truth(C,names,info,out,name)
        idx = _output_permutation(n,args.interleave)
        diagnostic = check_stability(trajectories,n,args.max_frequency_deviation_hz,
                                    args.formulation,args.freq,args.interleave,args.max_pair_angle_change_rad)
        if args.stability_check:
            print(f'  Finite-horizon diagnostic: {diagnostic}')
        base = float(spec.base_mva or 100.0)
        meta = {'model_version':'v9_physical_time','case_name':name,'system_name':spec.name,
            'parameter_source':spec.source,'model_assumptions':'classical constant internal voltage; constant impedance loads; fixed topology; initial-state perturbations',
            'n_generators':n,'state_dimension':2*n,'n_trajectories':len(trajectories),
            'requested_n_trajectories':args.trajectories,'kind':spec.kind,'formulation':args.formulation,
            't_span':args.t_span,'n_points':args.n_points,'dt_physical':dt,'dt_output':dt,
            'time_is_perunit':False,'time_unit':'s','freq_hz':args.freq,'system_base_mva':base,
            'H_definition':'kinetic energy / system base MVA (seconds)',
            'D_definition':'power pu per speed-deviation pu on system MVA base',
            'damping_override':args.damping,'H':H.tolist(),'D':D.tolist(),'P_m':P.tolist(),
            'original_P_m':original_P.tolist(),'equilibrium_residual_before_correction_pu':err,
            'self_consistent_correction_applied':corrected,'E':E.tolist(),'delta_eq':deq.tolist(),
            'Y_G_real':Y.real.tolist(),'Y_G_imag':Y.imag.tolist(),'gen_buses':_gen_buses_for(spec),
            'state_names':info['state_names'],'state_units':info['state_units'],
            'interleave':args.interleave,'output_to_block_order':idx.tolist(),
            'seed':args.seed,'noise_seed':noise_seed,'dperturb':args.dperturb,
            'speed_perturb_hz':args.speed_perturb_hz,'noise_std':args.noise_std,
            'base_u_file_contains_noise':bool(args.noise_std),'dx_definition':'clean latent ODE derivative',
            'snr_definition':'per trajectory/channel centered clean-state power; zero power gives zero noise',
            'snr_files':noise_info,'solver':{'method':'LSODA','rtol':args.rtol,'atol':args.atol,'max_step':dt/2},
            'finite_horizon_diagnostic':diagnostic,'linearized_modes':modes}
        with open(os.path.join(out,'metadata.json'),'w',encoding='utf-8') as f:
            json.dump(meta,f,ensure_ascii=False,indent=2)
        print(f'  Output: {out}')


if __name__ == '__main__':
    main()
