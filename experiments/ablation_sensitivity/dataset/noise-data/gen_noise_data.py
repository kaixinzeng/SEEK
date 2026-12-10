# -*- coding: utf-8 -*-
# Generate 10% Gaussian-noise training data.
# Same definition as the 5% generator except the noise amplitude is doubled:
#     X_noisy = X + N(0, (0.10 * std_variable)^2)
# std_variable is the per-variable standard deviation over all trajectories and
# times; the noise seed is fixed at 20261001+idx. Noise is fixed per
# (system, dt), shared across arms and algorithm seeds, and added only to the
# observed states.
#
# Clean data defaults to the in-package clean-data directory (overridable via
# the SEEK_DATASET environment variable); no machine-specific absolute path.
#
# Usage:
#     python gen_noise_data.py            # generate missing noise files here
#     python gen_noise_data.py --check    # only verify generated files
import argparse
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent

import os
DATASET = Path(os.environ.get('SEEK_DATASET', _HERE.parent / 'clean-data'))
OUT = Path(os.environ.get('SEEK_NOISE_DATA', _HERE))

PCT = 0.10
SEED = 20261001  # fixed noise seed for reproducibility

# Fixed order: the noise seed is SEED + idx; reordering changes the realization.
JOBS = [
    ('vdp',     0.1, DATASET / 'vanderpol' / 'vdp_traj60_N30_dt10.npy'),
    ('vdp',     0.3, DATASET / 'vanderpol' / 'vdp_traj60_N30_dt30.npy'),
    ('vdp',     0.5, DATASET / 'vanderpol' / 'vdp_traj60_N30_dt50.npy'),
    ('duffing', 0.1, DATASET / 'duffing'  / 'duff_traj300_N10_dt10.npy'),
    ('duffing', 0.3, DATASET / 'duffing'  / 'duff_traj300_N10_dt30.npy'),
    ('duffing', 0.4, DATASET / 'duffing'  / 'duff_traj300_N10_dt40.npy'),
]


def noise_file(sys_name, dt):
    return OUT / f'{sys_name}_dt{dt:g}_noise10pct.npy'


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    for idx, (sys_name, dt, clean) in enumerate(JOBS):
        out = noise_file(sys_name, dt)
        if out.exists():
            print(f'[skip] {out.name} already exists')
            continue
        assert clean.exists(), f'missing clean data: {clean} (use SEEK_DATASET to specify the dataset directory)'
        X = np.load(clean).astype(np.float64)
        std = X.reshape(-1, X.shape[-1]).std(axis=0)
        rng = np.random.default_rng(SEED + idx)
        noise = rng.normal(0.0, 1.0, X.shape) * (PCT * std)
        Xn = X + noise
        np.save(out, Xn.astype(np.float64))
        ratio = noise.reshape(-1, noise.shape[-1]).std(axis=0) / std
        print(f'[gen ] {out.name}: clean{X.shape} per-var-noise/clean={np.round(ratio, 4)}')
    print('DONE ->', OUT)


def check():
    ok = True
    for sys_name, dt, _ in JOBS:
        f = noise_file(sys_name, dt)
        if not f.exists():
            print(f'[miss] {f.name}')
            ok = False
            continue
        X = np.load(f)
        print(f'[ ok ] {f.name} shape={X.shape}')
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if check() else 1)
    generate()
