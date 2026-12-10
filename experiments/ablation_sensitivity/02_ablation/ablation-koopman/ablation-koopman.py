# -*- coding: utf-8 -*-
# A1 ablation batch runner.
# Matrix: 2 systems x 3 dt values each x 10 seeds x 2 arms (base/a1) = 120 runs.
#     vdp:     dt = 0.1 / 0.3 / 0.5 (source files dt10/dt30/dt50, 30 points/trajectory).
#     duffing: dt = 0.1 / 0.3 / 0.4 (source files dt10/dt30/dt40, 10 points/trajectory).
#
# Usage:
#     python ablation-koopman.py                  # run all 120 (completed runs skipped; resumable)
#     python ablation-koopman.py --dry-run        # only print the matrix
#     python ablation-koopman.py --only vdp,0.1,a1,0   # run a single specified case
#     python ablation-koopman.py --max-runs 3     # only the first 3 runs (smoke test)
#
# Output:
#     results/<sys>_dt<dt>_<arm>_s<seed>.json  raw output of each run
#     results/summary.csv                      summary (with automatic exact_recovery)
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# In-package relative paths (fixed in 2026-11: it used to reference an external
# workspace and old CLI; see the README fix notes).
_PKG = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
ENGINE = _PKG / '02_ablation' / 'SEEK_engine_patched.py'
# Dataset directory: SEEK_DATASET takes precedence; otherwise the in-package
# clean-data (self-contained, no machine-specific absolute path). Paths in
# SYSTEMS are joined as <DATASET>/<system>/<file>.
DATASET = Path(os.environ.get('SEEK_DATASET', _PKG / 'dataset' / 'clean-data'))
NOISE_DATA = Path(os.environ.get('SEEK_NOISE_DATA', _PKG / 'dataset' / 'noise-data'))
OUTDIR = _HERE / 'results'
LOGDIR = _HERE / 'logs'

TIER = 1            # expression-search budget (1 is fastest; a run takes ~0.5-8 min at tier 1)
TIMEOUT = 2400      # per-run timeout (s); A1 is much slower at coarse sampling, allow 40 minutes
SEEDS = list(range(10))
SEEDS_NOISE = list(range(3))   # by design: 3 seeds per configuration at the 1% noise level

# 1% noise variant (the realization is fixed per (system, dt), shared across arms/seeds).
NOISE_FILES = {
    ('vdp', 0.1): NOISE_DATA / 'vdp_dt0.1_noise1pct.npy',
    ('vdp', 0.3): NOISE_DATA / 'vdp_dt0.3_noise1pct.npy',
    ('vdp', 0.5): NOISE_DATA / 'vdp_dt0.5_noise1pct.npy',
    ('duffing', 0.1): NOISE_DATA / 'duffing_dt0.1_noise1pct.npy',
    ('duffing', 0.3): NOISE_DATA / 'duffing_dt0.3_noise1pct.npy',
    ('duffing', 0.4): NOISE_DATA / 'duffing_dt0.4_noise1pct.npy',
}

# ---------------------------------------------------------------------------
# System definitions: data files + ground-truth equations (for exact-recovery).
# Ground-truth term names: strip parentheses from active_terms, split on '*'
# and sort the factors, e.g. '(x2*(x1*x1))' -> 'x1*x1*x2'.
# ---------------------------------------------------------------------------
SYSTEMS = {
    'vdp': {
        'dts': [0.1, 0.3, 0.5],
        'files': {
            0.1: DATASET / 'vanderpol' / 'vdp_traj60_N30_dt10.npy',
            0.3: DATASET / 'vanderpol' / 'vdp_traj60_N30_dt30.npy',
            0.5: DATASET / 'vanderpol' / 'vdp_traj60_N30_dt50.npy',
        },
        # actual dataset equations (mu=1): xdot = y; ydot = (1-x^2)y - x = y - x - x^2 y
        'truth': [
            {'x2': 1.0},
            {'x1': -1.0, 'x2': 1.0, 'x1*x1*x2': -1.0},
        ],
    },
    'duffing': {
        'dts': [0.1, 0.3, 0.4],
        'files': {
            0.1: DATASET / 'duffing' / 'duff_traj300_N10_dt10.npy',
            0.3: DATASET / 'duffing' / 'duff_traj300_N10_dt30.npy',
            0.4: DATASET / 'duffing' / 'duff_traj300_N10_dt40.npy',
        },
        # actual dataset equations: xdot = y; ydot = 5x - x^3 - 0.5y (double-well damped Duffing)
        'truth': [
            {'x2': 1.0},
            {'x1': 5.0, 'x2': -0.5, 'x1*x1*x1': -1.0},
        ],
    },
}


def derivative_file(state_file: Path) -> Path:
    # State data file -> the matching ground-truth derivative file (<name>_derivative.npy).
    return state_file.with_name(state_file.stem + '_derivative.npy')


_TERM_RE = re.compile(r'^(?P<coef>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\*(?P<mono>.+)$')
_FACTOR_RE = re.compile(r'^(x\d+)(?:\^(\d+))?$')


def parse_display_equation(eq: str) -> dict:
    # Parse an equations display string (e.g. 'dx2/dt = -1.0*x1^2*x2 -
    # 1.0000001*x1 + 1.0000002*x2'). The display layer already normalizes the
    # algebra (a composite DAG renders as x1^3 etc.); a missing coefficient
    # defaults to 1. Returns {normalized term name: coefficient}, e.g.
    # {'x1*x1*x2': -1.0, 'x1': -1.0000001, 'x2': 1.0000002}.
    rhs = eq.split('=', 1)[1].strip()
    parts = [p.strip() for p in rhs.replace(' - ', '+-').split('+') if p.strip()]
    terms = {}
    for part in parts:
        m = _TERM_RE.match(part)
        if m:
            coef = float(m.group('coef'))
            mono = m.group('mono').strip()
        elif part.startswith('-') and not part.startswith('-1*') and not _TERM_RE.match(part):
            coef = -1.0
            mono = part[1:].strip()
        else:
            coef = 1.0
            mono = part
        if re.fullmatch(r'-?\d+(\.\d+)?', mono):
            key = 'const'
        else:
            factors = []
            ok = True
            for f in mono.split('*'):
                fm = _FACTOR_RE.match(f.strip())
                if not fm:
                    ok = False
                    break
                factors.extend([fm.group(1)] * int(fm.group(2) or 1))
            key = '*'.join(sorted(factors)) if ok else mono
        terms[key] = terms.get(key, 0.0) + coef
    return terms


def check_exact_recovery(payload: dict, truth: list) -> bool:
    # Main metric: based on the equations display strings (already algebraically
    # normalized). The structure matches exactly (same term set, ignoring terms
    # below 1% of the relative amplitude) and every matched coefficient has a
    # relative error of at most 1%.
    equations = payload.get('equations') or []
    if len(equations) < len(truth):
        return False
    for eq_str, true_eq in zip(equations, truth):
        found = parse_display_equation(eq_str)
        col_max = max((abs(c) for c in found.values()), default=0.0)
        found = {k: c for k, c in found.items() if abs(c) > 0.01 * max(col_max, 1e-12)}
        if set(found.keys()) != set(true_eq.keys()):
            return False
        for t, tc in true_eq.items():
            if abs(found[t] - tc) > 0.01 * abs(tc):
                return False
    return True


def build_matrix(use_noise=False):
    runs = []
    for arm in ['base', 'a1']:
        for sys_name, spec in SYSTEMS.items():
            for dt in spec['dts']:
                datafile = (NOISE_FILES[(sys_name, dt)] if use_noise else spec['files'][dt])
                for seed in (SEEDS_NOISE if use_noise else SEEDS):
                    runs.append((sys_name, dt, arm, seed, datafile, spec['truth']))
    return runs


def summarize_json(out_json: Path, truth: list):
    # Extract summary-row fields from a single run's json (same definitions as inside the run loop).
    d = json.loads(out_json.read_text(encoding='utf-8'))
    recovered = check_exact_recovery(d, truth)
    seconds = round(d.get('training_seconds', -1), 2)
    rss_raw = (d.get('ram_memory') or {}).get('peak_rss_mib')
    rss = round(rss_raw, 1) if isinstance(rss_raw, (int, float)) else ''
    equations = ' | '.join(d.get('equations') or [])
    status = 'partial' if d.get('time_budget_limited') else 'ok'
    return recovered, seconds, rss, equations, status


def rebuild_summary(outdir: Path):
    # Scan all json files under OUTDIR and rewrite summary.csv.
    # This keeps the summary one-to-one with the results currently in the
    # directory: resumed runs do not miss rows, and removing old dt entries does
    # not leave stale rows.
    rows = []
    for jf in sorted(outdir.rglob('*.json')):
        m = re.match(r'(\w+)_dt([\d.]+)_(\w+)_s(\d+)\.json', jf.name)
        if not m:
            continue
        sys_name, dt, arm, seed = m.group(1), float(m.group(2)), m.group(3), int(m.group(4))
        truth = SYSTEMS[sys_name]['truth']
        try:
            recovered, seconds, rss, equations, status = summarize_json(jf, truth)
            rows.append([sys_name, dt, arm, seed, status, int(recovered), seconds, rss, equations])
        except Exception as exc:
            rows.append([sys_name, dt, arm, seed, f'parse_error:{exc}', 0, '', '', ''])
    csv_path = outdir / 'summary.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(['system', 'dt', 'arm', 'seed', 'status', 'exact_recovery',
                         'training_seconds', 'peak_rss_mib', 'equations'])
        writer.writerows(rows)
    print(f'summary.csv rebuilt from {len(rows)} json files in the directory: {csv_path}')


def main():
    global OUTDIR, LOGDIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true', help='only print the matrix')
    ap.add_argument('--only', type=str, default=None, help='e.g. vdp,0.1,a1,0')
    ap.add_argument('--max-runs', type=int, default=None)
    ap.add_argument('--noise', action='store_true', help='use the 1% noise variant (3 seeds, output to results_noise)')
    args = ap.parse_args()

    if args.noise:
        OUTDIR = _HERE / 'results_noise'
        LOGDIR = _HERE / 'logs_noise'
        missing = [str(f) for f in NOISE_FILES.values() if not f.exists()]
        assert not missing, f'missing noise data files: {missing}'

    OUTDIR.mkdir(exist_ok=True)
    LOGDIR.mkdir(exist_ok=True)
    # Data-file existence check (fail early rather than when reaching that configuration).
    files_needed = [f for spec in SYSTEMS.values() for f in spec['files'].values()]
    if args.noise:
        files_needed = list(NOISE_FILES.values())
    missing = [str(f) for f in files_needed if not f.exists()]
    assert not missing, f'missing data files: {missing}'

    runs = build_matrix(use_noise=args.noise)
    if args.only:
        s, dt, arm, seed = args.only.split(',')
        runs = [r for r in runs if r[0] == s and r[1] == float(dt) and r[2] == arm and r[3] == int(seed)]
        assert runs, f'--only matched no run: {args.only}'
    if args.max_runs:
        runs = runs[:args.max_runs]

    print(f'planned {len(runs)} runs (tier={TIER}, timeout={TIMEOUT}s)')
    if args.dry_run:
        for r in runs:
            print('  ', r[0], f'dt={r[1]}', r[2], f'seed={r[3]}')
        return

    csv_path = OUTDIR / 'summary.csv'
    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='', encoding='utf-8-sig') as fcsv:
        writer = csv.writer(fcsv)
        if write_header:
            writer.writerow(['system', 'dt', 'arm', 'seed', 'status', 'exact_recovery',
                             'training_seconds', 'peak_rss_mib', 'equations'])
        for (sys_name, dt, arm, seed, datafile, truth) in runs:
            tag = f'{sys_name}_dt{dt}_{arm}_s{seed}'
            subdir = OUTDIR / f'{sys_name}_dt{dt}'
            subdir.mkdir(parents=True, exist_ok=True)
            out_json = subdir / f'{tag}.json'
            LOGDIR.mkdir(exist_ok=True)
            log_file = LOGDIR / f'{tag}.log'
            if out_json.exists():
                print(f'[skip] {tag} (result already exists)')
                continue
            env = os.environ.copy()
            if arm == 'a1':
                env['ABL_KOOPMAN_OFF'] = '1'
            else:
                env.pop('ABL_KOOPMAN_OFF', None)
            cmd = [sys.executable, str(ENGINE), '--input', str(datafile),
                   '--dt', str(dt), '--seed', str(seed),
                   '--resource-tier', str(TIER),
                   '--validation-fraction', '0.3', '--parallel-workers', '6',
                   '--output', str(out_json)]
            print(f'[run ] {tag} ...', flush=True)
            t0 = time.time()
            status = 'ok'
            try:
                with open(log_file, 'w', encoding='utf-8') as flog:
                    subprocess.run(cmd, env=env, stdout=flog, stderr=subprocess.STDOUT, timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                status = 'timeout'
            elapsed = time.time() - t0

            recovered, seconds, rss, equations = False, '', '', ''
            if out_json.exists():
                try:
                    d = json.loads(out_json.read_text(encoding='utf-8'))
                    recovered = check_exact_recovery(d, truth)
                    seconds = round(d.get('training_seconds', -1), 2)
                    rss_raw = (d.get('ram_memory') or {}).get('peak_rss_mib')
                    rss = round(rss_raw, 1) if isinstance(rss_raw, (int, float)) else ''
                    equations = ' | '.join(d.get('equations') or [])
                except Exception as exc:
                    status = f'parse_error:{exc}'
            elif status == 'ok':
                status = 'no_output'
            writer.writerow([sys_name, dt, arm, seed, status, int(recovered), seconds, rss, equations])
            fcsv.flush()
            print(f'[done] {tag} status={status} exact={recovered} wall={elapsed:.0f}s train={seconds}s', flush=True)

    print(f'\nall done, summary at {csv_path}')
    rebuild_summary(OUTDIR)


if __name__ == '__main__':
    # Keep the supplied matrix definitions; execute through the protected runner.
    import runpy
    sys.path.insert(0, str(_PKG))
    sys.argv += ['--experiment', 'koopman']
    runpy.run_path(str(_PKG / 'run_ablation.py'), run_name='__main__')
