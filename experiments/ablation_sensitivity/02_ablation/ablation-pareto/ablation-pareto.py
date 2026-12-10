# -*- coding: utf-8 -*-
# Pareto-dimension ablation batch runner (dimension-by-dimension ablation).
# The three-dimensional Pareto used for final selection
# (final_pareto_candidates):
#     dim 1 snapshot_quadrature_mse  snapshot integration accuracy
#     dim 2 final_structural_cost    structural complexity (MDL penalty)
#     dim 3 final_semigroup_mse      semigroup/flow consistency error
# Ablation: ABL_PARETO_DROP=i replaces dimension i with the constant 0 (it does
# not take part in dominance comparison); the other dimensions keep their
# positional meaning.
#
# Matrix: 3 arms x 2 systems x 3 dt values each x 10 seeds = 180 runs.
#     p1off: drop the accuracy dimension  -> front decided by (complexity, flow)
#     p2off: drop the complexity dimension -> front decided by (accuracy, flow)
#     p3off: drop the flow-consistency dimension -> front decided by (accuracy, complexity)
#
# Usage:
#     python ablation-pareto.py                  # run all 180 (resumable)
#     python ablation-pareto.py --dry-run        # preview the matrix
#     python ablation-pareto.py --only vdp,0.1,p1off,0
#     python ablation-pareto.py --max-runs 4     # smoke test
#
# Output: results/<sys>_dt<dt>_<arm>_s<seed>.json + summary.csv; logs in logs/.
import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# In-package relative path (fixed in 2026-11: it used to point to an external
# workspace and a variant not included in the package).
_PKG = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
ENGINE = _PKG / '02_ablation' / 'SEEK_engine_patched.py'
OUTDIR = _HERE / 'results'
LOGDIR = _HERE / 'logs'

# Reuse the system definitions (data paths + ground truth), exact-recovery
# check and summary rebuild from the A1 script.
_spec = importlib.util.spec_from_file_location('ra1', _PKG / '02_ablation' / 'ablation-koopman' / 'ablation-koopman.py')
ra1 = importlib.util.module_from_spec(_spec)
sys.modules['ra1'] = ra1
_spec.loader.exec_module(ra1)
SYSTEMS = ra1.SYSTEMS
check_exact_recovery = ra1.check_exact_recovery
rebuild_summary = ra1.rebuild_summary

TIER = 1
TIMEOUT = 2400
SEEDS = list(range(10))

ARMS = {
    'p1off': {'ABL_PARETO_DROP': '1'},   # drop snapshot_quadrature_mse (accuracy)
    'p2off': {'ABL_PARETO_DROP': '2'},   # drop final_structural_cost (complexity)
    'p3off': {'ABL_PARETO_DROP': '3'},   # drop final_semigroup_mse (flow consistency)
}


def build_matrix():
    runs = []
    for arm in ARMS:
        for sys_name, spec in SYSTEMS.items():
            for dt in spec['dts']:
                for seed in SEEDS:
                    runs.append((sys_name, dt, arm, seed, spec['files'][dt], spec['truth']))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--only', type=str, default=None, help='e.g. vdp,0.1,p1off,0')
    ap.add_argument('--max-runs', type=int, default=None)
    args = ap.parse_args()

    OUTDIR.mkdir(exist_ok=True)
    LOGDIR.mkdir(exist_ok=True)
    missing = [str(f) for spec in SYSTEMS.values() for f in spec['files'].values() if not f.exists()]
    assert not missing, f'missing data files: {missing}'

    runs = build_matrix()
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
            env.pop('ABL_KOOPMAN_OFF', None)
            env.pop('ABL_WEAK_FLOW_OFF', None)
            env.pop('ABL_WEAK_DIFF_REPLACE', None)
            env.pop('ABL_CHALLENGE_OFF', None)
            env.pop('ABL_PARETO_DROP', None)
            env.update(ARMS[arm])
            env['ABL_TIME_BUDGET'] = '600'   # soft budget: finish gracefully and flag time_budget_limited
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

            recovered, seconds, equations = False, '', ''
            if out_json.exists():
                try:
                    d = json.loads(out_json.read_text(encoding='utf-8'))
                    recovered = check_exact_recovery(d, truth)
                    seconds = round(d.get('training_seconds', -1), 2)
                    equations = ' | '.join(d.get('equations') or [])
                    if d.get('time_budget_limited') and status == 'ok':
                        status = 'partial'
                except Exception as exc:
                    status = f'parse_error:{exc}'
            elif status == 'ok':
                status = 'no_output'
            writer.writerow([sys_name, dt, arm, seed, status, int(recovered), seconds, '', equations])
            fcsv.flush()
            print(f'[done] {tag} status={status} exact={recovered} wall={elapsed:.0f}s train={seconds}s', flush=True)

    print(f'\nall done, summary at {csv_path}')
    rebuild_summary(OUTDIR)


if __name__ == '__main__':
    # Keep the supplied matrix definitions; execute through the protected runner.
    import runpy
    sys.path.insert(0, str(_PKG))
    sys.argv += ['--experiment', 'pareto']
    runpy.run_path(str(_PKG / 'run_ablation.py'), run_name='__main__')
