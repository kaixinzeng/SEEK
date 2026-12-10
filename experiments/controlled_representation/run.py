"""Rerun the cubic controlled experiments with fixed archived inputs."""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['all', 'fixed_basis', 'feedback_selection'], required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--timeout', type=int, default=180, help='Watchdog seconds per fixed-basis fit.')
    a = p.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or not a.seeds or any(s < 0 for s in a.seeds):
        p.error('Provide distinct nonnegative seeds.')
    out = a.output_dir.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        p.error('Use a fresh output directory outside the experiment source and archives.')
    out.mkdir(parents=True)
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[key] = '1'
    for key in ('ABL_KOOPMAN_OFF', 'ABL_WEAK_FLOW_OFF', 'ABL_WEAK_DIFF_REPLACE',
                'ABL_CHALLENGE_OFF', 'ABL_PARETO_DROP', 'ABL_TIME_BUDGET', 'SEED_PAIR_DIFF_TRIG'):
        env[key] = '0'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['MPLBACKEND'] = 'Agg'
    env['KOOPMAN_PROGRESS_DIR'] = str(out / 'progress')
    (out / 'progress').mkdir()
    data = ROOT / 'data/cubic_traj30_N15_dt0p1.npy'
    test = ROOT / 'data/cubic_test_traj6_N15_dt0p1.npy'
    record = dict(experiment=a.experiment, seeds=a.seeds, python=sys.version,
                  platform=platform.platform(), 
                  packages={n: importlib.metadata.version(n) for n in
                            ['numpy', 'scipy', 'sympy', 'threadpoolctl']}, runs=[])
    files = [data, test, ROOT / 'source/fixed_basis_engine.py',
             PACKAGE / 'experiments/ablation_sensitivity/02_ablation/SEEK_engine_patched.py']
    record['input_and_engine_sha256'] = {str(f.relative_to(PACKAGE)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    for name in ['fixed_basis', 'feedback_selection']:
        if a.experiment not in ('all', name):
            continue
        cfg = json.loads((ROOT / 'configs' / (name + '.json')).read_text())
        target = out / name
        cmd = [sys.executable, '-B']
        if name == 'fixed_basis':
            cmd += [str(ROOT / 'source/experiment.py'), '--output-dir', str(target),
                    '--dts', str(cfg['dt']), '--seeds', *map(str, a.seeds),
                    '--input-data', str(data), '--n-trajectories', '30', '--n-samples', '15',
                    '--validation-fraction', str(cfg['validation_fraction']),
                    '--timeout', str(a.timeout), '--with-test', '--test-data', str(test)]
        else:
            target.mkdir()
            cmd += [str(ROOT / 'source/feedback_selection.py'), '--input', str(data),
                    '--test-state', str(test), '--dt', str(cfg['dt']),
                    '--seeds', *map(str, a.seeds), '--validation-fraction', str(cfg['validation_fraction']),
                    '--resource-tier', str(cfg['resource_tier']), '--parallel-workers', str(cfg['parallel_workers']),
                    '--output', str(target / 'cubic_jprop_dt01_10seed.json')]
        print('Running', name, 'seeds', a.seeds, flush=True)
        with (out / (name + '.log')).open('w') as log:
            result = subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        record['runs'].append(dict(experiment=name, configuration=cfg, command=cmd, exit_code=result.returncode))
        (out / 'run_record.json').write_text(json.dumps(record, indent=2) + '\n')
        if result.returncode:
            raise SystemExit('Run failed; inspect ' + str(out / (name + '.log')))
        if name == 'fixed_basis':
            with (target / 'model_results_by_seed.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != 5*len(a.seeds) or any(r['status'] != 'ok' or r['test_status'] != 'ok' for r in rows):
                raise SystemExit('Some fixed-basis fits failed or timed out; all attempts remain recorded.')
    print(out)


if __name__ == '__main__':
    main()
