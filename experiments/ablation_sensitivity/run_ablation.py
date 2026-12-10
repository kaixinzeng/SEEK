"""Train the four ablations with fixed inputs, explicit budgets and safe resume."""
from pathlib import Path
import argparse
import importlib.util
import json
import shutil
import sys
import time
from delivery_utils import ROOT, clean_environment, protect_output, run_logged, sha256

ENGINE = ROOT / '02_ablation/SEEK_engine_patched.py'
GROUPS = ('koopman', 'weakflow', 'pareto', 'challenge')
SWITCHES = {'base': {}, 'a1': {'ABL_KOOPMAN_OFF': '1'},
            'a3off': {'ABL_WEAK_FLOW_OFF': '1'}, 'a5off': {'ABL_CHALLENGE_OFF': '1'},
            **{f'p{i}off': {'ABL_PARETO_DROP': str(i)} for i in (1, 2, 3)}}


def load_driver(group):
    path = ROOT / f'02_ablation/ablation-{group}/ablation-{group}.py'
    spec = importlib.util.spec_from_file_location('delivery_' + group, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_tasks(experiment='all', only=None, max_runs=None, noise=False):
    tasks = []
    for group in GROUPS:
        if experiment not in ('all', group):
            continue
        driver = load_driver(group)
        rows = driver.build_matrix(use_noise=noise) if group == 'koopman' else driver.build_matrix()
        if group == 'pareto':
            rows = [r for r in load_driver('koopman').build_matrix() if r[2] == 'base'] + rows
        for system, dt, arm, seed, data, _ in rows:
            if only and (system, dt, arm, seed) != only:
                continue
            # Pareto baseline reproduces the shared Koopman baseline protocol.
            budget = 1800 if group == 'challenge' else (600 if group in ('weakflow', 'pareto') else 0)
            if group == 'pareto' and arm == 'base':
                budget = 0
            tasks.append(dict(experiment=group, system=system, dt=dt, arm=arm, seed=seed,
                              input=str(data.resolve()), input_sha256=sha256(data),
                              resource_tier=driver.TIER, validation_fraction=0.3, parallel_workers=6,
                              soft_budget_seconds=budget, timeout_seconds=(39600 if group == 'koopman' else driver.TIMEOUT),
                              switches=SWITCHES[arm]))
    return tasks[:max_runs] if max_runs else tasks


def success(path):
    try:
        rec = json.loads(path.read_text())
        return bool(rec.get('equations')) and rec.get('delivery', {}).get('status') in ('ok', 'budget_limited', 'reused')
    except (OSError, ValueError):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['all', *GROUPS], default='all')
    p.add_argument('--only', help='system,dt,arm,seed, e.g. duffing,0.1,a3off,0')
    p.add_argument('--max-runs', type=int)
    p.add_argument('--noise', action='store_true', help='Optional Koopman 1%% scan; not in the 1107 paper matrix')
    p.add_argument('--output-dir', type=Path, default=ROOT/'outputs/ablation_runs')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.noise and a.experiment != 'koopman':
        p.error('--noise requires --experiment koopman')
    if a.max_runs is not None and a.max_runs < 1:
        p.error('--max-runs must be positive')
    try:
        only = None
        if a.only:
            s, dt, arm, seed = a.only.split(','); only = (s, float(dt), arm, int(seed))
        out = protect_output(a.output_dir)
        tasks = build_tasks(a.experiment, only, a.max_runs, a.noise)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    if not tasks:
        p.error('No matching tasks')
    source_files = [ENGINE, Path(__file__), ROOT/'delivery_utils.py'] + [ROOT/f'02_ablation/ablation-{g}/ablation-{g}.py' for g in GROUPS]
    plan = dict(tasks=tasks, source_sha256={str(f.relative_to(ROOT)): sha256(f) for f in source_files},
                reuse='Pareto base reuses completed Koopman base in this same output only; otherwise it is trained.')
    if a.dry_run:
        print(json.dumps(dict(n_tasks=len(tasks), **plan), indent=2)); return
    if out.exists() and not a.resume:
        p.error('Choose a fresh directory, or --resume with the same plan.')
    if a.resume and not (out/'plan.json').is_file():
        p.error('--resume requires an existing plan.json')
    if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text()) != plan:
        p.error('Resume plan/source/input hashes differ; choose a fresh output directory.')
    out.mkdir(parents=True, exist_ok=True)
    (out/'plan.json').write_text(json.dumps(plan, indent=2))
    report = []
    for task in tasks:
        group, system, dt, arm, seed = (task[k] for k in ('experiment', 'system', 'dt', 'arm', 'seed'))
        tag = f'{system}_dt{dt}_{arm}_s{seed}'
        base = out/f'ablation-{group}'
        target = base/'results'/f'{system}_dt{dt}'/f'{tag}.json'
        attempts = base/'attempts'/tag
        target.parent.mkdir(parents=True, exist_ok=True); attempts.mkdir(parents=True, exist_ok=True)
        if success(target):
            report.append(dict(task=tag, experiment=group, status='completed', result=str(target.relative_to(out))))
            continue
        attempt = 1 + len(list(attempts.glob('*.meta.json')))
        log = attempts/f'{attempt}.log'
        meta = dict(task=task, attempt=attempt, status='error', engine_sha256=sha256(ENGINE))
        reuse = out/'ablation-koopman/results'/f'{system}_dt{dt}'/f'{tag}.json'
        start = time.perf_counter()
        try:
            if group == 'pareto' and arm == 'base' and success(reuse):
                payload = json.loads(reuse.read_text())
                meta.update(status='reused', source=str(reuse.relative_to(out)), source_sha256=sha256(reuse))
            else:
                env = clean_environment()
                env.update(task['switches'], ABL_TIME_BUDGET=str(task['soft_budget_seconds']), KOOPMAN_HARD_LIMIT='36000')
                cmd = [sys.executable, '-B', str(ENGINE), '--input', task['input'], '--dt', str(dt),
                       '--seed', str(seed), '--resource-tier', str(task['resource_tier']),
                       '--validation-fraction', '0.3', '--parallel-workers', '6', '--output', str(target)]
                meta['command'] = cmd
                print(f'Running {group}/{tag}', flush=True)
                code = run_logged(cmd, log, env, task['timeout_seconds'])
                if code:
                    raise RuntimeError(f'Engine exited with status {code}')
                payload = json.loads(target.read_text())
                if not payload.get('equations'):
                    raise ValueError('Engine did not produce equations')
                meta['status'] = 'budget_limited' if payload.get('time_budget_limited') else 'ok'
            meta['wall_seconds'] = time.perf_counter() - start
            payload['delivery'] = meta
            target.write_text(json.dumps(payload, indent=2))
        except Exception as exc:
            meta.update(error=str(exc), wall_seconds=time.perf_counter()-start)
            if target.exists():
                # Retain incomplete evidence without making it look plot-ready.
                shutil.move(str(target), str(attempts/f'{attempt}.partial.json'))
        (attempts/f'{attempt}.meta.json').write_text(json.dumps(meta, indent=2))
        report.append(dict(task=tag, experiment=group, status=meta['status'], result=str(target.relative_to(out))))
        (out/'run_report.json').write_text(json.dumps(dict(n_planned=len(tasks), records=report), indent=2))
    failures = [r for r in report if r['status'] == 'error']
    summary = dict(n_planned=len(tasks), n_completed=len(report)-len(failures), n_failures=len(failures), records=report)
    (out/'run_report.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k != 'records'}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
