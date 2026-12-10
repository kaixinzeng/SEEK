"""Read-only audit of the supplied archive, inputs and task matrix."""
from pathlib import Path
import argparse
import ast
import json
import re
from delivery_utils import ROOT, protect_output, sha256
from run_ablation import build_tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    try: dest = protect_output(a.output)
    except ValueError as exc: p.error(str(exc))
    if dest.exists(): p.error('Choose a fresh report path')
    errors = []
    inventory = json.loads((ROOT/'docs/ARCHIVE_INVENTORY.json').read_text())
    for name, digest in inventory.items():
        if not (ROOT/name).is_file() or sha256(ROOT/name) != digest:
            errors.append('archive/input hash changed: ' + name)
    tasks = build_tasks()
    configured = json.loads((ROOT/'configs/ablation_tasks.json').read_text())['tasks']
    for task in tasks:
        task['input'] = str(Path(task['input']).relative_to(ROOT))
    if tasks != configured: errors.append('ablation configuration differs from executable matrix')
    validation = set()
    for task in tasks:
        group, system, dt, arm, seed = (task[k] for k in ('experiment','system','dt','arm','seed'))
        f = ROOT/f'02_ablation/ablation-{group}/results/{system}_dt{dt}/{system}_dt{dt}_{arm}_s{seed}.json'
        if not f.exists(): errors.append('missing record: '+str(f.relative_to(ROOT))); continue
        data = json.loads(f.read_text()); hp = data['hyperparameters']; validation.add(hp.get('validation_fraction'))
        if hp.get('random_seed') != seed or data.get('time_step') != dt or not data.get('equations'):
            errors.append('invalid task metadata: '+str(f.relative_to(ROOT)))
    if validation != {.3}: errors.append('ablation validation fractions differ from .30')
    sensitivity_tasks = json.loads((ROOT/'configs/sensitivity_tasks.json').read_text())['tasks']
    sensitivity_seen = set()
    for f in (ROOT/'03_hyperparameter_sensitivity/results').rglob('*.txt'):
        param, system, value, filename = f.relative_to(ROOT/'03_hyperparameter_sensitivity/results').parts
        noise = 0.0 if filename == 'noisefree.txt' else float(filename.removeprefix('noise').removesuffix('pct.txt')) / 100
        seeds = [int(x) for x in re.findall(r'^Seed:\s*(\d+)', f.read_text(), flags=re.M)]
        if sorted(seeds) != [7,11,13,23,42]: errors.append('missing/duplicate sensitivity seeds: '+str(f))
        sensitivity_seen.update((param,system,float(value),noise,seed) for seed in seeds)
    expected = {(t['param'],t['system'],float(t['value']),t['noise'],t['seed']) for t in sensitivity_tasks}
    if sensitivity_seen != expected: errors.append('sensitivity grid differs from 295-task matrix')
    for source in ROOT.rglob('*.py'):
        if 'outputs' in source.relative_to(ROOT).parts: continue
        try: ast.parse(source.read_text(encoding='utf-8-sig'))
        except Exception as exc: errors.append(str(source)+': '+str(exc))
    result = dict(integrity_passed=not errors, training_executed_by_this_check=False,
                  archive_files=len(inventory), ablation_records=len(tasks), sensitivity_records=len(sensitivity_seen),
                  errors=errors)
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if errors: raise SystemExit(1)


if __name__ == '__main__': main()
