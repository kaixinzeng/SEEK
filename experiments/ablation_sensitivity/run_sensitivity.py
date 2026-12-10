"""Run one task or the complete sensitivity matrix into a separate output root."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from delivery_utils import clean_environment, protect_output, run_logged, sha256

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--protocol', choices=['default','archive','si1107'], default='default')
    p.add_argument('--param'); p.add_argument('--value',type=float)
    p.add_argument('--seed',type=int); p.add_argument('--noise',type=float)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--timeout',type=float,default=3600)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    try: out=protect_output(a.output_dir)
    except ValueError as exc: p.error(str(exc))
    if a.timeout <= 0: p.error('--timeout must be positive')
    if out.exists() and not a.resume: p.error('Choose a new output directory, or --resume to retry incomplete tasks.')
    spec=importlib.util.spec_from_file_location('sensitivity_grid',ROOT/'03_hyperparameter_sensitivity/run_sub.py')
    grid=importlib.util.module_from_spec(spec); spec.loader.exec_module(grid)
    # The paper matrix excludes noisy BIC-switch tasks.
    grid.PARAMS['structure_switch_delta_bic']['noise']=[]
    tasks=[]
    for param,config in grid.PARAMS.items():
        for system in config['systems']:
            for value in config['grid']:
                for noise in [0.]+config['noise']:
                    for seed in grid.SEEDS:
                        if a.param is not None and param!=a.param: continue
                        if a.value is not None and value!=a.value: continue
                        if a.noise is not None and noise!=a.noise: continue
                        if a.seed is not None and seed!=a.seed: continue
                        tasks.append(dict(system=system,param=param,value=value,noise=noise,seed=seed))
    if not tasks: p.error('Filters selected no tasks.')
    if a.dry_run:
        print(json.dumps(dict(protocol=a.protocol,n_tasks=len(tasks),tasks=tasks),indent=2)); return
    if a.resume and not (out/'plan.json').is_file(): p.error('--resume requires an existing plan.json')
    out.mkdir(parents=True,exist_ok=True); (out/'records').mkdir(exist_ok=True); (out/'logs').mkdir(exist_ok=True)
    sources=[ROOT/'01_main_method/SEEK.py', ROOT/'03_hyperparameter_sensitivity/worker.py', Path(__file__), ROOT/'delivery_utils.py', ROOT/'03_hyperparameter_sensitivity/run_sub.py']
    data=list((ROOT/'dataset').rglob('*.npy'))
    plan=dict(protocol=a.protocol,tasks=tasks,timeout=a.timeout,
              source_sha256={str(f.relative_to(ROOT)):sha256(f) for f in sources},
              input_sha256={str(f.relative_to(ROOT)):sha256(f) for f in data})
    planfile=out/'plan.json'
    if planfile.exists() and json.loads(planfile.read_text())!=plan: p.error('Resume plan differs from original plan.')
    planfile.write_text(json.dumps(plan,indent=2))
    for task in tasks:
        name='{param}__{value}__{noise}__{seed}'.format(**task)
        record=out/'records'/f'{name}.json'
        if record.exists():
            previous=json.loads(record.read_text())
            if previous.get('error') is None and previous.get('equations'): continue
        cmd=[sys.executable,'-B',str(ROOT/'03_hyperparameter_sensitivity/worker.py'),'--protocol',a.protocol]
        for k,v in task.items(): cmd += ['--'+k,str(v)]
        env=clean_environment()
        if env.get('SEEK_DATASET'):
            p.error('Use packaged sensitivity inputs; unset SEEK_DATASET so the plan hashes match actual inputs.')
        if record.exists():
            archive=out/'attempts'/name;archive.mkdir(parents=True,exist_ok=True)
            attempt=1+len(list(archive.glob('*.json')))
            record.replace(archive/f'{attempt}.json')
            oldlog=out/'logs'/f'{name}.log'
            if oldlog.exists():oldlog.replace(archive/f'{attempt}.log')
        start=time.perf_counter()
        try:
            log=out/'logs'/f'{name}.log'
            code=run_logged(cmd,log,env,a.timeout)
            result=json.loads(log.read_text().strip().splitlines()[-1])
            if code: result['error']=f'worker exit {code}: '+str(result.get('error'))
        except Exception as e: result={**task,'error':str(e),'equations':None,'seconds':time.perf_counter()-start}
        record.write_text(json.dumps(result,indent=2))
        print(name,result.get('error') or 'ok',flush=True)
    # Plot-ready tables are generated from completed records, never appended to historical TXT files.
    records=[json.loads(p.read_text()) for p in sorted((out/'records').glob('*.json'))]
    by_bucket={}
    for r in records:
        if r.get('error') is not None or not r.get('equations'): continue
        fname='noisefree.txt' if r['noise']==0 else f"noise{r['noise']*100:g}pct.txt"
        path=out/'results'/r['param']/r['system']/str(float(r['value']))/fname
        block=f"Seed: {r['seed']}\nParam: {r['param']}\nValue: {r['value']}\nNoise: {r['noise']}\nSeconds: {r['seconds']}\nN active: {r['n_active']}\n"
        if r['system']=='real_pendulum': block+=f"Rollout MSE: {r['rollout_mse']:.17g}\nRollout RMSE: {r['rollout_rmse']:.17g}\n"
        else: block+=f"Max rel RMSE: {r['max_rel_rmse']:.17g}\n"
        block+='Equations:\n'+'\n'.join(r['equations'])+'\n'
        by_bucket.setdefault(path,[]).append(block)
    for path,blocks in by_bucket.items():
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n----------------------------------------\n'.join(blocks))
    failures=[r for r in records if r.get('error') is not None or not r.get('equations')]
    (out/'run_report.json').write_text(json.dumps(dict(n_planned=len(tasks),n_records=len(records),n_failures=len(failures)),indent=2))
    if failures: raise SystemExit(1)


if __name__=='__main__':main()
