"""Run any subset of the canonical SEEK matrix using each archived configuration."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SYSTEMS={'duffing':('Duffing','duff_traj300_N10'),
         'fixed_point':('Fixed point','fixed_point_traj30_N15'),
         'limit_cyc':('Limit Cycle','limit_cyc_traj30_N30'),
         'vanderpol':('Vanderpol','vdp_traj60_N30')}
OPTIONS={'validation_fraction':'--validation-fraction','common_dag_resource_tier':'--resource-tier',
         'max_active_per_dim':'--max-active-per-dim','mdl_complexity_weight':'--mdl-complexity-weight',
         'min_heldout_improvement_fraction':'--min-heldout-improvement-fraction',
         'export_coef_rel_floor':'--export-coef-rel-floor','structure_switch_delta_bic':'--structure-switch-delta-bic',
         'parallel_workers':'--parallel-workers'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--system',choices=SYSTEMS);p.add_argument('--dt',type=float);p.add_argument('--seed',type=int)
    p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--dry-run',action='store_true')
    a=p.parse_args();out=a.output_dir.resolve();tasks=[]
    for system,(folder,prefix) in SYSTEMS.items():
        if a.system and system!=a.system:continue
        for source in sorted((ROOT/folder/'results/SEEK').glob('dt*/seed*.json')):
            dt=float(source.parent.name[2:]);seed=int(source.stem[4:])
            if a.dt is not None and a.dt!=dt or a.seed is not None and a.seed!=seed:continue
            record=json.loads(source.read_text());hyper=record['hyperparameters']
            data=ROOT/folder/'data'/f'{prefix}_dt{round(dt*100)}.npy'
            if not data.exists():raise FileNotFoundError(data)
            target=out/folder/'results/SEEK'/source.parent.name/source.name
            cmd=[sys.executable,'-B',str(ROOT/'SEEK.py'),'--input',str(data),'--dt',str(dt),'--seed',str(seed),'--output',str(target)]
            for key,opt in OPTIONS.items():
                if key in hyper:cmd += [opt,str(hyper[key])]
            tasks.append(dict(system=system,dt=dt,seed=seed,source_config=str(source.relative_to(ROOT)),command=cmd))
    if not tasks:p.error('No archived configuration matches the requested filters.')
    if a.dry_run:print(json.dumps({'n_tasks':len(tasks),'tasks':tasks},indent=2));return
    if out.exists():p.error('Choose a fresh output directory.')
    out.mkdir(parents=True);(out/'plan.json').write_text(json.dumps(tasks,indent=2));(out/'logs').mkdir()
    status=[]
    for task in tasks:
        log=out/'logs'/f"{task['system']}_{task['dt']}_{task['seed']}.log"
        with log.open('w') as f:run=subprocess.run(task['command'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        status.append(dict(system=task['system'],dt=task['dt'],seed=task['seed'],exit_code=run.returncode))
        (out/'status.json').write_text(json.dumps(status,indent=2))
    if any(s['exit_code'] for s in status):raise SystemExit(1)


if __name__=='__main__':main()
