"""Named-system adapters around the unchanged power-system algorithms."""
from pathlib import Path
import argparse, json, os, re, shlex, shutil, subprocess, sys

ROOT=Path(__file__).resolve().parents[1]
CORE=ROOT/'utils/core'
METHODS=['SEEK','PSE','WSINDy','SINDy','PySR','EQL']
INTERNAL={'SEEK':'HANDI',**{m:m for m in METHODS[1:]}}
SYSTEMS={'3_machine':('9',3,.1),'5_machine':('14',5,.05),
         '7_machine':('57',7,.05),'10_machine':('39',10,.1)}

def system_key(s):
    aliases={str(n):key for key,(c,n,d) in SYSTEMS.items()}
    aliases.update({'case'+c:key for key,(c,n,d) in SYSTEMS.items()})
    s=aliases.get(s,s)
    if s not in SYSTEMS:raise ValueError('Use 3_machine, 5_machine, 7_machine, 10_machine, or all')
    return s

def selections(args):
    names=list(SYSTEMS) if args.system=='all' else [system_key(args.system)]
    selected=[]
    for name in names:
        case,n,large=SYSTEMS[name]
        dts=[.01,large] if args.all_dts else [args.dt]
        for dt in dts:
            if dt is None or dt not in [.01,large]:
                raise ValueError(f'{name}: choose --dt 0.01 or --dt {large:g}, or --all-dts')
            protocol='dt001' if dt==.01 else 'mixed_dt'
            cfg=json.loads((CORE/f'experiments/{protocol}/case{case}/project_config.json').read_text())
            selected.append((name,cfg))
    return selected

def parser(method=None):
    p=argparse.ArgumentParser(description=(f'Run {method}' if method else 'Run the six methods')+' on the paired power-system protocol.')
    p.add_argument('--system',required=True,help='3_machine/5_machine/7_machine/10_machine/all; case9/case14/case57/case39 also accepted')
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--dt',type=float)
    group.add_argument('--all-dts',action='store_true')
    if method is None:p.add_argument('--methods',default=','.join(METHODS),help='Comma-separated methods; default all six')
    p.add_argument('--repeats',type=int,choices=[1,10],default=10)
    p.add_argument('--run-tag',help='New tag, e.g. reproduction_01; required for real runs')
    p.add_argument('--dry-run',action='store_true',help='Check packaged inputs and show exact commands; no training or result writes')
    p.add_argument('--partition',default=os.environ.get('POWER_PARTITION','cpu'))
    p.add_argument('--submit',action='store_true',help='Write CPU Slurm jobs and submit with sbatch')
    p.add_argument('--allow-local',action='store_true',help='Allow training on an allocated standalone Linux machine without Slurm')
    return p

def dispatch(method=None):
    p=parser(method)
    if len(sys.argv)==1:p.print_help();return
    args=p.parse_args()
    try:
        methods=[method] if method else args.methods.split(',')
        if len(set(methods))!=len(methods) or any(m not in METHODS for m in methods):raise ValueError('Unknown/duplicate methods')
        internal=[INTERNAL[m] for m in methods]
        chosen=selections(args)
        if not args.dry_run and (not args.run_tag or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',args.run_tag)):
            raise ValueError('Real runs require a new --run-tag containing letters, numbers, dots, hyphens or underscores')
        sys.path.insert(0,str(CORE))
        import beginner_support as support
        import run_benchmark as bench
        support.verify_dataset(chosen[0][1])
        bench.verify_sources(CORE)
        paths=bench.python_paths()
        for system,cfg in chosen:
            data,meta=support.verify_dataset(cfg)
            tag=args.run_tag or 'DRY_RUN_NO_OUTPUT'
            mode='all_methods' if len(methods)==6 else '_'.join(methods)
            folder=ROOT/'new_runs'/tag/system/('dt'+format(cfg['dt'],'g'))/mode
            if folder.exists():raise FileExistsError('Choose a fresh tag: '+str(folder))
            if args.dry_run:
                print(json.dumps(dict(system=system,configuration=cfg,data=str(data),
                    methods=methods,seeds=list(range(42,42+args.repeats)),
                    output_if_run=str(folder),training=False,dependency_validation=False),indent=2))
                old=os.environ.copy()
                try:
                    os.environ.update(KOOPMAN_WORKERS=str(cfg['workers']),PYSR_JOBS=str(cfg['pysr_jobs']),
                        POLY_ORDERS='1',WSINDY_K_STEP='2',PSE_TIME_LIMIT='20')
                    for m in internal:
                        cmd=bench.command_for(m,42,folder/'runs'/m.lower()/'rep_00',folder/'pool.npy',
                            folder/'splits/rep_00/koopman_pool.npy',.3,cfg['dt'],2*cfg['machines'],.3,paths[m],cfg['eval_dt'])
                        if m=='HANDI':
                            cmd=[cmd[0],str(CORE/'diagnostic_launcher.py'),'--source',cmd[1],
                                '--sha256',bench.verify_sources(CORE)['koopman_symbolic_Sep02.py'],
                                '--budget-seconds',str(3600*cfg['koopman_budget_hours']),
                                '--diagnostics',str(folder/'runs/handi/rep_00/diagnostics'),'--',*cmd[2:]]
                        print('[seed42 command; repeats use paired seeds42-51] '+json.dumps(cmd))
                finally:
                    os.environ.clear();os.environ.update(old)
                continue
            folder.mkdir(parents=True,exist_ok=False)
            (folder/'project_config.json').write_text(json.dumps(cfg,indent=2)+'\n',encoding='utf-8')
            cmd=[os.environ.get('PY_TOOLS',sys.executable),'-B',str(CORE/'run_experiment.py'),
                '--project-dir',str(folder),'--repeats',str(args.repeats),'--methods',','.join(internal)]
            if args.submit:
                job=folder/'run.sbatch'
                script=f'''#!/bin/bash
#SBATCH --job-name=pwr_{cfg['machines']}_{cfg['dt']:g}
#SBATCH --partition={args.partition}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cfg['cpus']}
#SBATCH --mem={cfg['memory_gb']}G
#SBATCH --time={cfg['slurm_days']}-00:00:00
#SBATCH --output={folder.as_posix()}/slurm-%j.out
#SBATCH --error={folder.as_posix()}/slurm-%j.err
set -euo pipefail
cd {shlex.quote(ROOT.as_posix())}
source ./benchmark_env.sh
srun --ntasks=1 --cpu-bind=cores {shlex.join(cmd)}
'''
                job.write_text(script,encoding='utf-8',newline='\n')
                result=subprocess.run(['sbatch',str(job)],capture_output=True,text=True,check=True)
                (folder/'submission.json').write_text(json.dumps(dict(stdout=result.stdout,stderr=result.stderr,command=['sbatch',str(job)]),indent=2),encoding='utf-8')
                print(result.stdout.strip())
            else:
                env=os.environ.copy()
                if args.allow_local:env['POWER_ALLOW_LOCAL']='1'
                subprocess.run(cmd,cwd=ROOT,env=env,check=True)
    except (ValueError,FileNotFoundError,FileExistsError) as e:p.error(str(e))

if __name__=='__main__':dispatch()
