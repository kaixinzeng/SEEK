#!/usr/bin/env python3
"""Run one case/protocol in a fresh directory with the existing six algorithm scripts."""
import argparse
import os
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import benchmark_support as support
import run_benchmark as bench
from beginner_support import ROOT,METHOD_ORDER,configuration,verify_dataset,sha,read,save

def prepare(folder,repeats,dry_run=False,methods=None):
    cfg=configuration(folder)
    data,meta=verify_dataset(cfg)
    support.verify_sources(ROOT)
    for key in ['CASE_INPUT_RAW','CASE_DATA_DIR','CASE_TAG','OUT_ROOT']:
        os.environ.pop(key,None)
    methods=methods or METHOD_ORDER
    parallel=min(repeats,cfg['parallel_repeats'])
    if not dry_run:
        allocated=int(os.environ.get('SLURM_CPUS_PER_TASK','0'))
        if not allocated and os.environ.get('POWER_ALLOW_LOCAL')=='1':
            allocated=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 1)
        if allocated<parallel*max(cfg['workers'],cfg['pysr_jobs']):
            raise ValueError('Insufficient allocated CPUs. Submit with sbatch; do not train on the login node.')
        if 'PSE' in methods and sha(ROOT/'pse_overlay/psrn/model/regressor.py')!=sha(ROOT/'regressor.py'):
            raise ValueError('Private PSRN repair is missing. Run bash 00_check_environment.sh first.')
    os.environ.update(BENCHMARK_METHODS=','.join(methods),KOOPMAN_WORKERS=str(cfg['workers']),
          KOOPMAN_RESOURCE_TIER='2',PYSR_JOBS=str(cfg['pysr_jobs']),WSINDY_K_STEP='2',POLY_ORDERS='1',
          PSE_TIME_LIMIT='20',PSE_TORCH_THREADS='1',CUDA_VISIBLE_DEVICES='',JAX_PLATFORMS='cpu',
          OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
          BLIS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONUNBUFFERED='1')
    overlay=str(ROOT/'pse_overlay')
    os.environ['PYTHONPATH']=overlay+os.pathsep+os.environ.get('PYTHONPATH','')
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    mode='dry_runs' if dry_run else 'results'
    work=Path(folder).resolve()/mode/f"{cfg['case_tag']}_dt{cfg['dt']:g}_{repeats}runs_{stamp}_{os.environ.get('SLURM_JOB_ID','local')}"
    args=SimpleNamespace(case=cfg['case'],data_dir=data,output=work,repeats=repeats,outer_seed=42,
          base_seed=42,test_ratio=.1667,val_fraction=.3,sim_dt=cfg['eval_dt'],
          parallel_repeats=parallel,derivative_source='clean_ode')
    work,plan=bench.prepare(args)
    shutil.copy2(work/'test.npy',work/'test_coarse.npy')
    dense=np.load(data/meta['evaluation_data_file'],allow_pickle=False)
    dx=np.load(data/meta['evaluation_derivative_file'],allow_pickle=False)
    np.save(work/'test.npy',dense[plan['test_idx']])
    np.save(work/'test_derivative.npy',dx[plan['test_idx']])
    plan.update(configuration=cfg,project_dir=str(Path(folder).resolve()),protocol_id=cfg['protocol'],
        checkpoint_root=str(ROOT/'artifact_checkpoints'/cfg['protocol']/work.name),
        evaluation_reference={'shape':list(dense[plan['test_idx']].shape),'dt':cfg['eval_dt'],
          'horizon':20*cfg['dt'],'reference_stride_to_training':meta['evaluation_stride'],
          'training_excludes_dense_reference':True,'dataset_manifest_sha256':sha(data/'dataset_manifest.json')})
    for record in plan['repeats']:
        if 'HANDI' in record['commands']:
            cmd=record['commands']['HANDI']
            record['commands']['HANDI']=[cmd[0],str(ROOT/'koopman_budget_launcher.py'),'--source',cmd[1],
                '--sha256',plan['source_hashes']['koopman_symbolic_Sep02.py'],
                '--budget-hours',str(cfg['koopman_budget_hours']),'--',*cmd[2:]]
        if 'HANDI' in record['commands']:
            cmd=record['commands']['HANDI']
            record['commands']['HANDI']=[cmd[0],str(ROOT/'diagnostic_launcher.py'),
                '--source',str(ROOT/'koopman_symbolic_Sep02.py'),
                '--sha256',plan['source_hashes']['koopman_symbolic_Sep02.py'],
                '--budget-seconds',str(3600*cfg['koopman_budget_hours']),
                '--diagnostics',str(work/'runs/handi'/f"rep_{record['rep']:02d}"/'diagnostics'),
                '--',*cmd[cmd.index('--')+1:]]
        save(work/'splits'/f"rep_{record['rep']:02d}"/'indices.json',record)
    plan['input_checksums']={p.relative_to(work).as_posix():sha(p) for p in
          [work/'pool.npy',work/'test.npy',work/'test_coarse.npy',work/'test_derivative.npy',
           *(work/'splits').rglob('*.npy'),*(work/'splits').rglob('indices.json')]}
    save(work/'plan.json',plan)
    save(work/'seeds.json',plan)
    save(work/'project_config.json',cfg)
    print('[output] '+str(work),flush=True)
    print(f"[protocol] {cfg['protocol']} {cfg['case_tag']}: dt={cfg['dt']}, eval_dt={cfg['eval_dt']}, "
          f"12x21; pool10/test2; train7/validation3; PSE full pool10; seeds={plan['inner_seeds']}; "
          f"workers={cfg['workers']}; parallel_repeats={parallel}",flush=True)
    return work,plan

def run(folder,repeats,dry_run=False,methods=None):
    from plot_six_method_trajectories import render
    work,plan=prepare(folder,repeats,dry_run,methods)
    if dry_run:
        print('[dry-run] No training, no latest full-result pointer changed',flush=True)
        return work
    pointer=Path(folder)/('latest_full.json' if repeats==10 and plan['methods']==METHOD_ORDER else
                          'latest_pilot.json' if repeats==1 and plan['methods']==METHOD_ORDER else 'latest_subset.json')
    save(pointer,{'state':'running','result_dir':str(work)})
    original=bench.execute
    def execute(command,log,cwd,seed,cpu_ids=None,launcher_python=None):
        if len(command)>1 and Path(command[1]).name=='compute_mse.py':
            command=[command[0],str(ROOT/'capture_multimethod_mse.py'),'--project-dir',str(ROOT),
                     '--capture-dir',str(work/'rollouts'/Path(log).parent.name),'--',*command[2:]]
        return original(command,log,cwd,seed,cpu_ids,launcher_python)
    bench.execute=execute
    try:
        failed=bench.run(plan,work)
        plots=render(work)
        save(work/'workflow_completion.json',{'plots_completed':True,'plots_manifest':plots,
             'all_commands_succeeded':not failed,'protected_sources_unchanged':True})
        save(pointer,{'state':'failed' if failed else 'complete','result_dir':str(work)})
        print('[plots] '+str(work/'plots'),flush=True)
        if failed:
            raise RuntimeError('Some commands failed. Available results retained; inspect each status/log before retrying.')
        return work
    except BaseException as error:
        save(pointer,{'state':'failed','result_dir':str(work),'error':str(error)})
        save(work/'workflow_failure.json',{'error':str(error)})
        raise
    finally:
        bench.execute=original

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,required=True)
    p.add_argument('--repeats',type=int,choices=[1,10],default=10)
    p.add_argument('--methods',help='Optional isolated supplement, e.g. WSINDy,PySR. No automatic merge.')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    selected=args.methods.split(',') if args.methods else None
    if selected and (len(set(selected))!=len(selected) or any(m not in METHOD_ORDER for m in selected)):
        p.error('Unknown or duplicate method')
    run(args.project_dir.resolve(),args.repeats,args.dry_run,selected)
