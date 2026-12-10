#!/usr/bin/env python3
"""Paired 10-repeat benchmark; source versions are pinned in each run plan."""
import argparse
import csv
import json
import os
import subprocess
import shutil
import threading
import traceback
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmark_support import (METHODS,SCRIPT_NAMES,common_split,file_hash,
                               koopman_input_order,normalize_equations,verify_sources,evaluation_equation_file)

ROOT = Path(__file__).resolve().parent
_COLLECT_LOCK = threading.RLock()
CASES = {'9':'case9','14':'case14','57':'case57','39':'case39_athay79'}

def write_json(path,data):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_name(path.name+'.'+str(os.getpid())+'.'+str(threading.get_ident())+'.tmp')
    temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(temporary,path)

def python_paths():
    env_root = ROOT.parents[1]/'.envs'
    envs = {'HANDI':('PY_HANDI','power'),'SINDy':('PY_SINDY','sparse'),
            'WSINDy':('PY_WSINDY','sparse'),'PSE':('PY_PSE','power'),
            'PySR':('PY_PySR','pysr'),'EQL':('PY_EQL','eql')}
    paths = {method:os.environ.get(key,str(env_root/env/'bin/python')) for method,(key,env) in envs.items()}
    paths['tools'] = os.environ.get('PY_TOOLS',str(env_root/'power_env/bin/python'))
    return paths

def command_for(method,seed,rep_dir,pool_path,koopman_path,koopman_fraction,dt,dim,val_fraction,py,sim_dt):
    script = ROOT/SCRIPT_NAMES[method]
    if method=='HANDI':
        return [py,str(script),'--input',str(koopman_path),'--dt',str(dt),
                '--output',str(rep_dir/'koopman.json'),'--seed',str(seed),
                '--validation-fraction',str(koopman_fraction),'--resource-tier',os.environ.get('KOOPMAN_RESOURCE_TIER','2'),
                '--parallel-workers',os.environ.get('KOOPMAN_WORKERS','8')]
    if method=='PSE':
        return [py,str(ROOT/'seeded_launcher.py'),'--seed',str(seed),'--log-dir',str(rep_dir/'pse_logs'),str(script),
                '--datapath',str(pool_path),'--dim','all','--dt',str(dt),
                '--yaml_file',str(rep_dir/'pse_result.yaml'),'--seed',str(seed),
                '--experiment_name',f'pse_seed{seed}','--use_cpu','true',
                '--time_limit',os.environ.get('PSE_TIME_LIMIT','20'),'--probe','none',
                '--save_derivative_csv','false']
    base = [py,str(script),'--data',str(pool_path),'--dt',str(dt),'--outdir',str(rep_dir),'--seed',str(seed)]
    if method=='WSINDy':
        return base+['--val_ratio',str(val_fraction),'--rollout_dt',str(sim_dt),'--tune',
                     '--polyorders',os.environ.get('POLY_ORDERS','1'),
                     '--K_step',os.environ.get('WSINDY_K_STEP','2')]
    base += ['--validation-ratio',str(val_fraction),'--rollout-dt',str(sim_dt),'--tune']
    if method=='SINDy':
        return base+['--polyorders',os.environ.get('POLY_ORDERS','1')]
    names = [f'x{i+1}' for i in range(dim)]
    if method=='PySR':
        return base+['--n-jobs',os.environ.get('PYSR_JOBS','4'),'--state-names',*names]
    if method=='EQL':
        return base+['--state-names',*names]
    raise ValueError(method)

def execute(cmd,log_path,cwd,seed,cpu_ids=None,launcher_python=None):
    env = os.environ.copy()
    env.update({'PYTHONHASHSEED':str(seed),'PYTHONUNBUFFERED':'1','JAX_PLATFORMS':'cpu',
                'OMP_NUM_THREADS':env.get('OMP_NUM_THREADS','1'),
                'OPENBLAS_NUM_THREADS':env.get('OPENBLAS_NUM_THREADS','1')})
    if cpu_ids is not None:
        cmd = [launcher_python,str(ROOT/'cpu_affinity_launcher.py'),
               '--cpus',','.join(str(i) for i in cpu_ids),'--',*cmd]
    log_path = Path(log_path)
    # Cases now live below experiments/<protocol>/case*/results. Retain the
    # complete package-relative path so cases/protocols cannot share a log.
    relative = log_path.resolve().relative_to(ROOT.parents[1])
    history = ROOT/'execution_history'/relative
    history.parent.mkdir(parents=True,exist_ok=True)
    try:
        with history.open('a',encoding='utf-8') as log:
            log.write('[CMD] '+json.dumps(cmd,ensure_ascii=False)+'\n')
            log.flush()
            subprocess.run(cmd,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    finally:
        # Preserve the history log even if the algorithm output folder disappears.
        if log_path.parent.is_dir():
            try:
                shutil.copy2(history,log_path)
            except OSError as error:
                print('[log copy warning] '+str(error)+'; preserved log: '+str(history),flush=True)


def raw_equation_file(method,outdir):
    if method=='HANDI':
        return outdir/'koopman.json'
    if method=='PSE':
        return outdir/'pse_result_equations.txt'
    if method in ('SINDy','WSINDy') and (outdir/'equations_canonical.txt').exists():
        return outdir/'equations_canonical.txt'
    return outdir/'equations.txt'

def prepare(args):
    protected = verify_sources(ROOT)
    tag = CASES[args.case]
    data_dir = Path(args.data_dir or os.environ.get('CASE_DATA_DIR',ROOT/'datasets'/tag)).resolve()
    metadata = json.loads((data_dir/'metadata.json').read_text(encoding='utf-8'))
    raw = Path(os.environ.get('CASE_INPUT_RAW',data_dir/metadata.get('data_file',f'{tag}_u.npy'))).resolve()
    X = np.load(raw,allow_pickle=False)
    if X.ndim!=3 or not np.isfinite(X).all() or X.shape[0]<4 or X.shape[1]<6:
        raise ValueError(f'Invalid trajectory array: {X.shape}')
    if np.max(np.abs(X))>=900000:
        raise ValueError('State magnitude would trigger the original Koopman trajectory filter')
    if X.shape[-1]!=metadata['state_dimension'] or str(metadata['case_name']).removeprefix('case')!=tag.removeprefix('case'):
        raise ValueError('Data dimensions/case do not match metadata')
    if metadata.get('interleave') or metadata.get('time_is_perunit') or metadata.get('base_u_file_contains_noise'):
        raise ValueError('This protocol requires clean, blocked-order physical-time data')
    if metadata.get('data_sha256') and file_hash(raw)!=metadata['data_sha256']:
        raise ValueError('Input differs from the clean dataset in metadata')
    dt = float(metadata['dt_output'])
    if not np.isclose(dt,float(metadata['dt_physical']),rtol=1e-12,atol=1e-15):
        raise ValueError('Output and physical time steps differ')
    substeps = int(round(dt/args.sim_dt))
    if substeps<1 or not np.isclose(substeps*args.sim_dt,dt,rtol=1e-9,atol=1e-12):
        raise ValueError('Dataset dt must be an integer multiple of SIM_DT')
    order = np.arange(len(X))
    np.random.RandomState(args.outer_seed).shuffle(order)
    n_test = max(1,int(round(len(X)*args.test_ratio)))
    test_idx,pool_idx = order[:n_test],order[n_test:]
    if len(pool_idx)<3:
        raise ValueError('Training pool too small')
    X_pool,X_test = X[pool_idx],X[test_idx]
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    work = Path(args.output or os.environ.get('OUT_ROOT',ROOT/'results'/f'{tag}_10runs_{stamp}')).resolve()
    work.mkdir(parents=True,exist_ok=False)
    for name in ['runs','splits','mse','nmse']:
        (work/name).mkdir()
    np.save(work/'pool.npy',X_pool)
    np.save(work/'test.npy',X_test)
    if args.derivative_source=='clean_ode':
        derivative_path = data_dir/metadata['clean_derivative_file']
        if metadata.get('clean_derivative_sha256') and file_hash(derivative_path)!=metadata['clean_derivative_sha256']:
            raise ValueError('Clean derivative file checksum mismatch')
        dx = np.load(derivative_path,allow_pickle=False)
        if dx.shape!=X.shape or not np.isfinite(dx).all():
            raise ValueError('Clean derivative shape/values invalid')
        test_dx = dx[test_idx]
    else:
        from findiff import FinDiff
        test_dx = np.stack([FinDiff(0,dt)(tr) for tr in X_test])
    np.save(work/'test_derivative.npy',test_dx)
    methods = [name.strip() for name in os.environ.get('BENCHMARK_METHODS',','.join(METHODS)).split(',')]
    methods = [{'koopman':'HANDI','sindy':'SINDy','wsindy':'WSINDy','pse':'PSE','pysr':'PySR','eql':'EQL'}.get(m.lower(),m) for m in methods]
    if len(set(methods))!=len(methods) or any(m not in METHODS for m in methods):
        raise ValueError('BENCHMARK_METHODS contains unknown/duplicate methods')
    py = python_paths()
    plan = {'case':tag,'shape':list(X.shape),'data_file':str(raw),'data_sha256':file_hash(raw),
            'dt':dt,'sim_dt':args.sim_dt,'outer_seed':args.outer_seed,'base_seed':args.base_seed,
            'inner_seeds':[args.base_seed+i for i in range(args.repeats)],
            'test_idx':test_idx.tolist(),'pool_idx':pool_idx.tolist(),'validation_fraction':args.val_fraction,
            'test_ratio':args.test_ratio,'n_test':len(test_idx),'n_pool':len(pool_idx),
            'derivative_source':args.derivative_source,'source_hashes':protected,'methods':methods,
            'protocol':'shared complete-trajectory pool/test; native method selection/refit; PSE searches full pool without held-out validation',
            'koopman_ordering_note':'identical pool rows reordered to align the primary default_rng split with RandomState baseline split; internal algorithm cross-validation remains native',
            'python_paths':py,'repeats':[]}
    plan['parallel_repeats'] = args.parallel_repeats
    plan['slurm_resources'] = {key:os.environ.get(key) for key in
                               ['SLURM_CPUS_PER_TASK','SLURM_MEM_PER_NODE','SLURM_JOB_ID']}
    for rep,seed in enumerate(plan['inner_seeds']):
        train_idx,val_idx = common_split(len(X_pool),seed,args.val_fraction)
        koop_order,koop_fraction = koopman_input_order(len(X_pool),seed,train_idx,val_idx)
        split_dir = work/'splits'/f'rep_{rep:02d}'
        split_dir.mkdir()
        koop_path = split_dir/'koopman_pool.npy'
        np.save(koop_path,X_pool[koop_order])
        np.save(split_dir/'train.npy',X_pool[train_idx])
        np.save(split_dir/'validation.npy',X_pool[val_idx])
        record = {'rep':rep,'seed':seed,'train_pool_indices':train_idx.tolist(),
                  'validation_pool_indices':val_idx.tolist(),'train_original_indices':pool_idx[train_idx].tolist(),
                  'validation_original_indices':pool_idx[val_idx].tolist(),
                  'koopman_input_original_pool_indices':koop_order.tolist(),
                  'koopman_validation_fraction':koop_fraction,'commands':{}}
        for method in methods:
            outdir = work/'runs'/method.lower()/f'rep_{rep:02d}'
            outdir.mkdir(parents=True)
            cmd = command_for(method,seed,outdir,work/'pool.npy',koop_path,koop_fraction,dt,X.shape[-1],
                              args.val_fraction,py[method],args.sim_dt)
            record['commands'][method] = cmd
        write_json(split_dir/'indices.json',record)
        plan['repeats'].append(record)
    write_json(work/'seeds.json',plan)
    write_json(work/'plan.json',plan)
    return work,plan

def collect(work,plan):
    rows = []
    dt_label = f'{plan["dt"]:g}'
    sim_label = f'{plan["sim_dt"]:g}'
    for rep in range(len(plan['inner_seeds'])):
        metric_rows = {}
        for kind,column,filename in [
            ('mse','MSE_Average',f'{plan["case"]}_average_mse_dt{dt_label}_simdt{sim_label}.csv'),
            ('nmse','NMSE_Average',f'{plan["case"]}_average_nmse_traindt{dt_label}_evaldt{sim_label}.csv')]:
            path = work/kind/f'rep_{rep:02d}'/filename
            if path.exists() and (path.parent/'evaluation_complete.json').exists():
                with path.open(encoding='utf-8-sig',newline='') as f:
                    for row in csv.DictReader(f):
                        metric_rows.setdefault(row['Method'],{})[kind] = float(row[column])
        for method in plan['methods']:
            outdir = work/'runs'/method.lower()/f'rep_{rep:02d}'
            status_path = outdir/'status.json'
            status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
            complexity_path = outdir/'complexity.json'
            complexity = json.loads(complexity_path.read_text(encoding='utf-8')).get('total_complexity') if status.get('status')=='complete' and complexity_path.exists() else None
            rows.append({'Method':method,'rep':rep,'seed':plan['inner_seeds'][rep],
                         'status':status.get('status','missing'),'MSE':metric_rows.get(method,{}).get('mse',float('nan')),
                         'NMSE':metric_rows.get(method,{}).get('nmse',float('nan')),'complexity':complexity})
    def save_csv(path,records):
        temporary = path.with_name(path.name+'.tmp')
        with temporary.open('w',encoding='utf-8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        os.replace(temporary,path)
    save_csv(work/'results_all_runs.csv',rows)
    summary = []
    for method in plan['methods']:
        subset = [r for r in rows if r['Method']==method]
        mse = np.array([r['MSE'] for r in subset])
        nmse = np.array([r['NMSE'] for r in subset])
        complexity = np.array([r['complexity'] if r['complexity'] is not None else np.nan for r in subset],dtype=float)
        # Infinity is a failed model and remains in the primary median; NaN is missing.
        summary.append({'Method':method,'runs_expected':len(subset),
                        'runs_completed':sum(r['status']=='complete' for r in subset),
                        'MSE_median':float(np.nanmedian(mse)) if np.any(~np.isnan(mse)) else float('nan'),
                        'NMSE_median':float(np.nanmedian(nmse)) if np.any(~np.isnan(nmse)) else float('nan'),
                        'complexity_median':float(np.nanmedian(complexity)) if np.any(~np.isnan(complexity)) else float('nan'),
                        'MSE_finite_runs':int(np.isfinite(mse).sum()),'NMSE_finite_runs':int(np.isfinite(nmse).sum())})
    save_csv(work/'summary_median.csv',summary)
    return rows,summary

def check_inputs(plan,work):
    for relative,expected in plan['input_checksums'].items():
        path = work/relative
        if not path.is_file() or file_hash(path)!=expected:
            raise RuntimeError('Missing or changed experiment input: '+str(path))


def checkpoint_method(plan,work,method,record):
    folder = work/'runs'/method.lower()/f"rep_{record['rep']:02d}"
    target = Path(plan['checkpoint_root'])/f"rep_{record['rep']:02d}"/method.lower()
    target.mkdir(parents=True,exist_ok=True)
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix in {'.json','.txt','.yaml','.yml'}]
    hashes = {}
    for path in files:
        if path.name.endswith('.tmp'):
            continue
        shutil.copy2(path,target/path.name)
        hashes[path.name] = file_hash(target/path.name)
    for required in ['equations_eval.txt','status.json','complexity.json']:
        if required not in hashes:
            raise RuntimeError('Missing required checkpoint artifact: '+required)
    write_json(target/'checkpoint_manifest.json',{'method':method,'rep':record['rep'],'seed':record['seed'],
               'files':hashes,'command':record['commands'][method],'source_hashes':plan['source_hashes']})


def restore_checkpoint(plan,work,method,record):
    target = work/'runs'/method.lower()/f"rep_{record['rep']:02d}"
    source = Path(plan['checkpoint_root'])/f"rep_{record['rep']:02d}"/method.lower()
    path = source/'checkpoint_manifest.json'
    if not path.is_file():
        raise RuntimeError('Missing checkpoint manifest: '+str(path))
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['rep']!=record['rep'] or manifest['command']!=record['commands'][method] or manifest['seed']!=record['seed'] or manifest['method']!=method or manifest['source_hashes']!=plan['source_hashes']:
        raise RuntimeError('Checkpoint provenance mismatch')
    restored = []
    for name,expected in manifest['files'].items():
        if file_hash(source/name)!=expected:
            raise RuntimeError('Checkpoint artifact changed: '+str(source/name))
        if not (target/name).is_file():
            target.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source/name,target/name)
            restored.append(name)
        elif file_hash(target/name)!=expected:
            raise RuntimeError('Algorithm artifact changed after completion: '+str(target/name))
    if restored:
        write_json(target/'checkpoint_restore.json',{'seed':record['seed'],'source':str(source),'restored':restored})


def collect_incremental(work,plan):
    with _COLLECT_LOCK:
        return collect(work,plan)


def run_one_repeat(plan,work,record,cpu_ids=None):
    paths = plan['python_paths']
    horizon = (plan['shape'][1]-1)*plan['dt']
    dim = plan['shape'][2]
    had_failure = False
    rep,seed = record['rep'],record['seed']
    successful = []
    for method in plan['methods']:
        check_inputs(plan,work)
        outdir = work/'runs'/method.lower()/f'rep_{rep:02d}'
        outdir.mkdir(parents=True,exist_ok=True)
        print(f'[run] {plan["case"]} rep={rep:02d} seed={seed} method={method}',flush=True)
        try:
            execute(record['commands'][method],outdir/'execution.log',outdir,seed,cpu_ids,paths['tools'])
            normalization = normalize_equations(raw_equation_file(method,outdir),outdir/'equations_eval.txt',dim,method)
            evaluation_equation_file(outdir,method)  # New SEEK runs must use the complete graph.
            write_json(outdir/'equation_adapter.json',normalization)
            execute([paths['tools'],str(ROOT/'compute_equation_complexity.py'),'--equations',str(outdir/'equations_eval.txt'),
                     '--output',str(outdir/'complexity.json')],outdir/'evaluation.log',outdir,seed,cpu_ids,paths['tools'])
            write_json(outdir/'status.json',{'status':'complete','seed':seed})
            checkpoint_method(plan,work,method,record)
            successful.append(method)
            print(f'[done] rep={rep:02d} seed={seed} method={method}; checkpoint saved',flush=True)
        except Exception as error:
            had_failure = True
            write_json(outdir/'status.json',{'status':'failed','seed':seed,'error':str(error),'traceback':traceback.format_exc()})
            print(f'[failed] {method}: {error}',flush=True)
        collect_incremental(work,plan)
    check_inputs(plan,work)
    method_args = []
    for method in successful:
        restore_checkpoint(plan,work,method,record)
        model_file = evaluation_equation_file(work/'runs'/method.lower()/f'rep_{rep:02d}',method)
        method_args += ['--method',f'{method}={model_file}']
    if method_args:
        for kind in ['mse','nmse']:
            metric_dir = work/kind/f'rep_{rep:02d}'
            metric_dir.mkdir(parents=True,exist_ok=True)
            cmd = [paths['tools'],str(ROOT/f'compute_{kind}.py')]
            if kind=='mse':
                cmd += ['--true_data',str(work/'test.npy')]
            else:
                cmd += ['--state_data',str(work/'test.npy'),'--true_derivative_data',str(work/'test_derivative.npy')]
            cmd += ['--system',plan['case'],'--training-dt',str(plan['dt']),'--eval-dt',str(plan['sim_dt']),
                    '--evaluation-duration',str(horizon),'--dim',str(dim),'--output_dir',str(metric_dir),*method_args]
            try:
                execute(cmd,metric_dir/'evaluation.log',work,seed,cpu_ids,paths['tools'])
                write_json(metric_dir/'evaluation_complete.json',{'seed':seed,'kind':kind,'command_succeeded':True})
            except Exception as error:
                had_failure = True
                write_json(metric_dir/'failure.json',{'error':str(error)})
                print(f'[evaluation failed] {kind}: {error}',flush=True)
    return had_failure

def run(plan,work):
    paths = plan['python_paths']
    for key in [*plan['methods'],'tools']:
        if not Path(paths[key]).is_file():
            raise FileNotFoundError(f'{key} interpreter does not exist: {paths[key]}; set matching PY_* variable')
    if 'PSE' in plan['methods']:
        execute([paths['PSE'],str(ROOT/'install_psrn_regressor.py'),'--check'],
                work/'psrn_preflight.log',ROOT,plan['base_seed'])
    parallel = min(plan['parallel_repeats'],len(plan['repeats']))
    cpu_chunks = [None]*parallel
    if hasattr(os,'sched_getaffinity'):
        allowed = sorted(os.sched_getaffinity(0))
        quota = int(os.environ.get('SLURM_CPUS_PER_TASK',len(allowed)))
        allowed = allowed[:min(quota,len(allowed))]
        if len(allowed)<parallel:
            raise ValueError('Fewer allocated CPUs than parallel repetitions')
        cpu_chunks = [values.tolist() for values in np.array_split(allowed,parallel)]
        for record in plan['repeats']:
            for method,cmd in record['commands'].items():
                option = '--parallel-workers' if method=='HANDI' else '--n-jobs' if method=='PySR' else None
                if option and int(cmd[cmd.index(option)+1])>min(map(len,cpu_chunks)):
                    raise ValueError(f'{method} workers exceed per-repeat CPU allocation')
    write_json(work/'cpu_allocation.json',{'parallel_repeats':parallel,'cpu_ids_per_slot':cpu_chunks,
                                         'binding':'Linux affinity inherited by algorithm processes and their children'})
    had_failure = False
    def run_slot(slot):
        failed = False
        # Fixed slot assignment prevents concurrent repetitions sharing a CPU chunk.
        for record in plan['repeats'][slot::parallel]:
            try:
                if run_one_repeat(plan,work,record,cpu_chunks[slot]):
                    failed = True
            except Exception as error:
                failed = True
                write_json(work/'workflow_errors'/f"rep_{record['rep']:02d}.json",
                    {'seed':record['seed'],'error':str(error),'traceback':traceback.format_exc()})
                print(f"[repeat failed] rep={record['rep']:02d}: {error}",flush=True)
                try:
                    check_inputs(plan,work)
                except Exception:
                    # Do not continue expensive fits with missing or changed data.
                    break
            finally:
                collect_incremental(work,plan)
        return failed
    with ThreadPoolExecutor(max_workers=parallel) as executor:
        futures = [executor.submit(run_slot,slot) for slot in range(parallel)]
        for future in as_completed(futures):
            if future.result():
                had_failure = True
    collect_incremental(work,plan)
    verify_sources(ROOT)
    write_json(work/'completion.json',{'all_commands_succeeded':not had_failure,
                                     'source_hashes_unchanged':True,'algorithm_training_performed':True})
    return had_failure

def main():
    p = argparse.ArgumentParser(description=__doc__)
    reverse = {v:k for k,v in CASES.items()}
    p.add_argument('--case',default=reverse.get(os.environ.get('CASE_TAG'),'9'),choices=list(CASES))
    p.add_argument('--data-dir',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--repeats',type=int,default=int(os.environ.get('N_REPEATS','10')))
    p.add_argument('--outer-seed',type=int,default=int(os.environ.get('OUTER_SEED','42')))
    p.add_argument('--base-seed',type=int,default=int(os.environ.get('BASE_SEED','42')))
    p.add_argument('--test-ratio',type=float,default=float(os.environ.get('TEST_RATIO','0.1667')))
    p.add_argument('--val-fraction',type=float,default=float(os.environ.get('VAL_FRACTION','0.3')))
    p.add_argument('--sim-dt',type=float,default=float(os.environ.get('SIM_DT','0.01')))
    p.add_argument('--parallel-repeats',type=int,default=int(os.environ.get('REP_PARALLEL','1')))
    p.add_argument('--derivative-source',choices=['clean_ode','finite_difference'],default=os.environ.get('DERIVATIVE_SOURCE','clean_ode'))
    p.add_argument('--dry-run',action='store_true',help='Save common data splits and exact commands; no algorithm training')
    args = p.parse_args()
    if args.repeats<1 or args.parallel_repeats<1 or min(args.outer_seed,args.base_seed)<0 or not 0<args.test_ratio<1 or not 0<args.val_fraction<1 or args.sim_dt<=0:
        p.error('Invalid repeat count, seed, ratio or time step')
    work,plan = prepare(args)
    print(f'[protocol] pool={plan["n_pool"]}, test={plan["n_test"]}, seeds={plan["inner_seeds"]}',flush=True)
    print(f'[output] {work}',flush=True)
    if args.dry_run:
        print('[dry-run] Prepared data/commands only; no algorithm training',flush=True)
        return
    if run(plan,work):
        raise SystemExit('Some commands failed; inspect status.json and execution/evaluation.log')

if __name__=='__main__':
    main()
