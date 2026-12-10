#!/usr/bin/env python3
"""Generate and verify eight separate 12-trajectory, 21-training-point datasets."""
import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from functools import lru_cache
from datetime import datetime
import numpy as np
from beginner_support import ROOT,CASE_IDS,configuration,project,data_folder,sha,read,save,verify_dataset

@lru_cache(maxsize=None)
def data_environment(python):
    code=('import sys,platform,json,numpy,scipy,pandas,pandapower; '
          'print(json.dumps({"python":sys.version,"executable":sys.executable,"platform":platform.platform(),'
          '"numpy":numpy.__version__,"scipy":scipy.__version__,"pandas":pandas.__version__,"pandapower":pandapower.__version__}))')
    result=subprocess.run([python,'-c',code],capture_output=True,text=True,encoding='utf-8',errors='replace')
    if result.returncode:
        raise RuntimeError('Data interpreter dependency import failed: '+python+'\n'+result.stdout+'\n'+result.stderr)
    return __import__('json').loads(result.stdout.strip().splitlines()[-1])

def numerical_control(folder,meta,dense):
    spec = importlib.util.spec_from_file_location('original_mse_control',ROOT/'compute_mse.py')
    metric = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metric)
    tag = 'case'+meta['case_name']
    equations = metric.parse_and_prepare_equations(folder/f'{tag}_ground_truth.txt',dense.shape[-1])
    code = [compile(eq,'generated_ground_truth','eval') for eq in equations]
    namespace = {name:getattr(np,name) for name in ['sin','cos','tan','tanh','sinh','cosh','exp','log','sqrt','power']}
    namespace.update(np=np,abs=np.abs,Abs=np.abs,pi=np.pi)
    def model(t,x):
        return np.array([eval(eq,{'__builtins__':{}},dict(namespace,t=t,x=x)) for eq in code],dtype=float)
    indices = np.arange(12)
    np.random.RandomState(42).shuffle(indices)
    time = np.arange(dense.shape[1])*meta['evaluation_dt']
    errors=[]
    for index in indices[:2]:
        truth = dense[index]
        prediction = metric.simulate_trajectory(model,truth[0],time,1,1000)
        mse = float(np.mean((prediction-truth)**2)) if prediction is not None else float('inf')
        variance = float(np.mean((truth-truth.mean(axis=0))**2))
        errors.append({'test_original_index':int(index),'MSE':mse,
                       'relative_RMSE_centered':float(np.sqrt(mse/max(variance,1e-12)))})
    passed = all(np.isfinite(r['relative_RMSE_centered']) and r['relative_RMSE_centered']<.001 for r in errors)
    save(folder/'numerical_control.json',{'passed':passed,'threshold':.001,'errors':errors,
         'purpose':'Numerical evaluator control with generated ground truth; not a learned-model success criterion',
         'metric_sha256':sha(ROOT/'compute_mse.py')})
    if not passed:
        raise RuntimeError('Ground-truth numerical control failed: '+str(folder/'numerical_control.json'))

def generate(cfg):
    final = data_folder(cfg)
    if final.exists():
        verify_dataset(cfg)
        print('[existing verified; retained] '+str(final),flush=True)
        return final
    final.parent.mkdir(parents=True,exist_ok=True)
    stage = final.with_name(final.name+'_generating_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    stage.mkdir()
    stride = int(round(cfg['dt']/cfg['eval_dt']))
    if not np.isclose(cfg['eval_dt']*stride,cfg['dt'],atol=1e-14):
        raise ValueError('Training dt must be an integer multiple of evaluation dt')
    python=os.environ.get('PY_DATA',sys.executable)
    versions=data_environment(python)
    cmd = [python,str(ROOT/'generate_power_data_fixed.py'),
           '--case',cfg['case'],'--trajectories','12','--t-span','0',str(20*cfg['dt']),
           '--n-points',str(20*stride+1),'--seed','42','--formulation','delta',
           '--dperturb','0.01','--speed-perturb-hz','0.01','--snr','',
           '--rtol',str(cfg['rtol']),'--atol',str(cfg['atol']),
           '--stability-check','--output-dir',str(stage/'raw_generated')]
    print('[generate] '+cfg['protocol']+' case'+cfg['case']+' dt='+str(cfg['dt']),flush=True)
    with (stage/'generation.log').open('w',encoding='utf-8') as stream:
        subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True)
    tag = cfg['case_tag']
    candidates = list((stage/'raw_generated').glob(tag+'_*'))
    if len(candidates)!=1:
        raise ValueError('Ambiguous generator output')
    raw = candidates[0]
    meta = read(raw/'metadata.json')
    with np.load(raw/f'{tag}.npz',allow_pickle=False) as ar:
        dense,dense_dx,time = [ar[k].copy() for k in ['u_clean','dx_clean','t']]
        np.testing.assert_array_equal(ar['u'],dense)
    if dense.shape!=(12,20*stride+1,2*cfg['machines']) or dense_dx.shape!=dense.shape:
        raise ValueError('Wrong generated data shape')
    if not np.isfinite(dense).all() or not np.isfinite(dense_dx).all() or not meta['finite_horizon_diagnostic']['passed']:
        raise ValueError('Nonfinite/unstable generated trajectories. No filtering is applied.')
    for name,values in {f'{tag}_u.npy':dense[:,::stride],f'{tag}_dx_clean.npy':dense_dx[:,::stride],
         f'{tag}_evaluation_u.npy':dense,f'{tag}_evaluation_dx_clean.npy':dense_dx}.items():
        np.save(stage/name,values)
    np.savez_compressed(stage/f'{tag}.npz',t=time[::stride],u=dense[:,::stride],dx_clean=dense_dx[:,::stride])
    for suffix in ['json','txt','npz']:
        shutil.copy2(raw/f'{tag}_ground_truth.{suffix}',stage/f'{tag}_ground_truth.{suffix}')
    meta.update(n_points=21,dt_output=cfg['dt'],dt_physical=cfg['dt'],n_trajectories=12,
          data_file=f'{tag}_u.npy',clean_derivative_file=f'{tag}_dx_clean.npy',
          data_sha256=sha(stage/f'{tag}_u.npy'),clean_derivative_sha256=sha(stage/f'{tag}_dx_clean.npy'),
          evaluation_data_file=f'{tag}_evaluation_u.npy',evaluation_derivative_file=f'{tag}_evaluation_dx_clean.npy',
          evaluation_dt=cfg['eval_dt'],evaluation_n_points=20*stride+1,evaluation_stride=stride,
          generator_output_n_points=20*stride+1,generator_sha256=sha(ROOT/'generate_power_data_fixed.py'),
          generation_environment=versions,
          sampling_note='Training receives only 12x21 coarse states. Dense states and exact ODE derivatives are external evaluation references.')
    save(stage/'metadata.json',meta)
    numerical_control(stage,meta,dense)
    save(stage/'generation_command.json',{'command':cmd,'configuration':cfg})
    hashes={p.relative_to(stage).as_posix():sha(p) for p in stage.iterdir() if p.is_file()}
    save(stage/'dataset_manifest.json',{'configuration':cfg,'files_sha256':hashes,'created':datetime.now().isoformat(),
         'training_shape':[12,21,2*cfg['machines']],'evaluation_shape':list(dense.shape)})
    stage.rename(final)
    verify_dataset(cfg)
    print('[data ready] '+str(final),flush=True)
    return final

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',choices=['dt001','mixed_dt','all'],default='all')
    p.add_argument('--case',choices=CASE_IDS)
    args=p.parse_args()
    protocols=['dt001','mixed_dt'] if args.protocol=='all' else [args.protocol]
    records=[]
    for protocol in protocols:
        for case in [args.case] if args.case else CASE_IDS:
            cfg=configuration(project(protocol,case))
            path=generate(cfg)
            records.append({'protocol':protocol,'case':case,'dt':cfg['dt'],'data_dir':str(path),
                            'manifest_sha256':sha(path/'dataset_manifest.json')})
    save(ROOT/'datasets'/'last_generation.json',{'datasets':records})

if __name__=='__main__':
    main()
