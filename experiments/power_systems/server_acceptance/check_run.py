"""Audit a completed server run: native model, exact captured predictions and medians.

No fitting, coefficient correction or representative selection based on a target.
Run with the package's PY_TOOLS interpreter after sourcing benchmark_env.sh.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT/'utils/core'


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def require(condition, message):
    if not condition: raise ValueError(message)
def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream: return list(csv.DictReader(stream))
def equal_number(a,b):
    a,b=float(a),float(b)
    return a==b or math.isclose(a,b,rel_tol=2e-7,abs_tol=1e-14)
def write_csv(path, records):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)


def audit(args,out):
    work=args.project_dir.resolve()
    if not (work/'plan.json').is_file():
        candidates=[work/n for n in ('latest_pilot.json','latest_subset.json','latest_full.json') if (work/n).is_file()]
        require(len(candidates)==1,'Use an actual result directory, or a project with exactly one latest pointer')
        pointer=read(candidates[0]);require(pointer.get('state')=='complete','Latest run is not complete')
        work=Path(pointer['result_dir']).resolve()
    plan=read(work/'plan.json')
    expected=['HANDI' if x=='SEEK' else x for x in args.expect_methods.split(',')]
    require(len(set(expected))==len(expected),'Duplicate methods')
    require(set(expected)<={'HANDI','PSE','WSINDy','SINDy','PySR','EQL'},'Unsupported method name')
    require(set(plan['methods'])==set(expected),'Unexpected or missing methods')
    require(plan['inner_seeds']==list(range(42,42+args.expect_repeats)),'Unexpected seed list')
    require(len(plan['repeats'])==args.expect_repeats,'Unexpected repeat count')
    require(plan['test_idx']==[10,9],'Unexpected outer held-out trajectories')
    require(read(work/'completion.json')['all_commands_succeeded'] is True,'Algorithm/evaluation command failed')
    require(read(work/'workflow_completion.json')['plots_completed'] is True,'Plot workflow did not finish')
    plots=read(work/'plots/plot_manifest.json').get('plots',[])
    require(bool(plots),'Empty or missing plot manifest')
    for name in plots:
        path=(work/name).resolve()
        require(work in path.parents and path.is_file(),'Missing or external plot file: '+name)
    hashes=read(CORE/'source_hashes.json')
    for name,digest in hashes.items(): require(sha(CORE/name)==digest,'Source hash changed: '+name)
    recorded_hashes=plan['source_hashes']
    require(set(recorded_hashes)==set(hashes),'Run uses a different source inventory')
    localized=read(CORE/'localization_sources.json')
    historical_text_versions=[]
    for name,digest in hashes.items():
        if recorded_hashes[name]==digest: continue
        revision=localized.get(name,{})
        require(recorded_hashes[name]==revision.get('original_sha256')
                and digest==revision.get('english_sha256'),
                'Run uses a different code version: '+name)
        historical_text_versions.append(name)
    for name,digest in plan['input_checksums'].items(): require(sha(work/name)==digest,'Run input changed: '+name)
    raw=rows(work/'results_all_runs.csv')
    expected_keys={(m,r,42+r) for m in expected for r in range(args.expect_repeats)}
    keys={(r['Method'],int(r['rep']),int(r['seed'])) for r in raw}
    require(len(raw)==len(expected_keys) and keys==expected_keys,'Missing or duplicate result records')
    truth=np.load(work/'test.npy',allow_pickle=False)
    require(truth.ndim==3 and truth.shape[0]==2 and truth.shape[-1]==plan['shape'][-1],'Wrong held-out data shape')
    captures={}
    for rep in range(args.expect_repeats):
        cap=work/'rollouts'/('rep_%02d'%rep); manifest=read(cap/'rollout_manifest.json')
        require(manifest['completed'] is True,'Prediction capture incomplete')
        require(manifest['metric_sha256']==hashes['compute_mse.py'],'Wrong MSE evaluator')
        entries=manifest['trajectories']
        require(len(entries)==2*len(expected) and {(e['method'],e['test_index']) for e in entries}=={(m,i) for m in expected for i in (0,1)},'Missing test prediction records')
        times=np.load(cap/'time.npy',allow_pickle=False)
        np.testing.assert_allclose(times,np.arange(truth.shape[1])*plan['sim_dt'],rtol=1e-12,atol=1e-12)
        for kind in ('mse','nmse'):
            require(read(work/kind/('rep_%02d'%rep)/'evaluation_complete.json')['command_succeeded'] is True,'Evaluation did not finish')
        captures[rep]=(cap,entries)
    sys.path.insert(0,str(CORE))
    from plot_result_support import Auditor,native_time
    from seek_model_io import load_native_model
    tracker=Auditor(); verified=[]
    for row in raw:
        method,rep,seed=row['Method'],int(row['rep']),int(row['seed'])
        folder=work/'runs'/method.lower()/('rep_%02d'%rep)
        require(row['status']=='complete' and read(folder/'status.json')=={'status':'complete','seed':seed},'Incomplete model run')
        for metric in ('MSE','NMSE'):
            value=float(row[metric]);require(not math.isnan(value) and value>=0,'Missing or invalid '+metric)
        complexity=float(row['complexity']);require(math.isfinite(complexity) and complexity>0,'Invalid complexity')
        require(equal_number(complexity,read(folder/'complexity.json')['total_complexity']),'Complexity mismatch')
        cap,entries=captures[rep];errors=[]
        for entry in [e for e in entries if e['method']==method]:
            if not entry['prediction_valid']:
                require(entry['prediction_file'] is None,'Failed prediction must have no file')
                errors.append(float('inf'));continue
            path=(cap/entry['prediction_file']).resolve()
            require(cap.resolve() in path.parents,'Prediction path escapes capture directory')
            pred=np.load(path,allow_pickle=False);target=truth[entry['test_index']]
            require(pred.shape==target.shape and np.isfinite(pred).all(),'Invalid saved prediction')
            errors.append(float(np.mean((pred-target)**2)))
        recovered=float(np.mean(errors));require(equal_number(recovered,row['MSE']),'MSE differs from captured predictions')
        seconds,_,_=native_time(tracker,folder,method,seed,plan['dt'],truth.shape[-1])
        peak='';variant='original_method_export'
        if method=='HANDI':
            payload=read(folder/'koopman.json'); sidecar=read(folder/'equations_eval.native.json')
            require(payload['executable_model']==sidecar['executable_model'],'Native sidecar differs from fitted model')
            model=load_native_model(payload,truth.shape[-1])
            np.testing.assert_array_equal(model.coefficients,np.asarray(payload['coefficient_matrix'],float))
            check=payload['serialization_check']
            require(check['passed'] is True and check['derivative_array_equal'] is True and check['max_absolute_derivative_error']==0,'Save/load consistency check failed')
            require(check['input_source']=='fitting_inputs_only','Unexpected serialization check inputs')
            require(payload['executable_model']['producer_source_sha256']==hashes['koopman_symbolic_Sep02.py'],'Native model source mismatch')
            require(read(folder/'equation_adapter.json')['evaluation_variant']=='native_dag_float64','SEEK evaluation used a rounded equation branch')
            metric_arguments=read(cap/'rollout_manifest.json')['metric_args']
            specs=[metric_arguments[i+1] for i,arg in enumerate(metric_arguments[:-1]) if arg=='--method' and metric_arguments[i+1].startswith('HANDI=')]
            expected_native_suffix='/runs/handi/rep_%02d/equations_eval.native.json'%rep
            require(len(specs)==1 and specs[0].split('=',1)[1].replace('\\','/').endswith(expected_native_suffix),'Captured predictions did not use the matching native model file')
            obs=folder/'diagnostics'
            completion=read(obs/'observer_completion.json')
            require(completion['completed'] is True and completion['source_unchanged'] is True,'Memory observer incomplete or source changed')
            samples=[]
            with (obs/'resource_trace.jsonl').open(encoding='utf-8') as stream:
                for line in stream:
                    data=json.loads(line)
                    if data.get('process_tree_rss_bytes') is not None:samples.append(float(data['process_tree_rss_bytes']))
            require(bool(samples),'No process-tree RSS samples');peak=max(samples)/1e9
            variant='native_dag_float64'
        verified.append(dict(method='SEEK' if method=='HANDI' else method,rep=rep,seed=seed,
                             MSE=float(row['MSE']),MSE_from_predictions=recovered,NMSE=float(row['NMSE']),
                             complexity=complexity,recorded_runtime_seconds=seconds,
                             process_tree_peak_GB=peak,evaluation_variant=variant))
    tracker.unchanged()
    summaries=[]
    reported={r['Method']:r for r in rows(work/'summary_median.csv')}
    for method in expected:
        name='SEEK' if method=='HANDI' else method;group=[r for r in verified if r['method']==name]
        median=statistics.median(r['MSE'] for r in group)
        require(equal_number(median,reported[method]['MSE_median']),'Reported median does not retain all runs')
        ranked=sorted(group,key=lambda r:(r['MSE'],r['seed']))
        fifth=ranked[4] if len(ranked)>=5 else None
        summaries.append(dict(method=name,runs=len(group),finite_MSE_runs=sum(math.isfinite(r['MSE']) for r in group),
                              median_MSE=median,median_recorded_runtime_seconds=statistics.median(r['recorded_runtime_seconds'] for r in group),
                              fifth_actual_seed=fifth['seed'] if fifth else '',fifth_actual_MSE=fifth['MSE'] if fifth else ''))
    write_csv(out/'verified_runs.csv',verified);write_csv(out/'verified_summary.csv',summaries)
    return dict(passed=True,result_dir=str(work),case=plan['case'],dt=plan['dt'],eval_dt=plan['sim_dt'],
                methods=args.expect_methods.split(','),repeats=args.expect_repeats,checked_runs=len(raw),
                prediction_MSE_crosschecks=len(raw),native_SEEK_models=sum(r['method']=='SEEK' for r in verified),
                historical_text_versions=historical_text_versions,
                nonfinite_MSE_is_model_failure_not_missing=True,training_performed_by_this_auditor=False,
                all_480_runs_validated=(len(raw)==480),summary=summaries)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-dir',type=Path,required=True)
    p.add_argument('--expect-methods',required=True,help='Public names separated by commas')
    p.add_argument('--expect-repeats',type=int,choices=(1,10),required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();out=a.output_dir.resolve()
    if out.exists():p.error('Choose a fresh audit output directory')
    out.mkdir(parents=True)
    try:report=audit(a,out)
    except Exception as exc:
        report=dict(passed=False,error=type(exc).__name__+': '+str(exc),training_performed_by_this_auditor=False)
        (out/'failure_traceback.txt').write_text(traceback.format_exc(),encoding='utf-8')
    (out/'acceptance_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
