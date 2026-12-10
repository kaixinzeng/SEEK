#!/usr/bin/env python3
"""Plot HANDI alone using the saved exact test predictions of a median-representative run."""
import argparse
import csv
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HANDI_COLOR = '#50AAD8'

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def close(actual,reported,label):
    if not math.isclose(actual,reported,rel_tol=5e-8,abs_tol=1e-20):
        raise ValueError(f'{label}: saved prediction MSE={actual:.17g}, reported={reported:.17g}; refusing to draw inconsistent data')

def locate(project,job):
    if not job or not job.isdigit():
        raise ValueError('--job-id must be the completed Slurm job number')
    candidates = [p for p in (Path(project)/'results').glob('*_'+job) if (p/'plan.json').is_file()]
    if len(candidates)!=1:
        raise ValueError(f'Job {job}: expected one result directory, found {candidates}. Use --result-dir for an explicit directory.')
    plan = read_json(candidates[0]/'plan.json')
    if str(plan.get('slurm_resources',{}).get('SLURM_JOB_ID'))!=job:
        raise ValueError('Result directory job ID differs from plan.json')
    return candidates[0].resolve()

def select_run(work,central):
    plan = read_json(work/'plan.json')
    if plan['inner_seeds']!=list(range(42,52)) or len(plan['repeats'])!=10 or 'HANDI' not in plan['methods']:
        raise ValueError('Expected ten HANDI repeats with seeds42-51')
    expected = {(int(r['rep']),int(r['seed'])) for r in plan['repeats']}
    records = [r for r in read_csv(work/'results_all_runs.csv') if r['Method']=='HANDI']
    if len(records)!=10 or {(int(r['rep']),int(r['seed'])) for r in records}!=expected:
        raise ValueError('Missing/duplicate HANDI results; do not compute a ten-run median from an incomplete subset')
    for row in records:
        row['rep'],row['seed'],row['MSE'] = int(row['rep']),int(row['seed']),float(row['MSE'])
        status = read_json(work/'runs/handi'/f"rep_{row['rep']:02d}"/'status.json')
        if row['status']!='complete' or status.get('status')!='complete' or status.get('seed')!=row['seed']:
            raise ValueError(f'Incomplete/mismatched HANDI rep{row["rep"]}, seed{row["seed"]}')
        if not math.isfinite(row['MSE']) or row['MSE']<0:
            raise ValueError('At least one HANDI MSE is missing/nonfinite/negative. Inspect the failed run; it will not be silently excluded.')
    ranked = sorted(records,key=lambda r:(r['MSE'],r['seed']))
    median = float(np.median([r['MSE'] for r in ranked]))
    summary = [r for r in read_csv(work/'summary_median.csv') if r['Method']=='HANDI']
    if len(summary)!=1:
        raise ValueError('Missing/duplicate HANDI summary')
    close(median,float(summary[0]['MSE_median']),'Ten-run median vs summary_median.csv')
    # An even-sample median is the average of ranks5 and6. Neither seed is a unique median seed.
    selected = ranked[4 if central=='lower' else 5]
    return plan,ranked,selected,median

def prepare_inputs(work,central):
    plan,ranked,selected,median = select_run(work,central)
    files = [work/'plan.json',work/'results_all_runs.csv',work/'summary_median.csv',
        work/'test.npy',work/'test_coarse.npy']
    for name in ['test.npy','test_coarse.npy']:
        expected = plan.get('input_checksums',{}).get(name)
        if expected is None or digest(work/name)!=expected:
            raise ValueError('Evaluation input missing a matching plan checksum: '+name)
    true = np.load(work/'test.npy',allow_pickle=False)
    coarse = np.load(work/'test_coarse.npy',allow_pickle=False)
    dim = plan['shape'][2]
    if dim%2 or true.ndim!=3 or true.shape[0]!=2 or true.shape[2]!=dim or coarse.shape!=(2,21,dim):
        raise ValueError('Expected two held-out trajectories in blocked angle/speed order and 21 training times')
    stride = round(plan['dt']/plan['sim_dt'])
    if stride<1 or not np.isclose(stride*plan['sim_dt'],plan['dt']) or true.shape[1]!=20*stride+1:
        raise ValueError('Unexpected dense evaluation grid')
    np.testing.assert_array_equal(coarse,true[:,::stride])
    if not np.isfinite(true).all() or not np.isfinite(coarse).all():
        raise ValueError('Nonfinite reference data')
    rep,seed = selected['rep'],selected['seed']
    capture = work/'rollouts'/f'rep_{rep:02d}'
    manifest_path = capture/'rollout_manifest.json'
    manifest = read_json(manifest_path)
    if manifest.get('completed') is not True or manifest['metric_sha256']!=plan['source_hashes']['compute_mse.py']:
        raise ValueError('Capture incomplete or used a different MSE evaluator')
    time = np.load(capture/'time.npy',allow_pickle=False)
    np.testing.assert_allclose(time,np.arange(true.shape[1])*plan['sim_dt'],rtol=1e-12,atol=1e-12)
    files += [manifest_path,capture/'time.npy']
    entries = [e for e in manifest['trajectories'] if e['method']=='HANDI']
    if len(entries)!=2 or {e['test_index'] for e in entries}!={0,1}:
        raise ValueError('Expected two captured HANDI test predictions')
    metric_path = work/'mse'/f'rep_{rep:02d}'/f'{plan["case"]}_mse_all_dt{plan["dt"]:g}_simdt{plan["sim_dt"]:g}.csv'
    metric = read_csv(metric_path)
    if len(metric)!=2:
        raise ValueError('Expected two per-test MSE rows')
    files.append(metric_path)
    predictions,errors = {},[]
    for index in range(2):
        entry = next(e for e in entries if e['test_index']==index)
        if entry.get('prediction_valid') is not True or not entry.get('prediction_file'):
            raise ValueError('Selected representative has an invalid/missing prediction; no alternative seed will be substituted')
        path = (capture/entry['prediction_file']).resolve()
        if not path.is_relative_to(capture.resolve()):
            raise ValueError('Prediction path escapes the selected capture directory')
        prediction = np.load(path,allow_pickle=False)
        if prediction.shape!=true[index].shape or not np.isfinite(prediction).all():
            raise ValueError('Invalid prediction shape/values')
        mse = float(np.mean((prediction-true[index])**2))
        close(mse,float(metric[index]['HANDI']),f'test{index} MSE')
        variance = float(np.mean((true[index]-true[index].mean(axis=0,keepdims=True))**2))
        rr = math.sqrt(mse/max(variance,1e-12))
        errors.append({'test_index':index,'original_trajectory_index':plan['test_idx'][index],
            'MSE':mse,'centered_relative_RMSE':rr})
        predictions[index] = prediction
        files.append(path)
    close(float(np.mean([e['MSE'] for e in errors])),selected['MSE'],'Selected run mean of two test MSEs')
    return plan,ranked,selected,median,true,coarse,time,predictions,errors,files

def render(work,central='lower',output=None):
    work = Path(work).resolve()
    plan,ranked,selected,median,true,coarse,time,predictions,errors,files = prepare_inputs(work,central)
    source_hashes = {str(p):digest(p) for p in files}
    rep,seed = selected['rep'],selected['seed']
    output = Path(output).resolve() if output else work/'plots'/f'handi_median_seed{seed}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    if output.exists():
        raise FileExistsError('Choose a fresh output directory: '+str(output))
    output.mkdir(parents=True)
    machines = plan['shape'][2]//2
    plot_files = []
    for index in range(2):
        fig = plt.figure(figsize=(13,2.2*machines+1.8),layout='constrained')
        grid = fig.add_gridspec(machines+1,2,height_ratios=[.65]+[1]*machines)
        header = fig.add_subplot(grid[0,:])
        header.set_axis_off()
        title = (f'{plan["case"]} / {machines} machines | SEEK | dt={plan["dt"]:g} s | seed={seed} (rep={rep:02d})\n'
            f'Test {index}, original trajectory {plan["test_idx"][index]} | MSE={errors[index]["MSE"]:.4e} | '
            f'centered relative RMSE={errors[index]["centered_relative_RMSE"]:.4g}')
        header.text(.5,.96,title,transform=header.transAxes,ha='center',va='top',fontsize=12)
        handles = [Line2D([],[],color='#303030',lw=1.8,label='Reference'),
            Line2D([],[],color='#303030',marker='o',ls='None',ms=4,label='Reference at 21 sparse times'),
            Line2D([],[],color=HANDI_COLOR,ls='--',lw=1.7,label='SEEK prediction')]
        header.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,-.02),ncol=3,frameon=False,fontsize=10)
        first = None
        for gen in range(machines):
            for col in range(2):
                ax = fig.add_subplot(grid[gen+1,col],sharex=first)
                if first is None:
                    first = ax
                channel = gen+machines*col
                ax.plot(time,true[index,:,channel],color='#303030',lw=1.8)
                ax.plot(np.arange(21)*plan['dt'],coarse[index,:,channel],'o',color='#303030',ms=3.5)
                ax.plot(time,predictions[index][:,channel],color=HANDI_COLOR,ls='--',lw=1.7)
                ax.set_ylabel(f'delta{gen+1} (rad)' if col==0 else f'omega{gen+1} (rad/s)')
                ax.grid(alpha=.2)
                if gen==0:
                    ax.set_title('Rotor angle' if col==0 else 'Angular speed deviation',fontsize=11)
                if gen==machines-1:
                    ax.set_xlabel('Time (s)')
                else:
                    ax.tick_params(labelbottom=False)
        for suffix in ['png','pdf']:
            filename = f'handi_seed{seed}_rep{rep:02d}_test_{index}_states.{suffix}'
            fig.savefig(output/filename,dpi=180)
            plot_files.append(filename)
        plt.close(fig)
    with (output/'handi_10runs_sorted_by_mse.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=['rank','rep','seed','MSE','selected'])
        writer.writeheader()
        writer.writerows({'rank':i+1,'rep':r['rep'],'seed':r['seed'],'MSE':r['MSE'],'selected':r['rep']==rep} for i,r in enumerate(ranked))
    information = {'source_result_dir':str(work),'case':plan['case'],'dt':plan['dt'],'evaluation_dt':plan['sim_dt'],
        'method':'HANDI','runs_used':10,'seed_range':[42,51],'median_MSE':median,
        'selected_seed':seed,'selected_rep':rep,'selected_run_MSE':selected['MSE'],
        'selected_run_MSE_equals_median':selected['MSE']==median,
        'central_candidates':[{'rank':i+1,'rep':ranked[i]['rep'],'seed':ranked[i]['seed'],'MSE':ranked[i]['MSE']} for i in [4,5]],
        'selection_rule':f'Sort by MSE then seed; choose rank {5 if central=="lower" else 6} of 10. The median is the average of ranks 5 and 6, not a unique seed.',
        'test_errors':errors,'plots':plot_files,'colors':{'HANDI':HANDI_COLOR,'Reference':'#303030'},
        'prediction_source':'Saved exact original compute_mse.py rollout; no retraining/resimulation/smoothing.',
        'input_sha256':source_hashes}
    if source_hashes!={str(p):digest(p) for p in files}:
        raise RuntimeError('Source files changed during plotting')
    (output/'selection.json').write_text(json.dumps(information,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(f'[median] HANDI ten-run MSE median={median:.12g}',flush=True)
    print(f'[selected] rank={5 if central=="lower" else 6}; rep={rep:02d}; seed={seed}; run MSE={selected["MSE"]:.12g}',flush=True)
    print('[central candidates] '+json.dumps(information['central_candidates']),flush=True)
    print('[output] '+str(output),flush=True)
    return information,output

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir',type=Path)
    parser.add_argument('--project-dir',type=Path,default=Path.cwd())
    parser.add_argument('--job-id',help='Locate the exact completed job result, not the latest pointer')
    parser.add_argument('--central',choices=['lower','upper'],default='lower',help='Choose lower/upper central run (rank5/rank6); default lower')
    parser.add_argument('--output',type=Path,help='Fresh output directory; default a new folder under result/plots')
    args = parser.parse_args()
    if bool(args.result_dir)==bool(args.job_id):
        parser.error('Specify exactly one of --result-dir or --job-id')
    work = args.result_dir if args.result_dir else locate(args.project_dir.resolve(),args.job_id)
    render(work,args.central,args.output)
