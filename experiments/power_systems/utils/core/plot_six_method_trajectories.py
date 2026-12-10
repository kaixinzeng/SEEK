#!/usr/bin/env python3
"""Plot the exact rollouts captured from the unchanged original MSE evaluator."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = {'HANDI':'#50AAD8','PSE':'#d06569','WSINDy':'#C9A1CB',
          'SINDy':'#D8A0A7','PySR':'#F4B36B','EQL':'#4AB4B2'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def table(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def render(work, output_dir=None):
    work = Path(work).resolve()
    plan = read(work/'plan.json')
    # Keep the actual method subset from the saved plan.
    machines = plan['shape'][2]//2
    true = np.load(work/'test.npy',allow_pickle=False)
    coarse = np.load(work/'test_coarse.npy',allow_pickle=False)
    time = np.arange(true.shape[1])*plan['sim_dt']
    train_time = np.arange(coarse.shape[1])*plan['dt']
    output = Path(output_dir).resolve() if output_dir is not None else work/'plots'
    if output_dir is not None and output.exists():
        raise FileExistsError('Choose a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    manifest_base = output if output_dir is not None else work
    rows,files = [],[]
    for rec in plan['repeats']:
        rep,seed = rec['rep'],rec['seed']
        capture = work/'rollouts'/f'rep_{rep:02d}'
        manifest = read(capture/'rollout_manifest.json') if (capture/'rollout_manifest.json').exists() else {'trajectories':[]}
        predictions = {}
        for entry in manifest['trajectories']:
            name,index = entry['method'],entry['test_index']
            if entry['prediction_valid']:
                predicted = np.load(capture/entry['prediction_file'],allow_pickle=False)
                np.testing.assert_allclose(np.load(capture/'time.npy'),time,rtol=1e-12,atol=1e-12)
                if predicted.shape!=true[index].shape or not np.isfinite(predicted).all():
                    raise ValueError('Captured prediction dimensions/values differ from evaluation reference')
                predictions[name,index] = predicted
        metric = work/'mse'/f'rep_{rep:02d}'/f'{plan["case"]}_mse_all_dt{plan["dt"]:g}_simdt{plan["sim_dt"]:g}.csv'
        metric_rows = table(metric) if metric.exists() else []
        folder = output/f'rep_{rep:02d}'
        folder.mkdir(exist_ok=True)
        for index,truth in enumerate(true):
            fig,axes = plt.subplots(machines,2,figsize=(13,2.4*machines+1.8),sharex=True,layout='constrained')
            missing = []
            for name in plan['methods']:
                predicted = predictions.get((name,index))
                captured = next((e for e in manifest['trajectories'] if e['method']==name and e['test_index']==index),None)
                mse = float(np.mean((predicted-truth)**2)) if predicted is not None else float('inf') if captured else float('nan')
                variance = float(np.mean((truth-truth.mean(axis=0,keepdims=True))**2))
                rr = float(np.sqrt(mse/max(variance,1e-12)))
                if metric_rows and name in metric_rows[index]:
                    reported = float(metric_rows[index][name])
                    np.testing.assert_allclose(mse,reported,rtol=2e-8,atol=1e-12)
                rows.append({'Method':name,'rep':rep,'seed':seed,'test_index':index,
                             'original_trajectory_index':plan['test_idx'][index],
                             'prediction_valid':predicted is not None,'MSE':mse,
                             'relative_RMSE_centered':rr,
                             'status':'valid' if predicted is not None else 'invalid_rollout' if captured else 'missing_method'})
                if predicted is None:
                    missing.append(name+(' (invalid rollout)' if captured else ' (missing)'))
            for gen in range(machines):
                for col in range(2):
                    ax = axes[gen,col]
                    channel = gen+machines*col
                    ax.plot(time,truth[:,channel],color='black',lw=2,label='True reference')
                    ax.plot(train_time,coarse[index,:,channel],'o',color='black',ms=3,label='21 reference samples')
                    for name in plan['methods']:
                        if (name,index) in predictions:
                            ax.plot(time,predictions[name,index][:,channel],color=COLORS[name],lw=1.1,alpha=.85,
                                    label='SEEK' if name=='HANDI' else name)
                    ax.set_ylabel(f'delta_{gen+1} (rad)' if col==0 else f'omega_{gen+1} (rad/s)')
                    ax.grid(alpha=.2)
            for ax in axes[-1]:
                ax.set_xlabel('Time (s)')
            title = f'{plan["case"]} / {machines} machines | training dt={plan["dt"]:g} s | seed={seed} | held-out trajectory {plan["test_idx"][index]}'
            if missing:
                title += '\n'+', '.join(missing)
            fig.suptitle(title,fontsize=12)
            axes[0,0].legend(fontsize=8,ncol=2)
            for suffix in ['png','pdf']:
                file = folder/f'test_{index}_states.{suffix}'
                fig.savefig(file,dpi=160)
                files.append(file.relative_to(manifest_base).as_posix())
            plt.close(fig)
    with (output/'trajectory_errors.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    all_rows = table(work/'results_all_runs.csv')
    summary = {r['Method']:r for r in table(work/'summary_median.csv')}
    fig,axes = plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    for ax,metric,label in zip(axes,['MSE','NMSE','complexity'],['Trajectory MSE','Derivative NMSE','Equation complexity']):
        for index,name in enumerate(plan['methods']):
            values = np.array([float(r[metric] or 'nan') for r in all_rows if r['Method']==name])
            finite = values[np.isfinite(values)]
            jitter = np.linspace(-.12,.12,len(finite)) if len(finite)>1 else np.zeros(len(finite))
            ax.scatter(index+jitter,finite,color=COLORS[name],s=30,alpha=.8)
            median = float(summary[name][metric+'_median'])
            if np.isfinite(median):
                ax.plot([index-.2,index+.2],[median,median],color='black',lw=2)
            failures = int(np.isinf(values).sum())
            missing = int(np.isnan(values).sum())
            ax.text(index,1.01,f'inf:{failures}\nmissing:{missing}',ha='center',fontsize=8,transform=ax.get_xaxis_transform())
        if metric!='complexity':
            ax.set_yscale('symlog',linthresh=1e-8)
        ax.set_xticks(range(len(plan['methods'])),['SEEK' if m=='HANDI' else m for m in plan['methods']],rotation=35,ha='right')
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    fig.suptitle(f'{plan["case"]} dt={plan["dt"]:g} s | All repetitions; black bars = original reported medians\nNonfinite/missing values are counted and retained in CSV summaries',fontsize=11)
    for suffix in ['png','pdf']:
        file = output/f'metric_summary.{suffix}'
        fig.savefig(file,dpi=160)
        files.append(file.relative_to(manifest_base).as_posix())
    plt.close(fig)
    manifest = {'source_result_dir':str(work), 'plot_path_base':str(manifest_base), 'plots':files,'trajectory_error_rows':len(rows),'training_dt':plan['dt'],
                'evaluation_dt':plan['sim_dt'],'evaluation_duration':20*plan['dt'],
                'prediction_source':'Exact original compute_mse.py simulation calls; no independent resimulation/clipping',
                'invalid_predictions_are_not_drawn':True,'csv_mse_crosscheck':True}
    (output/'plot_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-dir',type=Path,required=True)
    render(p.parse_args().result_dir)
