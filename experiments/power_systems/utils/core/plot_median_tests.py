#!/usr/bin/env python3
"""Compare each method's central ten-run representative using exact saved test predictions."""
import argparse
import math
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from beginner_support import ROOT,CASE_IDS,METHOD_ORDER,COLORS,configuration,project,latest_result,read,save,write_csv
from plot_result_support import Auditor
from collect_and_plot import load_case

def render(work,cfg,methods,central='lower',output=None):
    audit=Auditor()
    rows=load_case(work,cfg,audit)
    plan=audit.json(work/'plan.json')
    truth=audit.array(work/'test.npy')
    coarse=audit.array(work/'test_coarse.npy')
    time=np.arange(truth.shape[1])*plan['sim_dt']
    selection=[]
    ranked_rows=[]
    predictions={}
    for method in methods:
        group=sorted([r for r in rows if r['Method']==method],key=lambda r:(r['MSE'],r['seed']))
        median=(group[4]['MSE']+group[5]['MSE'])/2
        rank=4 if central=='lower' else 5
        if math.isinf(median) and math.isfinite(group[rank]['MSE']):
            rank=5
        chosen=group[rank]
        cap=work/'rollouts'/f"rep_{chosen['rep']:02d}"
        manifest=audit.json(cap/'rollout_manifest.json')
        selected_errors=[]
        for index in range(2):
            entry=next(e for e in manifest['trajectories'] if e['method']==method and e['test_index']==index)
            predictions[method,index]=audit.array(cap/entry['prediction_file']) if entry['prediction_valid'] else None
            pred=predictions[method,index]
            mse=float(np.mean((pred-truth[index])**2)) if pred is not None else float('inf')
            selected_errors.append({'test_index':index,'prediction_valid':pred is not None,'MSE':mse})
        selection.append(dict(Method=method,seed=chosen['seed'],rep=chosen['rep'],rank=rank+1,
                              median_all_10=median,selected_run_MSE=chosen['MSE'],tests=selected_errors))
        for i,row in enumerate(group):
            ranked_rows.append(dict(Method=method,rank=i+1,seed=row['seed'],rep=row['rep'],MSE=row['MSE'],selected=i==rank))
    output=output or work/'plots'/('median_tests_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    if output.exists():
        raise FileExistsError('Choose a fresh output folder')
    output.mkdir(parents=True)
    styles=['--','-.',':','-',(0,(4,2)),(0,(1,1))]
    for index in range(2):
        n=cfg['machines']
        fig=plt.figure(figsize=(15,2.2*n+2.5))
        grid=fig.add_gridspec(n+1,2,height_ratios=[1]+[1]*n)
        header=fig.add_subplot(grid[0,:])
        header.axis('off')
        header.text(.5,.95,f"{n} machines ({plan['case']}) | dt={plan['dt']:g} s | evaluation h={plan['sim_dt']:g} s\n"
             f"Held-out test {index}, original trajectory {plan['test_idx'][index]} | independent central run per method",
             ha='center',va='top',fontsize=12)
        handles=[Line2D([],[],color='#303030',lw=1.8,label='Reference'),
                 Line2D([],[],color='#303030',marker='o',ls='',label='21 reference samples')]
        for method,ls in zip(methods,styles):
            record=next(r for r in selection if r['Method']==method)
            valid=record['tests'][index]['prediction_valid']
            display_method="SEEK" if method=="HANDI" else method
            text=f"{display_method}: seed{record['seed']}, rank{record['rank']}, MSE={record['tests'][index]['MSE']:.3g}"
            if not valid:
                text+=' (invalid rollout; no curve)'
            handles.append(Line2D([],[],color=COLORS[method],ls=ls,lw=1.5,label=text))
        header.legend(handles=handles,loc='lower center',ncol=2,fontsize=9,frameon=False)
        for machine in range(n):
            for col in range(2):
                ax=fig.add_subplot(grid[machine+1,col])
                channel=machine+col*n
                ax.plot(time,truth[index,:,channel],color='#303030',lw=1.8)
                ax.plot(np.arange(21)*plan['dt'],coarse[index,:,channel],'o',color='#303030',ms=3)
                for method,ls in zip(methods,styles):
                    pred=predictions[method,index]
                    if pred is not None:
                        ax.plot(time,pred[:,channel],color=COLORS[method],ls=ls,lw=1.5)
                ax.set_ylabel(f'delta{machine+1} (rad)' if col==0 else f'omega{machine+1} (rad/s)')
                ax.grid(alpha=.2)
                if machine==0:
                    ax.set_title('Rotor angle' if col==0 else 'Angular speed deviation')
                if machine==n-1:
                    ax.set_xlabel('Time (s)')
                else:
                    ax.tick_params(labelbottom=False)
        fig.subplots_adjust(left=.085,right=.99,bottom=.06,top=.97,hspace=.45,wspace=.25)
        for ext in ['png','pdf']:
            fig.savefig(output/f'test_{index}_median_comparison.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    audit.unchanged()
    write_csv(output/'ranked_10runs.csv',ranked_rows)
    save(output/'selection.json',{'case':plan['case'],'dt':plan['dt'],'evaluation_dt':plan['sim_dt'],
         'selection':selection,'rule':'Median of 10 is mean of ranks5/6, usually no exact seed. Choose lower/upper central actual run; if median=inf choose central inf rather than silently substituting a finite run.',
         'prediction_source':'Exact saved original compute_mse.py rollouts; no training or re-integration',
         'input_sha256':audit.hashes,'inputs_unchanged':True})
    print('[median test plots] '+str(output),flush=True)
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',choices=['dt001','mixed_dt'],required=True)
    p.add_argument('--case',choices=CASE_IDS,required=True)
    p.add_argument('--methods',default='HANDI,PSE,PySR')
    p.add_argument('--central',choices=['lower','upper'],default='lower')
    p.add_argument('--result-dir',type=Path)
    p.add_argument('--output-dir',type=Path)
    args=p.parse_args()
    methods=args.methods.split(',')
    if any(m not in METHOD_ORDER for m in methods) or len(methods)!=len(set(methods)):
        p.error('Unknown or duplicate method')
    work=args.result_dir.resolve() if args.result_dir else latest_result(args.protocol,args.case)[0]
    render(work,configuration(project(args.protocol,args.case)),methods,args.central,args.output_dir)
