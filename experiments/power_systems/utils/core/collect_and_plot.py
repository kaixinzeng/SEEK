#!/usr/bin/env python3
"""Audit native ten-run results, aggregate without dropping failures, and draw all figures."""
import argparse
import math
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from beginner_support import ROOT,CASE_IDS,METHOD_ORDER,COLORS,configuration,project,latest_result,sha,read,save,table,write_csv
from plot_result_support import Auditor,native_time,TIME_FIELDS,TIME_SCOPE
import figure_style

def load_case(work,cfg,audit):
    work=Path(work).resolve()
    plan=audit.json(work/'plan.json')
    if plan['configuration']!=cfg or plan['protocol_id']!=cfg['protocol'] or plan['case']!=cfg['case_tag']:
        raise ValueError('Wrong case/dt/protocol: '+str(work))
    if plan['dt']!=cfg['dt'] or plan['sim_dt']!=cfg['eval_dt'] or plan['inner_seeds']!=list(range(42,52)):
        raise ValueError('Wrong dt/seeds in plan')
    if plan['shape']!=[12,21,2*cfg['machines']] or plan['n_pool']!=10 or plan['n_test']!=2:
        raise ValueError('Wrong pool/test shapes')
    for name,digest in plan['input_checksums'].items():
        if sha(audit.track(work/name))!=digest:
            raise ValueError('Changed input: '+name)
    if not audit.json(work/'completion.json')['all_commands_succeeded']:
        raise ValueError('Some algorithm/evaluator commands failed; use show_results.py first')
    if not audit.json(work/'workflow_completion.json')['plots_completed']:
        raise ValueError('Per-run plots not completed')
    raw=table(audit.track(work/'results_all_runs.csv'))
    keys={(r['Method'],int(r['rep']),int(r['seed'])) for r in raw}
    if len(raw)!=60 or len(keys)!=60 or keys!={(m,r,42+r) for m in METHOD_ORDER for r in range(10)}:
        raise ValueError('Expected six methods times ten unique repeats, seeds42-51')
    truth=audit.array(work/'test.npy')
    coarse=audit.array(work/'test_coarse.npy')
    pool=audit.array(work/'pool.npy')
    stride=int(round(cfg['dt']/cfg['eval_dt']))
    if truth.shape!=(2,20*stride+1,2*cfg['machines']):
        raise ValueError('Wrong dense test reference')
    np.testing.assert_array_equal(coarse,truth[:,::stride])
    order=np.arange(12)
    np.random.RandomState(42).shuffle(order)
    if plan['test_idx']!=order[:2].tolist() or plan['pool_idx']!=order[2:].tolist():
        raise ValueError('Wrong outer split')
    for rep,record in enumerate(plan['repeats']):
        order=np.arange(10)
        np.random.RandomState(42+rep).shuffle(order)
        if record['train_pool_indices']!=order[3:].tolist() or record['validation_pool_indices']!=order[:3].tolist():
            raise ValueError('Wrong inner split')
        split=work/'splits'/f'rep_{rep:02d}'
        np.testing.assert_array_equal(audit.array(split/'train.npy'),pool[order[3:]])
        np.testing.assert_array_equal(audit.array(split/'validation.npy'),pool[order[:3]])
    captures={}
    for rep in range(10):
        cap=work/'rollouts'/f'rep_{rep:02d}'
        manifest=audit.json(cap/'rollout_manifest.json')
        if not manifest['completed'] or manifest['metric_sha256']!=plan['source_hashes']['compute_mse.py']:
            raise ValueError('Incomplete capture or wrong MSE source')
        entries=manifest['trajectories']
        if len(entries)!=12 or {(e['method'],e['test_index']) for e in entries}!={(m,i) for m in METHOD_ORDER for i in (0,1)}:
            raise ValueError('Missing or duplicate captured test predictions')
        np.testing.assert_allclose(audit.array(cap/'time.npy'),np.arange(truth.shape[1])*cfg['eval_dt'],atol=1e-12,rtol=1e-10)
        captures[rep]=(cap,entries)
    output=[]
    for row in raw:
        method,rep,seed=row['Method'],int(row['rep']),int(row['seed'])
        mse,nmse,complexity=[float(row[k]) for k in ['MSE','NMSE','complexity']]
        run=work/'runs'/method.lower()/f'rep_{rep:02d}'
        status=audit.json(run/'status.json')
        if row['status']!='complete' or status!={'status':'complete','seed':seed} or math.isnan(mse) or mse<0:
            raise ValueError('Incomplete run/missing MSE: '+str(run))
        if not math.isfinite(complexity) or complexity<=0 or audit.json(run/'complexity.json')['total_complexity']!=complexity:
            raise ValueError('Wrong complexity')
        seconds,timefile,timefield=native_time(audit,run,method,seed,cfg['dt'],2*cfg['machines'])
        cap,entries=captures[rep]
        errors=[]
        invalid=[]
        for entry in [e for e in entries if e['method']==method]:
            index=entry['test_index']
            if not entry['prediction_valid']:
                if entry['prediction_file'] is not None:
                    raise ValueError('Invalid prediction must have no file')
                errors.append(float('inf'))
                invalid.append(index)
            else:
                path=(cap/entry['prediction_file']).resolve()
                if not path.is_relative_to(cap):
                    raise ValueError('Prediction path escapes result directory')
                pred=audit.array(path)
                if pred.shape!=truth[index].shape or not np.isfinite(pred).all():
                    raise ValueError('Wrong saved prediction')
                errors.append(float(np.mean((pred-truth[index])**2)))
        recovered=float(np.mean(errors))
        if not ((math.isinf(mse) and math.isinf(recovered)) or math.isclose(mse,recovered,rel_tol=2e-7,abs_tol=1e-14)):
            raise ValueError('Reported MSE differs from saved test prediction')
        output.append(dict(case='case'+cfg['case'],machines=cfg['machines'],dt=cfg['dt'],eval_dt=cfg['eval_dt'],
              horizon_seconds=20*cfg['dt'],job_id=plan['slurm_resources']['SLURM_JOB_ID'],source_case_tag=plan['case'],
              Method=method,rep=rep,seed=seed,status=row['status'],MSE=mse,NMSE=nmse,complexity=complexity,
              train_seconds=seconds,valid_test_count=2-len(invalid),invalid_test_indices=','.join(map(str,invalid)),
              result_dir=str(work),timing_file=timefile,timing_field=timefield,configured_workers=cfg['workers'],
              parallel_repeats=plan['parallel_repeats']))
    print(f"[verified] case{cfg['case']} dt={cfg['dt']}: 60 paired runs, exact saved rollouts/native times",flush=True)
    return output

def summarize(rows):
    output=[]
    for case in ['case'+c for c in CASE_IDS]:
        for method in METHOD_ORDER:
            group=[r for r in rows if r['case']==case and r['Method']==method]
            if not group:
                continue
            first=group[0]
            values=np.array([r['MSE'] for r in group])
            finite=values[np.isfinite(values)]
            ordered=np.sort(values)
            median=float((ordered[4]+ordered[5])/2)
            output.append(dict(case=case,machines=first['machines'],dt=first['dt'],horizon_seconds=first['horizon_seconds'],
                Method=method,runs_expected=10,runs_completed=10,MSE_finite_runs=len(finite),
                MSE_nonfinite_runs=10-len(finite),MSE_median_all_10=median,
                NMSE_median_all_10=float(np.median([r['NMSE'] for r in group])),
                NMSE_finite_runs=sum(math.isfinite(r['NMSE']) for r in group),
                MSE_median_finite_only=float(np.median(finite)) if len(finite) else float('nan'),
                MSE_Q1_finite_only=float(np.quantile(finite,.25)) if len(finite) else float('nan'),
                MSE_Q3_finite_only=float(np.quantile(finite,.75)) if len(finite) else float('nan'),
                train_seconds_median=float(np.median([r['train_seconds'] for r in group])),
                complexity_median=float(np.median([r['complexity'] for r in group])),
                nonfinite_seeds=','.join(str(r['seed']) for r in group if not math.isfinite(r['MSE']))))
    return output

def scaling(rows,protocol,output):
    color=COLORS['HANDI']
    subset=[r for r in rows if r['Method']=='HANDI']
    stats=[]
    for case in ['case'+c for c in CASE_IDS]:
        group=[r for r in subset if r['case']==case]
        if not group:
            continue
        record={k:group[0][k] for k in ['case','machines','dt','horizon_seconds','configured_workers','parallel_repeats']}
        for metric in ['train_seconds','MSE','complexity']:
            values=np.array([r[metric] for r in group])
            finite=values[np.isfinite(values)]
            record[metric+'_finite_runs']=len(finite)
            record[metric+'_median']=float(np.median(values))
            record[metric+'_Q1_finite']=float(np.quantile(finite,.25)) if len(finite) else np.nan
            record[metric+'_Q3_finite']=float(np.quantile(finite,.75)) if len(finite) else np.nan
        record['complexity_per_equation']=record['complexity_median']/(2*record['machines'])
        stats.append(record)
    write_csv(output/'handi_all_runs.csv',subset)
    write_csv(output/'handi_scaling_summary.csv',stats)
    fig,axes=plt.subplots(1,3,figsize=(15.5,6.3))
    metrics=['train_seconds','MSE','complexity']
    labels=['Recorded training/search time (s)','Test trajectory MSE','Total equation complexity']
    for ax,metric,label in zip(axes,metrics,labels):
        points=[]
        for i,case in enumerate(['case'+c for c in CASE_IDS]):
            group=[r for r in subset if r['case']==case]
            if not group:
                continue
            values=np.array([r[metric] for r in group])
            finite=values[np.isfinite(values)]
            ax.scatter(np.full(len(finite),i),finite,s=27,color=color,alpha=.42)
            stat=next(r for r in stats if r['case']==case)
            med=stat[metric+'_median']
            q1,q3=stat[metric+'_Q1_finite'],stat[metric+'_Q3_finite']
            if math.isfinite(med):
                ax.plot([i,i],[q1,q3],color=color)
                ax.plot([i-.07,i+.07],[q1,q1],color=color)
                ax.plot([i-.07,i+.07],[q3,q3],color=color)
                points.append((i,med))
            else:
                ax.text(i,.98,'nonfinite median',transform=ax.get_xaxis_transform(),ha='center',fontsize=8)
        if points:
            ax.plot(*zip(*points),'-D',color=color,ms=7,label='Median; bars: finite Q1–Q3')
        if metric!='complexity':
            ax.set_yscale('log')
        ax.set_ylabel(label)
        ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
        specs=[configuration(project(protocol,c)) for c in CASE_IDS]
        ax.set_xticks(range(4),[f"{c['machines']} machines\n(case{c['case']})\ndt={c['dt']:g} s" for c in specs])
        ax.set_title({'train_seconds':'(a) Training/search time','MSE':'(b) Test trajectory error','complexity':'(c) Model size'}[metric])
        ax.set_xlim(-.3,3.3)
    fig.suptitle('SEEK across power-system sizes | '+protocol+'\n10 paired repetitions per available case, seeds42–51',fontsize=15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.87),frameon=False)
    settings=' | '.join(f"{s['case']}: workers{s['configured_workers']}, parallel{s['parallel_repeats']}" for s in stats)
    fig.text(.5,.035,settings+'\nDifferent topology/dynamics and recorded resources; connected points are descriptive, not a size-only scaling law.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.07,right=.98,bottom=.25,top=.73,wspace=.29)
    for ext in ['png','pdf']:
        fig.savefig(output/f'handi_scaling.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,5.2))
    for i,stat in enumerate(stats):
        group=[r for r in subset if r['case']==stat['case']]
        values=np.array([r['complexity']/(2*r['machines']) for r in group])
        ax.scatter(np.full(10,i),values,color=color,alpha=.42,s=27)
    ax.plot(range(len(stats)),[s['complexity_per_equation'] for s in stats],'-D',color=color)
    ax.set_xticks(range(len(stats)),[f"{s['machines']} machines\n({s['case']})" for s in stats])
    ax.set_ylabel('Equation complexity / state dimension')
    ax.set_title('SEEK | '+protocol+' | ten-run medians')
    ax.grid(axis='y',alpha=.2)
    for ext in ['png','pdf']:
        fig.savefig(output/f'handi_complexity_per_equation.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',choices=['dt001','mixed_dt'],required=True)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--result-map',type=Path,help='Optional JSON {case9: exact result path, ...}; do not mix dt/protocols')
    args=p.parse_args()
    output=args.output_dir or ROOT/'reports'/args.protocol/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output=output.resolve()
    if output.exists():
        raise FileExistsError('Choose a fresh report directory')
    audit=Auditor()
    rows=[]
    missing=[]
    override=read(args.result_map) if args.result_map else {}
    for case in CASE_IDS:
        cfg=configuration(project(args.protocol,case))
        try:
            if 'case'+case in override:
                work=Path(override['case'+case]).resolve()
            else:
                work,pointer=latest_result(args.protocol,case)
                if pointer['state']!='complete':
                    raise ValueError('Latest full run is '+pointer['state'])
        except (FileNotFoundError,ValueError) as error:
            missing.append({'case':'case'+case,'reason':str(error)})
            print('[missing] case'+case+': '+str(error),flush=True)
            continue
        # A wrong dt/seed/checksum is an error, never silently a missing case.
        rows.extend(load_case(work,cfg,audit))
    if not rows:
        raise ValueError('No completed six-method ten-run case. Run show_results.py first.')
    summary=summarize(rows)
    output.mkdir(parents=True)
    figures=output/'figures'
    figures.mkdir()
    write_csv(output/'all_runs.csv',rows)
    write_csv(output/'summary.csv',summary)
    write_csv(output/'timing_definitions.csv',[dict(Method=m,file=TIME_FIELDS[m][0],field=TIME_FIELDS[m][1],scope=TIME_SCOPE[m]) for m in METHOD_ORDER])
    figure_style.CASES=[('case'+c,configuration(project(args.protocol,c))['machines'],configuration(project(args.protocol,c))['dt'],None) for c in CASE_IDS]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.axisbelow':True})
    files=[]
    figure_style.draw_boxes(rows,summary,figures,files)
    figure_style.draw_bubbles(rows,summary,figures,files)
    scaling(rows,args.protocol,figures)
    audit.unchanged()
    save(output/'provenance.json',{'protocol':args.protocol,'rows':len(rows),'missing':missing,
         'source_sha256':audit.hashes,'inputs_unchanged':True,'training_performed':False,
         'method_order':METHOD_ORDER,'colors':COLORS,'bubble_area':figure_style.size_scale(rows).settings,
         'median_policy':'All 10 trials, including inf; finite-only boxes/quantiles explicitly labeled',
         'timing_policy':'Native timing scopes differ by method; recorded resource settings are exported'})
    save(ROOT/'reports'/args.protocol/'latest_report.json',{'report_dir':str(output)})
    print('[report] '+str(output),flush=True)
    print('[figures] '+str(figures),flush=True)

if __name__=='__main__':
    main()
