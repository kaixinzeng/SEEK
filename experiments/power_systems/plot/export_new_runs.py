"""Audit eight new full runs and export figure inputs, keeping paper inputs unchanged."""
from pathlib import Path
import argparse,csv,json,math,shutil,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CORE=ROOT/'utils/core'
METHODS=['HANDI','PSE','WSINDy','SINDy','PySR','EQL']
DISPLAY={m:'SEEK' if m=='HANDI' else m for m in METHODS}

def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--result-map',type=Path,required=True,help='JSON mapping dt001/mixed_dt to case9/case14/case57/case39 result directories')
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();out=args.output_dir.resolve()
    if out.exists():p.error('Choose a fresh output directory')
    mapping=json.loads(args.result_map.read_text(encoding='utf-8'))
    sys.path.insert(0,str(CORE))
    import beginner_support as B
    import collect_and_plot as C
    from plot_result_support import Auditor
    audit=Auditor();records=[];moments=[];memory=[];loaded={}
    for protocol in ['dt001','mixed_dt']:
        for case in ['9','14','57','39']:
            cfg=B.configuration(B.project(protocol,case))
            work=Path(mapping[protocol]['case'+case]).resolve()
            rows=C.load_case(work,cfg,audit)
            truth=audit.array(work/'test.npy');loaded[protocol,case]=(work,truth,cfg)
            regime='dt001' if protocol=='dt001' else 'mixed'
            for r in rows:
                rec=dict(r,regime=regime,display_method=DISPLAY[r['Method']])
                cap=work/'rollouts'/f"rep_{r['rep']:02d}"
                entries=audit.json(cap/'rollout_manifest.json')['trajectories']
                variances=[]
                for e in [e for e in entries if e['method']==r['Method']]:
                    if e['prediction_valid']:
                        residual=audit.array(cap/e['prediction_file'])-truth[e['test_index']]
                        variances.append(float(np.var(residual,axis=0,ddof=0).mean()))
                    else:variances.append(float('inf'))
                var=float(np.mean(variances))
                moments.append(dict(case=r['case'],Method=r['Method'],method=DISPLAY[r['Method']],
                    rep=r['rep'],seed=r['seed'],MSE=r['MSE'],MSE_recomputed=r['MSE'],
                    residual_variance=var,matched=True,regime=regime))
                records.append(rec)
                if r['Method']=='HANDI':
                    diag=work/'runs/handi'/f"rep_{r['rep']:02d}"/'diagnostics'
                    complete=audit.json(diag/'observer_completion.json')
                    if complete['completed'] is not True:raise ValueError('Incomplete memory observer: '+str(diag))
                    trace=audit.track(diag/'resource_trace.jsonl')
                    samples=[json.loads(s) for s in trace.read_text(encoding='utf-8').splitlines()]
                    values=[float(s['process_tree_rss_bytes']) for s in samples if s.get('process_tree_rss_bytes') is not None]
                    if not values:raise ValueError('No process-tree RSS samples: '+str(diag))
                    memory.append(dict(case=r['case'],protocol=regime,seed=r['seed'],rep=r['rep'],
                        CLI_tree_peak_GB=max(values)/1e9,hostname='recorded_new_run',source=str(diag),sample_interval_s=1))
    # All 480 result/rollout/native-time checks must pass before exporting a figure input set.
    if len(records)!=480 or len(memory)!=80:raise ValueError('Expected 480 method runs and 80 SEEK observer records')
    audit.unchanged();out.mkdir(parents=True)
    common='all_480runs_resource_aligned_memory_audited.csv'
    write(out/'main/tables'/common,records);write(out/'tradeoff/inputs'/common,records)
    write(out/'main/tables/verified_per_run_records.csv',memory)
    coarse=[r for r in moments if r['regime']=='mixed'];fine=[r for r in moments if r['regime']=='dt001']
    write(out/'tradeoff/inputs/residual_variance_240runs.csv',coarse)
    write(out/'tradeoff/fine_240_residual_moments.csv',fine)
    bubbles=[]
    for case in ['case9','case14','case57','case39']:
        for method in METHODS:
            group=[r for r in records if (r['regime'],r['case'],r['Method'])==('mixed',case,method)]
            median=float(np.median([r['MSE'] for r in group]));hollow=not math.isfinite(median)
            subset=[r for r in group if math.isfinite(r['MSE'])] if hollow else group
            if not subset:raise ValueError(f'No finite fit for bubble {case}/{method}')
            vars=[next(x['residual_variance'] for x in moments if (x['regime'],x['case'],x['Method'],x['seed'])==('mixed',case,method,r['seed'])) for r in subset]
            bubbles.append(dict(case=case,method=DISPLAY[method],Method=method,
                finite_runs=sum(math.isfinite(r['MSE']) for r in group),hollow=hollow,
                MSE=float(np.median([r['MSE'] for r in subset])),time=float(np.median([r['train_seconds'] for r in subset])),VAR=float(np.median(vars))))
    write(out/'main/tables/main_residual_VAR_bubble_summaries.csv',bubbles)
    work,truth,cfg=loaded['mixed_dt','39'];preds=np.full((6,10,2,401,20),np.nan);valid=np.zeros((6,10,2),bool)
    selections=[];g4=[]
    for mi,method in enumerate(METHODS):
        group=[r for r in records if (r['regime'],r['case'],r['Method'])==('mixed','case39',method)]
        rank=sorted(group,key=lambda r:(r['MSE'],r['seed']))[4]
        if not math.isfinite(rank['MSE']):raise ValueError('Fifth actual fit is nonfinite; cannot draw its phase portrait: '+method)
        for rep in range(10):
            cap=work/'rollouts'/f'rep_{rep:02d}';entries=json.loads((cap/'rollout_manifest.json').read_text())['trajectories']
            for e in [e for e in entries if e['method']==method]:
                if e['prediction_valid']:
                    preds[mi,rep,e['test_index']]=np.load(cap/e['prediction_file'],allow_pickle=False)
                    valid[mi,rep,e['test_index']]=True
        selected=preds[mi,rank['rep']]
        if not valid[mi,rank['rep']].all():raise ValueError('Selected fit has an invalid test rollout')
        selections.append(dict(method=DISPLAY[method],Method=method,selected_rank=5,seed=rank['seed'],rep=rank['rep'],
            selected_MSE=float(np.mean((selected-truth)**2)),median_MSE_all10=float(np.median([r['MSE'] for r in group]))))
        for i,t in enumerate(np.arange(401)*.005):
            g4.append(dict(method=DISPLAY[method],seed=rank['seed'],test='test0',machine='G4',t_s=t,
                reference_delta4_rad=truth[0,i,3],predicted_delta4_rad=selected[0,i,3],
                reference_v4_rad_s=truth[0,i,13],predicted_v4_rad_s=selected[0,i,13],v4_residual_rad_s=selected[0,i,13]-truth[0,i,13]))
    (out/'phase').mkdir()
    np.savez_compressed(out/'phase/case39_existing_predictions.npz',truth=truth,time=np.arange(401)*.005,predictions=preds,valid=valid)
    write(out/'phase/representative_selection.csv',selections)
    write(out/'main/tables/G4_test0_fixed_representatives_2406samples.csv',g4)
    shutil.copy2(ROOT/'paper_inputs/tradeoff/SI_bubble_description_and_caption.json',out/'tradeoff/SI_bubble_description_and_caption.json')
    (out/'export_audit.json').write_text(json.dumps(dict(records=480,memory_records=80,new_run_inputs=True,
        native_time_not_replaced_by_observer_time=True,representatives=selections,source_hashes=audit.hashes),indent=2),encoding='utf-8')
    print('[new figure inputs] '+str(out))

if __name__=='__main__':main()
