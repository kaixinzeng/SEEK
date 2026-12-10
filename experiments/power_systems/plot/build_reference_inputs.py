"""Rebuild current plotting inputs using the bundled current-result tables, native SEEK models and baseline evidence. No training."""
from pathlib import Path
import argparse,csv,json,math,shutil,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();out=a.output_dir.resolve()
 if out.exists():p.error('Use a fresh output directory')
 history=ROOT/'paper_inputs';verified=ROOT/'reference/baseline_verification'
 baseline_audit=json.loads((verified/'report.json').read_text(encoding='utf-8'))
 assert baseline_audit['models']==400
 failures=baseline_audit['failures']
 assert len(failures)==1 and (failures[0]['system'],failures[0]['dt'],failures[0]['method'],failures[0]['seed'])==('10_machine',.1,'EQL',49), 'Baseline audit scope changed; review before rebuilding reference inputs'
 shutil.copytree(history,out)
 rows=read(history/'main/tables/all_480runs_resource_aligned_memory_audited.csv');checks=read(verified/'baseline_400_verification.csv')
 historical_moments=[dict(m,regime='mixed') for m in read(history/'tradeoff/inputs/residual_variance_240runs.csv')]+[dict(m,regime='dt001') for m in read(history/'tradeoff/fine_240_residual_moments.csv')]
 maps=json.loads((ROOT/'reproduction_runs/index.json').read_text(encoding='utf-8'));moments=[];memory=[];arrays={};provenance=[]
 cases={'3_machine':'case9','5_machine':'case14','7_machine':'case57','10_machine':'case39'}
 node={'3_machine':'node15','5_machine':'node14','7_machine':'node08','10_machine':'node08'}
 for e in maps:
  system=e['system'];dt=e['dt'];case=cases[system];regime='dt001' if dt==.01 else 'mixed';run=ROOT/e['path']
  native=read(run/'independently_verified_runs.csv');seeds={int(r['seed']):r for r in native}
  b=np.load(verified/(system+'_dt'+format(dt,'g')+'.npz'),allow_pickle=False);n=np.load(run/'portable_plot_inputs/SEEK_native_predictions.npz',allow_pickle=False)
  arrays[regime,case]=(b,n)
  np.testing.assert_array_equal(b['truth'],n['truth']);np.testing.assert_allclose(b['time'],n['time'],rtol=0,atol=1e-12)
  for row in [r for r in rows if r['case']==case and r['regime']==regime]:
   method=row['display_method'];seed=int(row['seed']);rep=seed-42
   if method=='SEEK':
    r=seeds[seed];mse=float(r['MSE']);var=float(r['residual_temporal_variance']);runtime=float(r['recorded_runtime_seconds']);model=e['path']+'/runs/handi/rep_'+format(rep,'02d')+'/equations_eval.native.json'
    row.update(NMSE=r['NMSE'],complexity=r['complexity']);batch='native_SEEK_rerun_20261105'
    memory.append(dict(case=case,machines=int(system.split('_')[0]),protocol=regime,Ts=dt,rep=rep,seed=seed,hostname='node02' if system=='10_machine' and dt==.1 else node[system],CLI_tree_peak_GB=r['process_tree_peak_GB'],source=e['path']+'/runs/handi/rep_'+format(rep,'02d')+'/diagnostics/resource_trace.jsonl'))
   else:
    r=next(x for x in checks if x['case']==case and float(x['dt'])==dt and x['method']==method and int(x['seed'])==seed);mse=float(row['MSE']);var=float(next(m['residual_variance'] for m in historical_moments if m['case']==case and m['Method']==row['Method'] and int(m['seed'])==seed and m['regime']==regime));runtime=float(row['train_seconds']);model=r['equations'];batch='historical_baseline_saved_model'
   row.update(MSE=mse,train_seconds=runtime,MSE_source='complete_native_model' if method=='SEEK' else 'archived_benchmark_metric',model_path=model,result_batch=batch)
   moments.append(dict(case=case,Method=row['Method'],method=method,rep=rep,seed=seed,MSE=mse,MSE_recomputed=mse,residual_variance=var,matched=True,regime=regime))
   provenance.append(dict(system=system,dt=dt,method=method,seed=seed,model=model,MSE=mse,runtime_seconds=runtime,result_batch=batch,runtime_scope='native recorded fitting field; see docs/protocol.md'))
 keep=['regime','case','machines','dt','eval_dt','horizon_seconds','Method','display_method','rep','seed','status','MSE','NMSE','complexity','train_seconds','MSE_source','model_path','result_batch']
 rows=[{k:r.get(k,'') for k in keep} for r in rows]
 for r in rows:r['model_sha256']=hashlib.sha256((ROOT/r['model_path']).read_bytes()).hexdigest()
 common='all_480runs_resource_aligned_memory_audited.csv';write(out/'main/tables'/common,rows);write(out/'tradeoff/inputs'/common,rows);write(out/'main/tables/verified_per_run_records.csv',memory)
 write(out/'tradeoff/inputs/residual_variance_240runs.csv',[r for r in moments if r['regime']=='mixed']);write(out/'tradeoff/fine_240_residual_moments.csv',[r for r in moments if r['regime']=='dt001'])
 bubbles=[]
 for case in cases.values():
  for method in ['SEEK','PSE','WSINDy','SINDy','PySR','EQL']:
   g=[r for r in rows if r['case']==case and r['regime']=='mixed' and r['display_method']==method];hollow=not math.isfinite(float(np.median([float(r['MSE']) for r in g])));s=[r for r in g if math.isfinite(float(r['MSE']))] if hollow else g
   bubbles.append(dict(case=case,method=method,Method=g[0]['Method'],finite_runs=sum(math.isfinite(float(r['MSE'])) for r in g),hollow=hollow,MSE=float(np.median([float(r['MSE']) for r in s])),time=float(np.median([float(r['train_seconds']) for r in s])),VAR=float(np.median([next(x['residual_variance'] for x in moments if x['case']==case and x['regime']=='mixed' and x['method']==method and x['seed']==int(r['seed'])) for r in s]))))
 write(out/'main/tables/main_residual_VAR_bubble_summaries.csv',bubbles)
 b,n=arrays['mixed','case39'];truth=n['truth'];time=n['time'];archived=np.load(history/'phase/case39_existing_predictions.npz',allow_pickle=False);np.testing.assert_array_equal(archived['truth'],truth);pred=np.concatenate([n['predictions'][None],archived['predictions'][1:]],axis=0);valid=np.concatenate([np.ones((1,10,2),bool),archived['valid'][1:]],axis=0)
 selections=[];g4=[]
 for mi,method in enumerate(['SEEK','PSE','WSINDy','SINDy','PySR','EQL']):
  g=[r for r in rows if r['case']=='case39' and r['regime']=='mixed' and r['display_method']==method];selected=sorted(g,key=lambda r:(float(r['MSE']),int(r['seed'])))[4];rep=int(selected['seed'])-42
  assert valid[mi,rep].all()
  selections.append(dict(method=method,Method=selected['Method'],selected_rank=5,seed=selected['seed'],rep=rep,selected_MSE=float(np.mean((pred[mi,rep]-truth)**2)),median_MSE_all10=float(np.median([float(r['MSE']) for r in g]))))
  for i,t in enumerate(time):g4.append(dict(method=method,seed=selected['seed'],test='test0',machine='G4',t_s=t,reference_delta4_rad=truth[0,i,3],predicted_delta4_rad=pred[mi,rep,0,i,3],reference_v4_rad_s=truth[0,i,13],predicted_v4_rad_s=pred[mi,rep,0,i,13],v4_residual_rad_s=pred[mi,rep,0,i,13]-truth[0,i,13]))
 np.savez_compressed(out/'phase/case39_existing_predictions.npz',truth=truth,time=time,predictions=pred,valid=valid)
 write(out/'phase/representative_selection.csv',selections);write(out/'main/tables/G4_test0_fixed_representatives_2406samples.csv',g4);write(out/'result_provenance.csv',provenance)
 (out/'release_input_scope.json').write_text(json.dumps(dict(records=480,new_SEEK_fits=80,historical_baseline_models=400,baseline_reintegrations=400,baseline_reintegration_matches=399,baseline_known_exception='EQL/10_machine/dt0.1/seed49: Linux server replay (job 123653) reproduces archived MSE on both tests; original Windows local discrepancy remains separately documented',all_480_retrained=False,HSPC=False,runtime_policy='Every fit uses its own recorded native runtime. New SEEK and historical baselines are different batches; no homogeneous-hardware or causal speedup claim.',representatives=selections),indent=2)+'\n',encoding='utf-8');print(out)
if __name__=='__main__':main()
