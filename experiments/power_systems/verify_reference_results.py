"""Check release reference provenance, paired timing fields and saved predictions; no training."""
from pathlib import Path
import argparse,csv,json,hashlib,math,re
import numpy as np
ROOT=Path(__file__).resolve().parent

def read(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():p.error('Use a fresh report name')
 rows=read(ROOT/'paper_inputs/main/tables/all_480runs_resource_aligned_memory_audited.csv');assert len(rows)==480
 history=read(ROOT/'reference/baseline_verification/baseline_400_verification.csv');native={}
 for e in json.loads((ROOT/'reproduction_runs/index.json').read_text(encoding='utf-8')):
  for r in read(ROOT/e['path']/'independently_verified_runs.csv'):native[e['system'],e['dt'],int(r['seed'])]=r
 runtime_records=[]
 for r in rows:
  model=ROOT/r['model_path'];assert hashlib.sha256(model.read_bytes()).hexdigest()==r['model_sha256']
  seed=int(r['seed']);system=r['machines']+'_machine';dt=float(r['dt']);method=r['display_method']
  if method=='SEEK':
   s=native[system,dt,seed];assert float(r['MSE'])==float(s['MSE']);assert float(r['train_seconds'])==float(s['recorded_runtime_seconds']);source=model.with_name('koopman.json');field='training_seconds';value=json.loads(source.read_text(encoding='utf-8'))[field]
  else:
   h=next(x for x in history if x['case']==r['case'] and float(x['dt'])==dt and x['method']==method and int(x['seed'])==seed);assert float(r['MSE'])==float(h['archived_MSE'])
   if method=='PSE':
    source=model.with_name('pse_result.yaml');field='all_dimensions_train_time_cost_seconds';m=re.search(r'^'+field+r':\s*([\d.eE+-]+)',source.read_text(encoding='utf-8'),re.M);assert m;value=float(m[1])
   else:source=model.with_name('params.json');field='total_elapsed_seconds';value=json.loads(source.read_text(encoding='utf-8'))[field]
  okay=math.isclose(float(r['train_seconds']),float(value),rel_tol=1e-9,abs_tol=1e-6)
  runtime_records.append(dict(system=system,dt=dt,method=method,seed=seed,runtime_field=field,source=source.relative_to(ROOT).as_posix(),passed=okay,reference=float(r['train_seconds']),source_value=float(value)))
 z=np.load(ROOT/'paper_inputs/phase/case39_existing_predictions.npz',allow_pickle=False);g4=read(ROOT/'paper_inputs/main/tables/G4_test0_fixed_representatives_2406samples.csv');sels=read(ROOT/'paper_inputs/phase/representative_selection.csv')
 for mi,s in enumerate(sels):
  rep=int(s['seed'])-42;pred=z['predictions'][mi,rep];assert z['valid'][mi,rep].all();assert math.isclose(float(np.mean((pred-z['truth'])**2)),float(s['selected_MSE']),rel_tol=1e-9,abs_tol=1e-14)
  group=[r for r in g4 if r['method']==s['method']];np.testing.assert_array_equal(np.asarray([float(r['predicted_v4_rad_s']) for r in group]),pred[0,:,13])
 e=np.load(ROOT/'reference/known_exceptions/EQL_10_machine_dt0.1_seed49_archived_predictions.npz',allow_pickle=False);assert math.isclose(float(np.mean((e['predictions']-e['truth'])**2)),3.22291532,rel_tol=1e-8)
 replay=json.loads((ROOT/'reference/baseline_verification/report.json').read_text(encoding='utf-8'));assert len(replay['failures'])==1 and replay['failures'][0]['method']=='EQL' and replay['failures'][0]['seed']==49
 server=json.loads((ROOT/'validation/server_20261109/eql49-123653.json').read_text(encoding='utf-8'))
 assert server['system']=='10_machine' and server['dt']==0.1 and server['eval_dt']==0.005 and server['training'] is False
 assert len(server['tests'])==2 and all(t['valid'] and math.isfinite(t['MSE']) for t in server['tests'])
 assert [t['original_trajectory_index'] for t in server['tests']]==[10,9]
 assert math.isclose(sum(t['MSE'] for t in server['tests'])/2,server['MSE'],rel_tol=1e-12)
 assert math.isclose(server['MSE'],float(np.mean((e['predictions']-e['truth'])**2)),rel_tol=1e-12)
 report=dict(reference_records=480,new_native_SEEK=80,historical_baselines=400,model_source_hashes_checked=480,native_runtime_fields_checked=480,runtime_field_mismatches=[x for x in runtime_records if not x['passed']],selected_prediction_groups_checked=6,archived_EQL_exception_metric_verified=True,baseline_local_reintegration_matched=399,baseline_local_reintegration_exceptions=1,all_400_baseline_reintegrations_passed=False,server_EQL_check_passed=True,additional_Linux_models_checked=1,server_evidence_provenance="user-supplied terminal output",training=False,passed=all(x['passed'] for x in runtime_records),runtime_sources=runtime_records)
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in report.items() if k!='runtime_sources'},indent=2))
 if not report['passed']:raise SystemExit(1)
if __name__=='__main__':main()
