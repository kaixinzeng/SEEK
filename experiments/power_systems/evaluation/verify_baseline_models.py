"""Verify 400 archived baseline models on fixed tests; no training or source mutation."""
from pathlib import Path
import sys,argparse,json,csv,math,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();out=a.output_dir.resolve()
 if out.exists():p.error('Choose a new output directory')
 out.mkdir(parents=True)
 sys.path.insert(0,str(ROOT/'utils/core'))
 from equation_tools import parse_and_prepare_equations,create_learned_model
 from compute_mse import simulate_trajectory
 with (ROOT/'paper_inputs/main/tables/all_480runs_resource_aligned_memory_audited.csv').open(encoding='utf-8-sig') as f:old=list(csv.DictReader(f))
 methods=['PSE','WSINDy','SINDy','PySR','EQL'];records=[];cases={3:'case9',5:'case14',7:'case57',10:'case39'}
 for machines,case in cases.items():
  system=str(machines)+'_machine'
  for dt in [.01,.1 if machines in [3,10] else .05]:
   data=ROOT/'power_systems'/system/'data'/('dt'+format(dt,'g'));meta=json.loads((data/'metadata.json').read_text(encoding='utf-8'));r=np.load(data/meta['evaluation_data_file'],allow_pickle=False)
   ids=np.arange(12);np.random.RandomState(42).shuffle(ids);truth=r[ids[:2]];time=np.arange(truth.shape[1])*meta['evaluation_dt']
   predictions=np.full((5,10,*truth.shape),np.nan);valid=np.zeros((5,10,2),bool)
   for mi,method in enumerate(methods):
    for rep,seed in enumerate(range(42,52)):
     folder=ROOT/'power_systems'/system/'results'/method/('dt'+format(dt,'g'))/('seed'+str(seed));eq=folder/'equations_eval.txt'
     model=create_learned_model(parse_and_prepare_equations(eq,2*machines));errs=[];vars=[]
     for ti,tr in enumerate(truth):
      with np.errstate(all='ignore'):
       pred=simulate_trajectory(model,tr[0],time,1,1000)
      if pred is None:errs.append(float('inf'));vars.append(float('inf'))
      else:
       predictions[mi,rep,ti]=pred;valid[mi,rep,ti]=True;errs.append(float(np.mean((pred-tr)**2)));vars.append(float(np.var(pred-tr,axis=0,ddof=0).mean()))
     mse=float(np.mean(errs));legacy=next(x for x in old if x['case']==case and float(x['dt'])==dt and x['display_method']==method and int(x['seed'])==seed);original=float(legacy['MSE'])
     okay=(math.isinf(mse) and math.isinf(original)) or (math.isfinite(mse) and math.isfinite(original) and abs(mse-original)<=1e-12+1e-3*abs(original))
     records.append(dict(system=system,case=case,dt=dt,method=method,seed=seed,rep=rep,archived_MSE=original,recomputed_MSE=mse,residual_variance=float(np.mean(vars)),finite_tests=int(valid[mi,rep].sum()),passed=okay,relative_difference=abs(mse/original-1) if math.isfinite(mse) and math.isfinite(original) and original else None,equations=eq.relative_to(ROOT).as_posix(),equations_sha256=hashlib.sha256(eq.read_bytes()).hexdigest()))
    print(system,dt,method,'checked 10',flush=True)
   np.savez_compressed(out/(system+'_dt'+format(dt,'g')+'.npz'),predictions=predictions,valid=valid,truth=truth,time=time,methods=np.asarray(methods))
 with (out/'baseline_400_verification.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
 report=dict(models=400,test_rollouts=800,training=False,tolerance=dict(relative_MSE=1e-3,absolute_MSE=1e-12),passed=all(x['passed'] for x in records),failures=[x for x in records if not x['passed']],finite_records=sum(math.isfinite(x['recomputed_MSE']) for x in records))
 (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()


