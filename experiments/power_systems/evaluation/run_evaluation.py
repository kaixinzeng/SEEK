"""Verify archived metrics, or recompute MSE from an available archived equation."""
from pathlib import Path
import argparse,csv,hashlib,json,math,sys
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--system',help='Optional 3_machine/5_machine/7_machine/10_machine')
    p.add_argument('--method',choices=['SEEK','PSE','WSINDy','SINDy','PySR','EQL'])
    p.add_argument('--dt',type=float)
    p.add_argument('--seed',type=int)
    p.add_argument('--recompute',action='store_true',help='Integrate available equations against archived reference; can be slow')
    args=p.parse_args()
    out=args.output_dir.resolve()
    if out.exists():p.error('Choose a fresh output directory')
    with (ROOT/'provenance/archive_coverage.csv').open(encoding='utf-8-sig',newline='') as f:coverage=list(csv.DictReader(f))
    records=[]
    for c in coverage:
        if args.system and c['system']!=args.system:continue
        if args.method and c['method']!=args.method:continue
        if args.dt is not None and float(c['dt'])!=args.dt:continue
        if args.seed is not None and int(c['seed'])!=args.seed:continue
        folder=ROOT/c['directory'];r=json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
        row={k:r[k] for k in ['system','method','dt','seed','MSE','complexity','recorded_runtime_seconds','status']}
        row.update(equation_available=c['equations'],native_model_metadata=c['native_model_metadata'])
        row['MSE_recomputed']='';row['MSE_matched']='';row['recomputation_status']='not_requested'
        if args.recompute:
            eq=folder/'equations_eval.txt'
            # Current archive has frozen dense fine references and the full case39 coarse cache.
            if not eq.exists():row['recomputation_status']='equation_not_archived'
            else:
                import numpy as np
                ref=ROOT/f"power_systems/{c['system']}/reference/dt{float(c['dt']):g}/test.npy"
                if ref.exists():truth=np.load(ref,allow_pickle=False);step=.01 if float(c['dt'])==.01 else .005
                elif c['system']=='10_machine' and float(c['dt'])==.1:
                    with np.load(ROOT/'paper_inputs/phase/case39_existing_predictions.npz',allow_pickle=False) as z:truth=z['truth'].copy();step=.005
                else:truth=None
                if truth is None:row['recomputation_status']='historical_test_reference_not_archived'
                else:
                    sys.path.insert(0,str(ROOT/'utils/core'))
                    import compute_mse as M
                    model=M.create_learned_model(M.parse_and_prepare_equations(eq,truth.shape[-1]))
                    t=np.arange(truth.shape[1])*step;errors=[]
                    for tr in truth:
                        pred=M.simulate_trajectory(model,tr[0],t,1,1000)
                        errors.append(float(np.mean((pred-tr)**2)) if pred is not None else float('inf'))
                    mse=float(np.mean(errors));original=float(row['MSE'])
                    row.update(MSE_recomputed=mse,MSE_matched=(math.isinf(mse) and math.isinf(original)) or math.isclose(mse,original,rel_tol=8e-8,abs_tol=1e-20),recomputation_status='evaluated')
        records.append(row)
    if not records:p.error('No matching archived records')
    out.mkdir(parents=True)
    with (out/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
    groups={}
    import statistics
    for r in records:groups.setdefault((r['system'],r['method'],r['dt']),[]).append(r)
    summary=[dict(system=k[0],method=k[1],dt=k[2],n=len(g),finite=sum(math.isfinite(float(r['MSE'])) for r in g),
        median_MSE=statistics.median(float(r['MSE']) for r in g),
        median_runtime_s=statistics.median(float(r['recorded_runtime_seconds']) for r in g)) for k,g in groups.items()]
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(dict(records=len(records),conditions=len(summary),recomputed=sum(r['recomputation_status']=='evaluated' for r in records),output=str(out)),indent=2))

if __name__=='__main__':main()
