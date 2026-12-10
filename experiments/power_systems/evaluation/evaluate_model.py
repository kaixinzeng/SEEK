"""Integrate a native SEEK JSON model or legacy equations against the original tests."""
from pathlib import Path
import argparse,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--system',choices=['3_machine','5_machine','7_machine','10_machine'],required=True)
    p.add_argument('--dt',type=float,required=True);p.add_argument('--equations',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();folder=ROOT/'power_systems'/a.system/'data'/('dt'+format(a.dt,'g'))
    meta=json.loads((folder/'metadata.json').read_text());reference=np.load(folder/meta['evaluation_data_file'],allow_pickle=False)
    order=np.arange(12);np.random.RandomState(42).shuffle(order);indices=order[:2]
    sys.path.insert(0,str(ROOT/'utils/core'));import compute_mse as M
    model=M.create_learned_model(M.parse_and_prepare_equations(a.equations.resolve(),reference.shape[-1]))
    variant='native_dag_float64' if hasattr(model,'payload') else 'legacy_display_equations'
    times=np.arange(reference.shape[1])*meta['evaluation_dt'];results=[]
    for i in indices:
        truth=reference[i]
        with np.errstate(all='ignore'):
            pred=M.simulate_trajectory(model,truth[0],times,1,1000)
        results.append(dict(original_trajectory_index=int(i),MSE=float(np.mean((pred-truth)**2)) if pred is not None else float('inf'),valid=pred is not None))
    if a.output.exists():p.error('Output exists; choose a fresh name')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(system=a.system,dt=a.dt,eval_dt=meta['evaluation_dt'],tests=results,
        MSE=float(np.mean([r['MSE'] for r in results])),equation_file=str(a.equations.resolve()),
        evaluation_variant=variant,training=False),indent=2),encoding='utf-8')
    print(a.output)
if __name__=='__main__':main()
