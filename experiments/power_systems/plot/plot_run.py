"""Draw captured test predictions from a fresh native run, without using paper caches."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--result-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    work=a.result_dir.resolve()
    if not (work/'plan.json').exists():
        pointers=[work/n for n in ['latest_full.json','latest_pilot.json','latest_subset.json'] if (work/n).exists()]
        if len(pointers)!=1:p.error('Provide a native result directory with plan.json or one project with one latest pointer')
        work=Path(json.loads(pointers[0].read_text())['result_dir'])
    sys.path.insert(0,str(ROOT/'utils/core'))
    from plot_six_method_trajectories import render
    render(work, a.output_dir);print('[new-run figures] '+str(a.output_dir.resolve()))
if __name__=='__main__':main()
