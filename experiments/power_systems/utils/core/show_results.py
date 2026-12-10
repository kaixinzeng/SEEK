#!/usr/bin/env python3
"""Show per-case stage completion, finite metrics, errors and exact result directories."""
import argparse
import math
from collections import Counter
from pathlib import Path
from beginner_support import ROOT,CASE_IDS,METHOD_ORDER,read,table,sha,latest_result

def audit(work):
    work=Path(work).resolve()
    plan=read(work/'plan.json')
    print('\n[results] '+str(work))
    print(f"[design] {plan['case']} dt={plan['dt']}, eval_dt={plan['sim_dt']}; {plan['shape']}; seeds={plan['inner_seeds']}")
    for name,digest in plan['input_checksums'].items():
        if sha(work/name)!=digest:
            raise ValueError('Changed experiment input: '+name)
    rows=table(work/'results_all_runs.csv')
    for method in plan['methods']:
        group=[r for r in rows if r['Method']==method]
        finite=sum(math.isfinite(float(r['MSE'])) for r in group)
        nmse=sum(math.isfinite(float(r['NMSE'])) for r in group)
        print(f"{method:7s} status={dict(Counter(r['status'] for r in group))}; finite MSE={finite}/{len(group)}, NMSE={nmse}/{len(group)}")
        for r in group:
            run=work/'runs'/method.lower()/f"rep_{int(r['rep']):02d}"
            if r['status']!='complete' or not math.isfinite(float(r['MSE'])):
                state=read(run/'status.json') if (run/'status.json').exists() else {}
                print(f"  inspect seed{r['seed']} rep{int(r['rep']):02d}: MSE={r['MSE']} {state.get('error','')}")
                print('  log: '+str(run/'execution.log'))
    for name in ['completion.json','workflow_completion.json']:
        if (work/name).exists():
            value=read(work/name)
            print(name+': '+str({k:v for k,v in value.items() if k!='plots_manifest'}))
    if (work/'summary_median.csv').exists():
        print((work/'summary_median.csv').read_text(encoding='utf-8-sig'))
    print('[plots] '+str(work/'plots'))
    print('complete means the workflow finished. Nonfinite rollouts remain failed predictions; finite MSE is not automatically small.')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',choices=['dt001','mixed_dt'],default='dt001')
    p.add_argument('--case',choices=CASE_IDS)
    p.add_argument('--result-dir',type=Path)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    if args.result_dir:
        audit(args.result_dir)
    else:
        for case in [args.case] if args.case else CASE_IDS:
            try:
                work,pointer=latest_result(args.protocol,case,1 if args.pilot else 10)
                print('[latest state] '+pointer['state'])
                audit(work)
            except (FileNotFoundError,ValueError) as error:
                print(f'[not ready / audit error] {args.protocol} case{case}: {error}')
