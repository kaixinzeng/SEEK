#!/usr/bin/env python3
"""Inspect saved statuses and current log tails without changing running experiments."""
import argparse
from collections import Counter
from beginner_support import ROOT,CASE_IDS,METHOD_ORDER,latest_result,read

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol',choices=['dt001','mixed_dt'],required=True)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    for case in CASE_IDS:
        print('\n===== case'+case+' =====')
        try:
            work,pointer=latest_result(args.protocol,case,1 if args.pilot else 10)
            plan=read(work/'plan.json')
            print('[state] '+pointer['state']+' [results] '+str(work))
            for method in plan['methods']:
                folder=work/'runs'/method.lower()
                statuses=Counter()
                running=[]
                for record in plan['repeats']:
                    run=folder/f"rep_{record['rep']:02d}"
                    state=run/'status.json'
                    if state.exists():
                        statuses[read(state)['status']]+=1
                    elif (ROOT/'execution_history'/(run/'execution.log').relative_to(ROOT)).exists():
                        running.append(record)
                    else:
                        statuses['not_started']+=1
                print(method,dict(statuses),'active',[(r['rep'],r['seed']) for r in running])
                for record in running:
                    log=ROOT/'execution_history'/(folder/f"rep_{record['rep']:02d}"/'execution.log').relative_to(ROOT)
                    # Seek near the end; PySR logs can be tens of MB.
                    with log.open('rb') as stream:
                        stream.seek(0,2)
                        stream.seek(max(0,stream.tell()-8192))
                        text=stream.read().decode('utf-8',errors='replace')
                    print('[log] '+str(log)+'\n'+'\n'.join(text.splitlines()[-4:]))
        except FileNotFoundError:
            print('No run started yet. Check squeue or the Slurm .out/.err files.')
