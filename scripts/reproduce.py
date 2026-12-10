"""Dispatch archive replay without training; keep all outputs in a fresh directory."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ENTRIES={
    'overview':'scripts/figures/overview.py',
    'controlled_representation':'experiments/controlled_representation/reproduce.py',
    'canonical':'experiments/canonical_systems/reproduce.py',
    'real':'experiments/real_systems/plot/build_subplots.py',
    'power':'experiments/power_systems/plot/build_figures.py',
    'mdbench':'experiments/mdbench/scripts/reproduce.py',
    'hspc':'experiments/hspc/scripts/reproduce_cached.py',
    'ablation_sensitivity':'experiments/ablation_sensitivity/reproduce.py',
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--module',choices=['all',*ENTRIES],default='all')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--recompute-canonical-models',action='store_true')
    a=p.parse_args();out=a.output_dir.resolve()
    if out.exists():p.error('Choose a fresh output directory.')
    out.mkdir(parents=True);(out/'logs').mkdir()
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['MPLBACKEND']='Agg'
    env.setdefault('MPLCONFIGDIR',str(out/'.mplcache'));env.setdefault('XDG_CACHE_HOME',str(out/'.cache'))
    results=[]
    for name,entry in ENTRIES.items():
        if a.module not in ['all',name]:continue
        cmd=[sys.executable,'-B',str(ROOT/entry),'--output-dir',str(out/name)]
        if name=='canonical' and a.recompute_canonical_models:cmd+=['--recompute-models']
        print(f'Replaying {name}...',flush=True)
        with (out/'logs'/f'{name}.log').open('w') as log:
            run=subprocess.run(cmd,cwd=(ROOT/entry).parent,env=env,stdout=log,stderr=subprocess.STDOUT)
        results.append(dict(module=name,exit_code=run.returncode,command=cmd,training=False))
        (out/'replay_status.json').write_text(json.dumps(results,indent=2))
    if any(r['exit_code'] for r in results):raise SystemExit('Some modules reported incomplete replay; see replay_status.json and logs.')
    available={r['module'] for r in results}
    figures=[]
    for number,module in [(1,'overview'),(2,'controlled_representation'),(3,'canonical'),(4,'mdbench'),(5,'real')]:
        if module in available:figures.append(number)
    if {'power','hspc'} <= available:figures.append(6)
    if figures:
        cmd=[sys.executable,'-B',str(ROOT/'scripts/build_paper_figures.py'),
             '--replay-root',str(out),'--output-dir',str(out/'paper_figures'),
             '--figures',*map(str,figures)]
        print('Assembling main-text figures...',flush=True)
        with (out/'logs'/'paper_figures.log').open('w') as log:
            subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    if a.module=='all':
        subprocess.run([sys.executable,'-B',str(ROOT/'scripts/validate_paper.py'),
                        '--replay-root',str(out),'--figure-dir',str(out/'paper_figures'),
                        '--output',str(out/'paper_check.json')],cwd=ROOT,env=env,check=True)
    print(out)


if __name__=='__main__':main()
