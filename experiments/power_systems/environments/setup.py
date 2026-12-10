#!/usr/bin/env python3
"""Create package-local Conda environments and install captured role dependencies."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys

ROOT=Path(__file__).resolve().parents[1]
VERSIONS={'power':'3.12.14','sparse':'3.10.21','pysr':'3.9.25','eql':'3.10.21'}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=['all',*VERSIONS],default='all')
    p.add_argument('--conda',default=os.environ.get('CONDA_EXE','conda'))
    p.add_argument('--torch-wheel',type=Path,help='Optional original CPU Torch wheel; otherwise use the official CPU wheel index')
    p.add_argument('--julia',type=Path,help='Julia 1.10.3 executable; required to instantiate the PySR project')
    args=p.parse_args()
    if sys.platform!='linux':p.error('Create the paper training environments on Linux; archive validation/plotting also work on Windows')
    roles=list(VERSIONS) if args.role=='all' else [args.role]
    env=os.environ.copy();env['PYTHONNOUSERSITE']='1';env.pop('PYTHONPATH',None)
    for role in roles:
        target=ROOT/'.envs'/role
        if target.exists():p.error('Destination already exists: '+str(target)+'; retain it and use a clean package copy for setup')
        subprocess.run([args.conda,'create','--yes','--prefix',str(target),'python='+VERSIONS[role],'pip'],check=True,env=env)
        py=target/'bin/python'
        subprocess.run([str(py),'-m','pip','install','-r',str(ROOT/'environments/requirements'/(role+'.txt'))],check=True,env=env)
        if role=='pysr':
            code=('import importlib.util,pathlib,shutil; '
                  'target=pathlib.Path(importlib.util.find_spec("pysr").origin).parent/"juliapkg.json"; '
                  'shutil.copy2('+repr(str(ROOT/'environments/julia/python_pysr_juliapkg.json'))+',target)')
            subprocess.run([str(py),'-c',code],check=True,env=env)
        if role=='power':
            cmd=[str(py),'-m','pip','install']
            cmd += [str(args.torch_wheel.resolve())] if args.torch_wheel else ['torch==2.14.1+cpu','--index-url','https://download.pytorch.org/whl/cpu']
            subprocess.run(cmd,check=True,env=env)
        subprocess.run([str(py),'-m','pip','check'],check=True,env=env)
    if 'pysr' in roles:
        if not args.julia:
            print('Python dependencies installed. To prepare Julia run: environments/setup_julia.py --julia /path/to/julia-1.10.3/bin/julia')
        else:subprocess.run([sys.executable,str(ROOT/'environments/setup_julia.py'),'--julia',str(args.julia)],check=True)
    print('Setup finished; source benchmark_env.sh, then run bash check_environment.sh.')
if __name__=='__main__':main()
