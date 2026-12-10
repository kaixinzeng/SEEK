#!/usr/bin/env python3
"""Check role interpreters, native CLI imports and optionally the Julia runtime."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
CORE=ROOT/'utils/core'
ROLE={'power':('PY_HANDI',['numpy','scipy','sympy','pandas','matplotlib','yaml','torch','psrn','pandapower']),
      'sparse':('PY_SINDY',['numpy','scipy','sympy','pysindy','findiff']),
      'pysr':('PY_PySR',['numpy','scipy','sympy','pandas','findiff']),
      'eql':('PY_EQL',['numpy','scipy','sympy','findiff','jax','flax','optax','sklearn'])}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--role',choices=['all',*ROLE],default='all');p.add_argument('--with-julia',action='store_true');a=p.parse_args()
    roles=list(ROLE) if a.role=='all' else [a.role];report={}
    if not os.environ.get('PYTHONNOUSERSITE') and os.environ.get('POWER_ALLOW_USER_SITE')!='1':p.error('Source benchmark_env.sh first')
    for role in roles:
        key,modules=ROLE[role];python=os.environ.get(key,str(ROOT/'.envs'/role/'bin/python'))
        code='import importlib,json,sys;mods='+repr(modules)+'; print(json.dumps({n:{"version":str(getattr(importlib.import_module(n),"__version__","unknown")),"path":str(getattr(importlib.import_module(n),"__file__",None))} for n in mods}))'
        result=subprocess.run([python,'-B','-c',code],cwd=ROOT,capture_output=True,text=True)
        if result.returncode:raise RuntimeError(role+' import check failed:\n'+result.stdout+'\n'+result.stderr)
        report[role]=json.loads(result.stdout.strip().splitlines()[-1])
        if os.environ.get('POWER_ALLOW_USER_SITE')!='1' and any('/.local/' in r['path'] for r in report[role].values()):raise RuntimeError('User-site dependency detected: '+role)
        print('[PASS] '+role,flush=True)
    private=CORE/'pse_overlay/psrn/model/regressor.py';fixed=CORE/'regressor.py'
    if hashlib.sha256(private.read_bytes()).digest()!=hashlib.sha256(fixed.read_bytes()).digest():raise RuntimeError('PSRN private repair differs')
    scripts={'power':['koopman_symbolic_Sep02.py','run_python_pse.py'],'sparse':['sindy_for_handi.py','wsindy_for_handi.py'],'pysr':['pysr_for_handi.py'],'eql':['eql_for_handi.py']}
    for role in roles:
        python=os.environ.get(ROLE[role][0],str(ROOT/'.envs'/role/'bin/python'))
        for script in scripts[role]:subprocess.run([python,'-B',str(CORE/script),'--help'],cwd=ROOT,stdout=subprocess.DEVNULL,check=True)
    if a.with_julia:
        exe=os.environ.get('PYTHON_JULIAPKG_EXE')
        if not exe:p.error('Set JULIA_BIN before sourcing benchmark_env.sh')
        out=subprocess.check_output([exe,'--version'],text=True).strip()
        if out!='julia version 1.10.3':raise RuntimeError(out)
        if not (ROOT/'.runtime/julia/Manifest.toml').exists():p.error('Run environments/setup_julia.py first')
        python=os.environ.get('PY_PySR',str(ROOT/'.envs/pysr/bin/python'))
        env=os.environ.copy();env['PYTHON_JULIAPKG_OFFLINE']='yes'
        subprocess.run([python,'-B','-c','import pysr; from juliacall import Main as jl; print(jl.seval("VERSION")); print(jl.seval("Base.pkgversion(SymbolicRegression)"))'],cwd=ROOT,env=env,check=True)
        report['julia']=dict(executable=exe,version=out,project=str(ROOT/'.runtime/julia'))
    destination=ROOT/'validation/environment_runtime.json';destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(dict(roles=report,new_training=False),indent=2),encoding='utf-8')
    print('[report] '+str(destination))
if __name__=='__main__':main()
