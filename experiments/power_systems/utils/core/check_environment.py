#!/usr/bin/env python3
"""Read-only dependency/API checks; write reproducibility reports, never install packages."""
import importlib.metadata
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from beginner_support import ROOT,sha,save
from benchmark_support import verify_sources
from run_benchmark import python_paths

def main():
    hashes=verify_sources(ROOT)
    repair=json.loads((ROOT/'repair_manifest.json').read_text(encoding='utf-8'))
    for name in ['wsindy_for_handi.py','regressor.py']:
        if sha(ROOT/name)!=repair['fixes'][name]['fixed_sha256']:
            raise RuntimeError('Wrong repaired source: '+name)
    if sha(ROOT/'pse_overlay/psrn/model/regressor.py')!=sha(ROOT/'regressor.py'):
        raise RuntimeError('Wrong private PSRN source')
    deps={'HANDI':['numpy','scipy','sympy'],
          'PSE':['numpy','pandas','sympy','yaml','torch','findiff','click','psrn'],
          'WSINDy':['numpy','scipy','sympy','pysindy','findiff'],
          'SINDy':['numpy','scipy','sympy','pysindy','findiff'],
          'PySR':['numpy','scipy','sympy','pandas','findiff','pysr'],
          'EQL':['numpy','scipy','sympy','findiff','jax','flax','optax','sklearn'],
          'tools':['numpy','scipy','sympy','pandas','tqdm','yaml','matplotlib'],
          'data':['numpy','scipy','pandas','pandapower']}
    paths=python_paths()
    paths['data']=os.environ.get('PY_DATA',paths['tools'])
    report={}
    logroot=ROOT/'environment_reports'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    logroot.mkdir(parents=True)
    for name,modules in deps.items():
        python=paths[name]
        if not Path(python).is_file():
            raise FileNotFoundError(name+' interpreter missing: '+python+'; edit benchmark_env.sh')
        code=('import importlib,json,sys,importlib.metadata; '
              'mods='+repr(modules)+'; loaded={n:importlib.import_module(n) for n in mods}; '
              'print(json.dumps({"python":sys.version,"executable":sys.executable,'
              '"modules":{n:{"version":str(getattr(m,"__version__","unknown")),"file":str(getattr(m,"__file__",None))}'
              ' for n,m in loaded.items()},"distributions":{d.metadata["Name"]:d.version for d in importlib.metadata.distributions()}}))')
        result=subprocess.run([python,'-B','-c',code],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
        (logroot/f'{name}_import.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        if result.returncode:
            raise RuntimeError(name+' dependency import failed: '+str(logroot/f'{name}_import.log'))
        payload=json.loads(result.stdout.strip().splitlines()[-1])
        report[name]=payload
        print('[PASS environment] '+name+' -> '+python,flush=True)
    # The model constructors' CLI help catches API changes without training.
    scripts={'HANDI':'koopman_symbolic_Sep02.py','PSE':'run_python_pse.py','WSINDy':'wsindy_for_handi.py',
             'SINDy':'sindy_for_handi.py','PySR':'pysr_for_handi.py','EQL':'eql_for_handi.py'}
    for name,script in scripts.items():
        result=subprocess.run([paths[name],'-B',str(ROOT/script),'--help'],cwd=ROOT,capture_output=True,text=True,
                              encoding='utf-8',errors='replace')
        (logroot/f'{name}_help.log').write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
        if result.returncode:
            raise RuntimeError(name+' CLI import failed: '+str(logroot/f'{name}_help.log'))
    save(logroot/'environment_versions.json',{'interpreters':report,'protected_source_hashes':hashes,
         'shared_psrn_library_modified':False,'JULIA_PATH':os.environ.get('PYSR_JULIA_PATH'),
         'scope':'Import/API smoke check, not a six-method scientific training validation'})
    save(ROOT/'environment_ready.json',{'report_dir':str(logroot),'source_hashes':hashes})
    print('[environment reports] '+str(logroot),flush=True)

if __name__=='__main__':
    main()
