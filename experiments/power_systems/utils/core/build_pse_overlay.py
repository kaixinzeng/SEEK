#!/usr/bin/env python3
"""Copy PSRN privately, replace its regressor, and verify a fresh private import."""
import ast
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    spec = importlib.util.find_spec('psrn')
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f'PSRN was not found with {sys.executable}')
    locations = list(spec.submodule_search_locations)
    if len(locations) != 1:
        raise RuntimeError(f'Ambiguous PSRN installation: {locations}')
    installed = Path(locations[0]).resolve()
    old_reg = installed/'model/regressor.py'
    source = ROOT/'regressor.py'
    manifest = json.loads((ROOT/'repair_manifest.json').read_text(encoding='utf-8'))['fixes']['regressor.py']
    shared_before = sha(old_reg)
    if shared_before not in {manifest['original_sha256'],manifest['fixed_sha256']}:
        raise RuntimeError(f'Installed PSRN regressor is an unexpected revision: {old_reg}; shared library left untouched')
    if sha(source) != manifest['fixed_sha256']:
        raise RuntimeError('Fixed regressor checksum mismatch')
    ast.parse(source.read_text(encoding='utf-8'))
    overlay = ROOT/'pse_overlay'
    if overlay.exists():
        raise FileExistsError(f'Private overlay already exists: {overlay}')
    overlay.mkdir()
    private = overlay/'psrn'
    shutil.copytree(installed,private,ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo'))
    (private/'model/regressor.py').chmod((private/'model/regressor.py').stat().st_mode | stat.S_IWUSR)
    shutil.copy2(source,private/'model/regressor.py')
    env = os.environ.copy()
    env['PYTHONPATH'] = str(overlay)+os.pathsep+env.get('PYTHONPATH','')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    probe = ('import inspect; from pathlib import Path; from psrn import PSRN_Regressor; '
             'p=Path(inspect.getfile(PSRN_Regressor)).resolve(); '
             f'assert p==Path({str(private/"model/regressor.py")!r}).resolve(),p; '
             'print("[private PSRN]",p)')
    subprocess.run([sys.executable,'-B','-c',probe],env=env,cwd=ROOT,check=True)
    if sha(old_reg) != shared_before:
        raise RuntimeError('Shared PSRN changed during preparation')
    (ROOT/'pse_overlay_record.json').write_text(json.dumps({
        'python':sys.executable,'shared_package':str(installed), 'shared_regressor':str(old_reg),
        'shared_sha256':sha(old_reg),'private_package':str(private),
        'private_sha256':sha(private/'model/regressor.py'),'fresh_import_verified':True,
        'shared_library_modified':False},indent=2)+'\n',encoding='utf-8')

if __name__ == '__main__':
    main()
