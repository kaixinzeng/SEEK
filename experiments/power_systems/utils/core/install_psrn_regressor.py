"""Locate psrn in this interpreter, back up its regressor, and install the supplied file."""
import argparse
import ast
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def clear_bytecode(target):
    cache = Path(importlib.util.cache_from_source(str(target))).resolve()
    if cache.is_relative_to(target.parent.resolve()) and cache.is_file():
        cache.unlink()

def locate():
    spec = importlib.util.find_spec('psrn')
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError(f'psrn not installed in this interpreter: {sys.executable}')
    candidates = []
    for location in spec.submodule_search_locations:
        root = Path(location).resolve()
        target = root/'model/regressor.py'
        if target.is_file() and target.resolve().is_relative_to(root):
            candidates.append(target.resolve())
    if len(set(candidates))!=1:
        raise RuntimeError(f'Expected exactly one psrn/model/regressor.py; found {candidates}')
    return candidates[0]

def install(source,target,verify_import=True):
    source,target = Path(source).resolve(),Path(target).resolve()
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    if not any(isinstance(n,ast.ClassDef) and n.name=='PSRN_Regressor' for n in tree.body):
        raise ValueError('Supplied file does not define PSRN_Regressor')
    before,after = checksum(target),checksum(source)
    if before==after:
        return {'status':'already_installed','target':str(target),'sha256':after}
    backup = target.with_name(target.name+'.bak_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    shutil.copy2(target,backup)
    staging = target.with_name(target.name+'.incoming_'+str(os.getpid()))
    try:
        shutil.copy2(source,staging)
        staging.replace(target)
        clear_bytecode(target)
        importlib.invalidate_caches()
        if checksum(target)!=after:
            raise RuntimeError('Installed file checksum differs from supplied file')
        if verify_import:
            # Force import to use the replacement, including old same-second pyc files.
            for name in list(sys.modules):
                if name=='psrn' or name.startswith('psrn.'):
                    del sys.modules[name]
            previous_bytecode = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            try:
                import psrn
                from psrn import PSRN_Regressor
                actual = Path(inspect.getfile(PSRN_Regressor)).resolve()
                if actual!=target:
                    raise RuntimeError(f'psrn exports a regressor from a different location: {actual}')
            finally:
                sys.dont_write_bytecode = previous_bytecode
        return {'status':'installed','target':str(target),'backup':str(backup),
                'previous_sha256':before,'sha256':after,'import_verified':verify_import}
    except BaseException:
        shutil.copy2(backup,target)
        clear_bytecode(target)
        raise

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parent/'regressor.py')
    p.add_argument('--check',action='store_true',help='Verify installed file hash; no writes')
    p.add_argument('--locate-only',action='store_true')
    args = p.parse_args()
    target = locate()
    if args.locate_only:
        print(target)
        return
    if args.check:
        matched = checksum(target)==checksum(args.source)
        print(json.dumps({'python':sys.executable,'target':str(target),'matches_supplied':matched},indent=2))
        if not matched:
            raise SystemExit('Installed regressor differs; run installer once before benchmarking')
        return
    report = install(args.source,target)
    report['python'] = sys.executable
    print(json.dumps(report,ensure_ascii=False,indent=2))
    report_path = Path(__file__).resolve().parent/'psrn_install_record.json'
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    main()
