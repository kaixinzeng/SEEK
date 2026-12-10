#!/usr/bin/env python3
"""Instantiate the captured Julia manifest without selecting the backup project."""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--julia',type=Path,required=True);a=p.parse_args()
    exe=a.julia.resolve();version=subprocess.check_output([str(exe),'--version'],universal_newlines=True).strip()
    if version!='julia version 1.10.3':p.error('Expected Julia 1.10.3, got '+version)
    target=ROOT/'.runtime/julia'
    if target.exists():p.error('Julia runtime project already exists; retain it and inspect its contents')
    target.mkdir(parents=True)
    original={}
    for name in ['Project.toml','Manifest.toml']:
        source=ROOT/'environments/julia'/name;shutil.copy2(source,target/name)
        original[name]=hashlib.sha256(source.read_bytes()).hexdigest()
    subprocess.run([str(exe),'--project='+str(target),'-e','using Pkg; Pkg.instantiate()'],check=True)
    current={name:hashlib.sha256((target/name).read_bytes()).hexdigest() for name in original}
    (target/'setup_record.json').write_text(json.dumps(dict(executable=str(exe),version=version,original=original,after=current),indent=2),encoding='utf-8')
    if current!=original:raise RuntimeError('Julia changed the captured project/manifest; inspect setup_record.json before accepting this environment')
    print('Julia ready. Before running: export JULIA_BIN='+str(exe))
if __name__=='__main__':main()
