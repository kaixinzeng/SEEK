"""Run the original PSE entry point with seeded libraries and a writable log root."""
import argparse
import json
import os
import random
import runpy
import sys
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--log-dir',type=Path,required=True)
    p.add_argument('script',type=Path)
    p.add_argument('script_args',nargs=argparse.REMAINDER)
    args = p.parse_args()
    import numpy as np
    import torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(max(1,int(os.environ.get('PSE_TORCH_THREADS','1'))))
    args.log_dir.mkdir(parents=True,exist_ok=True)
    (args.log_dir/'launcher_seed.json').write_text(json.dumps({
        'seed':args.seed,'python_hash_seed':os.environ.get('PYTHONHASHSEED'),
        'script':str(args.script.resolve()),'seeded_libraries':['random','numpy','torch'],
        'note':'Wall-time search budgets do not guarantee bitwise repeatability'},indent=2),encoding='utf-8')
    original_join = os.path.join
    legacy_root = '/home/yry/HANDI/PSE/test_log'
    def redirected_join(first,*rest):
        if os.fspath(first)==legacy_root:
            first = str(args.log_dir.resolve())
        return original_join(first,*rest)
    os.path.join = redirected_join
    sys.path.insert(0,str(args.script.resolve().parent))
    sys.argv = [str(args.script),*args.script_args]
    try:
        runpy.run_path(str(args.script),run_name='__main__')
    finally:
        os.path.join = original_join

if __name__=='__main__':
    main()
