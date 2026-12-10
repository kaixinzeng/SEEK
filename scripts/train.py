"""Route new SEEK runs to each experiment's fixed engine and protocol.

Example: python scripts/train.py --module canonical -- --system duffing --dt 0.4 --seed 0 --output-dir outputs/new_fit
The separator -- forwards every following argument to the native experiment entry.
"""
from pathlib import Path
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENTRIES = {
    'controlled_representation': 'experiments/controlled_representation/run.py',
    'canonical': 'experiments/canonical_systems/run_seek.py',
    'real': 'experiments/real_systems/SEEK.py',
    'power': 'experiments/power_systems/SEEK.py',
    'mdbench': 'experiments/mdbench/scripts/run_seek_representative.py',
    'hspc': 'experiments/hspc/scripts/run_seek_identification.py',
    'ablation': 'experiments/ablation_sensitivity/run_ablation.py',
    'sensitivity': 'experiments/ablation_sensitivity/run_sensitivity.py',
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module', choices=ENTRIES, required=True)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    forwarded = args.arguments
    if forwarded[:1] == ['--']:
        forwarded = forwarded[1:]
    # With no native options, show help instead of launching a full matrix.
    command = [sys.executable, '-B', str(ROOT / ENTRIES[args.module]), *(forwarded or ['--help'])]
    env = os.environ.copy()
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    print('Experiment:', args.module, flush=True)
    # Preserve caller cwd: explicit relative output paths behave as typed.
    raise SystemExit(subprocess.run(command, env=env).returncode)

if __name__ == '__main__':
    main()
