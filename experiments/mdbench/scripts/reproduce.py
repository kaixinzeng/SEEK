"""Recompute archived analyses and figures without fitting models."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=root / 'outputs' / 'reproduced')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault('MPLBACKEND', 'Agg')
    env.setdefault('MPLCONFIGDIR', str(out / '.mplcache'))
    env.setdefault('PYTHONIOENCODING', 'utf-8')
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    jobs = [
        ('verify_archive.py', []),
        ('audit_mdbench_recovery.py', ['--output', out / 'results/mdbench_recovery_audit.csv']),
        ('build_mdbench_si_table.py', ['--recovery', out / 'results/mdbench_recovery_audit.csv', '--output', out / 'results/mdbench_full_table.csv']),
        ('compute_mdbench_statistics.py', ['--recovery', out / 'results/mdbench_recovery_audit.csv', '--full-table', out / 'results/mdbench_full_table.csv', '--output-dir', out / 'results']),
        ('plot_mdbench_performance.py', ['--output', out / 'figures/mdbench_performance.pdf']),
        ('plot_mdbench_runtime.py', ['--output', out / 'figures/mdbench_runtime.pdf']),
        ('plot_mdbench_performance_combined.py', ['--recovery-table', out / 'results/mdbench_full_table.csv', '--output-dir', out / 'figures', '--audit-dir', out / 'results/physical_parameter_analysis_clean']),
    ]
    for script, options in jobs:
        print(f'Running {script}', flush=True)
        command = [sys.executable, str(root / 'scripts' / script), *map(str, options)]
        result = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True)
        log = out / (Path(script).stem + '.log')
        log.write_text(result.stdout + result.stderr, encoding='utf-8')
        if result.returncode:
            raise SystemExit(f'{script} failed ({result.returncode}); see {log}')
    import pandas as pd
    archive = pd.read_csv(root / 'results/mdbench_recovery_audit.csv')
    rebuilt = pd.read_csv(out / 'results/mdbench_recovery_audit.csv')
    if not archive.set_index('id').full_recovery.equals(rebuilt.set_index('id').full_recovery):
        raise SystemExit('Recomputed recovery decisions differ from the archive; inspect the output before use.')
    archived_table = pd.read_csv(root / 'results/mdbench_full_table.csv', keep_default_na=False)
    rebuilt_table = pd.read_csv(out / 'results/mdbench_full_table.csv', keep_default_na=False)
    if not archived_table.equals(rebuilt_table):
        raise SystemExit('Rebuilt system table differs from the archive.')
    archived_summary = json.loads((root / 'results/mdbench_summary.json').read_text())
    summary = json.loads((out / 'results/mdbench_summary.json').read_text())
    if summary != archived_summary:
        raise SystemExit('Rebuilt summary differs from the archive.')
    print(json.dumps({'archive_replay': 'passed', 'seek_recovery': summary['seek_full_recovery'],
                      'pysr_recovery': summary['best_baseline_full_recovery'],
                      'training_rerun': False, 'output_dir': str(out)}, indent=2))


if __name__ == '__main__':
    main()
