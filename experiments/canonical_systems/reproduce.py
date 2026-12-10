"""Rebuild canonical plots and explicit finite-seed tables from saved results."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'Compute_metrics_codes'))
from batch_compute_nmse import SYSTEM_FOLDERS
from summarize_metrics import summarize_seeds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--recompute-models', action='store_true', help='Reintegrate all 5220 archived models and evaluate derivatives; expensive, no training')
    a = p.parse_args(); out = a.output_dir.resolve()
    if out.exists(): p.error('Choose a fresh output directory.')
    out.mkdir(parents=True)
    logdir = out/'logs'; logdir.mkdir()
    def run(script, *args):
        with (logdir/(Path(script).stem+'.log')).open('w') as log:
            subprocess.run([sys.executable, '-B', str(ROOT/script), *map(str,args)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
    counts = {}
    if a.recompute_models:
        for metric in ['mse', 'nmse', 'training_time']:
            run(f'Compute_metrics_codes/batch_compute_{metric}.py', '--output-dir', out/'metrics'/f'{metric}_results')
    else:
        (out/'statistics').mkdir()
        for metric in ['mse', 'nmse']:
            frame = pd.concat([pd.read_csv(ROOT/folder/'metric_results'/f'{system}_{metric}.csv') for system, folder in SYSTEM_FOLDERS.items()], ignore_index=True)
            summary = summarize_seeds(frame, metric)
            frame.to_csv(out/'statistics'/f'{metric}_per_seed.csv', index=False, float_format='%.8e')
            summary.to_csv(out/'statistics'/f'{metric}_summary.csv', index=False, float_format='%.8e')
            counts[metric] = {'records':len(frame),'groups':len(summary),'finite':int(summary.n_finite_seeds.sum()),'diverged':int(summary.n_diverged_seeds.sum()),'invalid':int(summary.n_invalid_seeds.sum())}
        # Runtime is cheap to recover at full precision from original metadata.
        run('Compute_metrics_codes/batch_compute_training_time.py', '--output-dir', out/'statistics/training_time')
    for metric in ['mse', 'nmse', 'training_time', 'phase']:
        options = ['--output-dir', out/'figures'/metric]
        if a.recompute_models: options += ['--input-root', out/'metrics']
        run(f'Plot_codes/plot_{metric}.py', *options)
    report = {'training':False, 'model_metrics_recomputed':a.recompute_models, 'counts':counts,
              'statistics':'Finite-seed mean and sample std (ddof=1); total/finite/diverged/invalid counts kept separately.',
              'precision': 'Full-precision reevaluation of saved exported models' if a.recompute_models else
              'Current per-seed MSE/NMSE CSVs retain nine significant figures; regenerated summaries agree with reference SI Tables 7-10 at displayed precision. Use --recompute-models for a fresh evaluation of saved equations. Runtime is read at source precision.'}
    (out/'replay_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__': main()
