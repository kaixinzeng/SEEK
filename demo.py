"""Fit SEEK to the bundled Duffing trajectories, then evaluate the new model."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'demo')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--data-dir', type=Path, default=ROOT / 'experiments/canonical_systems/Duffing/data')
    a = p.parse_args()
    out = a.output_dir.resolve()
    if out.exists():
        p.error('Choose a new output directory; existing runs are never overwritten.')
    out.mkdir(parents=True)
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(out / '.mplcache'))
    os.environ.setdefault('XDG_CACHE_HOME', str(out / '.cache'))
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    module = ROOT / 'experiments/canonical_systems'
    data = a.data_dir.resolve()
    train = data / 'duff_traj300_N10_dt40.npy'
    states = data / 'duffing_test_traj60.npy'
    deriv = data / 'duffing_test_traj60_derivative.npy'
    for source in [train, states, deriv]:
        if not source.is_file():
            p.error('Missing demo input: ' + str(source))
    engine = module / 'SEEK.py'
    cmd = [sys.executable, '-B', str(engine), '--input', str(train),
           '--dt', '0.4', '--seed', str(a.seed), '--validation-fraction', '0.3',
           '--output', str(out / 'model.json')]
    print('Fitting SEEK on the bundled trajectories...', flush=True)
    start = time.perf_counter()
    with (out / 'training.log').open('w', encoding='utf-8') as log:
        subprocess.run(cmd, cwd=module, stdout=log, stderr=subprocess.STDOUT, check=True)
    fit_seconds = time.perf_counter() - start
    model = json.loads((out / 'model.json').read_text(encoding='utf-8'))
    equations = '\n'.join(model['equations']) + '\n'
    (out / 'equations.txt').write_text(equations, encoding='utf-8')
    print(equations, flush=True)
    sys.path.insert(0, str(module / 'Compute_metrics_codes'))
    from batch_compute_mse import evaluate_job as mse_job
    from batch_compute_nmse import evaluate_job as nmse_job
    from compute_mse import create_learned_model, parse_and_prepare_equations, simulate_trajectory
    job = ('duffing', 0.4, a.seed, 'SEEK', out / 'model.json')
    mse = mse_job(job, {'duffing': states}, None, .01, None, 1000.)
    nmse = nmse_job(job, {'duffing': (states, deriv)}, None, .01, None)
    if mse['status'] != 'ok' or nmse['status'] != 'ok':
        raise RuntimeError({'mse': mse, 'nmse': nmse})
    import numpy as np
    import matplotlib.pyplot as plt
    if not np.isfinite(mse['mse']) or not np.isfinite(nmse['nmse']):
        raise RuntimeError('The fitted model did not produce finite test metrics; inspect training.log.')
    truth = np.load(states)[0]
    t = np.arange(len(truth)) * .01
    rhs = create_learned_model(parse_and_prepare_equations(out / 'model.json', 2))
    pred = simulate_trajectory(rhs, truth[0], t, 1, 1000.)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    for j in range(2):
        axes[j].plot(t, truth[:, j], color='black', label='Reference')
        axes[j].plot(t, pred[:, j], '--', color='#2878b5', label='New SEEK fit')
        axes[j].set(xlabel='Time (model units)', ylabel=f'x{j+1} (model units)')
        axes[j].legend()
    axes[2].plot(truth[:, 0], truth[:, 1], color='black', label='Reference')
    axes[2].plot(pred[:, 0], pred[:, 1], '--', color='#2878b5', label='New SEEK fit')
    axes[2].set(xlabel='x1 (model units)', ylabel='x2 (model units)', title='Held-out trajectory 0')
    axes[2].legend()
    fig.savefig(out / 'prediction.png', dpi=180)
    plt.close(fig)
    np.savez_compressed(out / 'prediction.npz', time=t, reference=truth, prediction=pred)
    metrics = {'rollout_mse': mse['mse'], 'derivative_nmse': nmse['nmse'],
               'n_test_trajectories': mse['n_trajectories'], 'valid_rate': mse['valid_rate'],
               'definitions': 'MSE: mean squared state rollout error over all 60 test trajectories. '
               'Derivative NMSE: mean of per-trajectory sum(error^2)/(sum(true derivative^2)+1e-10). '
               'RK4 dt=0.01, horizon=4, max_abs=1000; evaluate exported equations.'}
    (out / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    record = {'training_executed': True, 'seed': a.seed, 'training_seconds_wall': fit_seconds,
              'command': cmd, 'python': sys.version, 'platform': platform.platform(),
              'files_sha256': {label: hashlib.sha256(f.read_bytes()).hexdigest()
                               for label, f in [('engine', engine), ('training_input', train),
                                                ('test_states', states), ('test_derivatives', deriv)]},
              'packages': {n: importlib.metadata.version(n) for n in
                           ['numpy', 'scipy', 'sympy', 'matplotlib', 'pandas', 'psutil', 'threadpoolctl', 'tqdm']}}
    (out / 'run_record.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f"MSE={mse['mse']:.9g}; derivative NMSE={nmse['nmse']:.9g}; fit={fit_seconds:.1f}s\n{out}")


if __name__ == '__main__':
    main()
