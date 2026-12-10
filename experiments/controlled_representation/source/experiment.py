"""Reproducible scalar mechanism benchmark: generate, fit, then score.

Each fit executes in a fresh process. The worker receives only sampled states,
sampling interval and configuration. Reference field/flow enter scoring only.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '1')
import numpy as np
import sympy as sp
from scipy.linalg import expm
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits
from fitting import ENGINE, ENGINE_SHA256, load_engine, fit_fixed, fit_auto

DICTIONARIES = {'P3': [0, 1, 3], 'P5': [0, 1, 3, 5],
                'P7': [0, 1, 3, 5, 7], 'P11': [0, 1, 3, 5, 7, 9, 11]}
STAGES = ('generator', 'sparse', 'refined')


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save_json(path, data):
    path.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def expr(term):
    x = sp.Symbol('x')
    if term.op == 'const': return sp.Integer(1)
    if term.op == 'c': return sp.Float(term.children[0])
    if term.op == 'x': return x
    if term.op == 'mul': return expr(term.children[0])*expr(term.children[1])
    if term.op == 'add': return expr(term.children[0])+expr(term.children[1])
    if term.op == 'div': return expr(term.children[0])/expr(term.children[1])
    fn = {'sin': sp.sin, 'cos': sp.cos, 'tanh': sp.tanh, 'exp': sp.exp,
          'abs': sp.Abs, 'sqrtabs': lambda z: sp.sqrt(sp.Abs(z)),
          'logabs': lambda z: sp.log(sp.Abs(z))}[term.op]
    return fn(expr(term.children[0]))


def term_tree(term):
    return {'op': term.op, 'name': term.name, 'complexity': term.complexity,
            'support': term.support, 'role': term.role,
            'children': [term_tree(c) if hasattr(c, 'op') else c for c in term.children]}


def restore_term(e, tree):
    return e.Term(tree['name'], tree['op'],
                  tuple(restore_term(e, c) if isinstance(c, dict) else c for c in tree['children']),
                  tree['complexity'], tuple(tree['support']), tree['role'])


def stage_record(stage):
    terms, C = stage['terms'], stage['C']
    symbolic = sp.expand(sum((sp.Float(float(c), 17)*expr(t) for t, c in zip(terms, C[:, 0])), sp.Integer(0)))
    coefficient_map = {}
    for term in sp.Add.make_args(symbolic):
        c, basis = term.as_coeff_Mul()
        coefficient_map[str(basis)] = coefficient_map.get(str(basis), 0.) + float(c)
    # Reporting thresholds never feed back into fit or selection.
    active = {k: v for k, v in coefficient_map.items() if abs(v) > 1e-8}
    return {'terms': [str(expr(t)) for t in terms], 'coefficients': C[:, 0],
            'equation_full_precision': str(symbolic), 'coefficient_map': coefficient_map,
            'reported_support_at_1e-8': sorted(active),
            'x3_coefficient': coefficient_map.get('x**3', 0.),
            'retained_x5_at_1e-8': abs(coefficient_map.get('x**5', 0.)) > 1e-8,
            'retained_x7_at_1e-8': abs(coefficient_map.get('x**7', 0.)) > 1e-8,
            'correct_support_at_1e-8': set(active) == {'x**3'}}


def worker(args):
    """Training process: no calls to reference_flow or a reference RHS."""
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ['KOOPMAN_PROGRESS_DIR'] = str(out)
    X = np.load(args.data, allow_pickle=False)
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            fit = (fit_auto(X, args.dt, args.seed, validation_fraction=args.validation_fraction)
                   if args.method == 'SEEK' else
                   fit_fixed(X, args.dt, args.seed, DICTIONARIES[args.method], args.validation_fraction))
        record = {k: v for k, v in fit.items() if k not in ('terms', 'K', 'L', 'F0', 'stages')}
        record.update(method=args.method, dt=args.dt, seed=args.seed, training_seconds=time.perf_counter()-started)
        record['stages'] = {name: stage_record(s) for name, s in fit['stages'].items()}
        arrays = {}
        # Export predictions on a predetermined, label-free state grid. Labels
        # are generated later, in the separate scoring phase.
        grid = np.linspace(-1.2, 1.2, 801)[:, None]
        e = load_engine()
        for name, stage in fit['stages'].items():
            arrays['field_'+name] = e.feature_uncached(grid, stage['terms']) @ stage['C']
        if 'terms' in fit:
            terms, K, F0 = fit['terms'], fit['K'], fit['F0']
            record['dictionary'] = [str(expr(t)) for t in terms]
            record['dictionary_term_trees'] = [term_tree(t) for t in terms]
            scale = np.sqrt(np.mean(F0*F0, axis=0))
            scale[scale <= np.finfo(float).tiny] = 1.
            record['condition_raw'] = float(np.linalg.cond(F0))
            record['condition_rms_scaled'] = float(np.linalg.cond(F0/scale))
            record['numerical_rank'] = int(np.linalg.matrix_rank(F0))
            record['dictionary_size'] = len(terms)
            record['operator_condition_rms_scaled'] = float(np.linalg.cond(scale[:, None]*K/scale[None, :]))
            record['singular_values_raw'] = np.linalg.svd(F0, compute_uv=False)
            record['singular_values_rms_scaled'] = np.linalg.svd(F0/scale, compute_uv=False)
            if 'L' in fit:
                record['log_reconstruction_relative_error'] = np.linalg.norm(expm(args.dt*fit['L'])-K)/np.linalg.norm(K)
            arrays.update(K=K, F0=F0, grid_features=e.feature_uncached(grid, terms))
            if 'L' in fit: arrays['L'] = fit['L']
            Z = arrays['grid_features'].copy()
            predictions = []
            for _ in range(X.shape[1]-1):
                Z = Z@K
                predictions.append(Z[:, 1])
            arrays['operator_predictions'] = np.asarray(predictions).T
        np.savez_compressed(out/'fit_arrays.npz', **arrays)
        record['status'] = 'ok' if len(record['stages']) == 3 else 'partial'
        save_json(out/'fit.json', record)
    except Exception as exc:
        traceback.print_exc()
        save_json(out/'fit.json', dict(status='failed', failure=repr(exc), method=args.method,
                                      seed=args.seed, dt=args.dt, training_seconds=time.perf_counter()-started))
        raise


def reference_flow(x, t):
    return x/np.sqrt(1+2*t*x*x)


def score(run, n_samples):
    record = json.loads((run/'fit.json').read_text())
    if not (run/'fit_arrays.npz').exists(): return record
    a = np.load(run/'fit_arrays.npz')
    grid = np.linspace(-1.2, 1.2, 801)[:, None]
    true_field = -grid**3
    for name, stage in record['stages'].items():
        pred = a['field_'+name]
        stage['field_nmse'] = float(np.sum((pred-true_field)**2)/np.sum(true_field**2))
        stage['x3_coefficient_abs_error'] = abs(stage['x3_coefficient']+1.)
        stage['complete_recovery_5pct'] = stage['correct_support_at_1e-8'] and stage['x3_coefficient_abs_error'] <= .05
    if 'operator_predictions' in a:
        pred = a['operator_predictions']
        horizon_steps = n_samples-1
        if pred.shape[1] < horizon_steps:
            # Older 15-sample runs saved only 12 predictions. Recompute the
            # remaining horizons from the archived K without retraining.
            Z = a['grid_features'].copy()
            full_predictions = []
            for _ in range(horizon_steps):
                Z = Z @ a['K']
                full_predictions.append(Z[:, 1])
            pred = np.asarray(full_predictions).T
        target = reference_flow(grid, record['dt']*np.arange(1, horizon_steps+1)[None, :])
        record['operator_one_step_state_nmse'] = float(np.sum((pred[:, 0]-target[:, 0])**2)/np.sum(target[:, 0]**2))
        if horizon_steps >= 12:
            record['operator_12_step_state_nmse'] = float(np.sum((pred[:, :12]-target[:, :12])**2)/np.sum(target[:, :12]**2))
        record['operator_full_horizon_state_nmse'] = float(np.sum((pred[:, :horizon_steps]-target)**2)/np.sum(target**2))
        record['operator_horizon_steps'] = horizon_steps
        # Common test states make the state-error comparisons commensurable.
        # Lifted residual is secondary: its output coordinates vary by dictionary.
        e = load_engine()
        target_lift = e.feature_uncached(target[:, :1], [restore_term(e, t) for t in record['dictionary_term_trees']])
        predicted_lift = a['grid_features']@a['K']
        rms = np.sqrt(np.mean(target_lift**2, axis=0))
        rms[rms <= np.finfo(float).tiny] = 1.
        record['operator_lifted_column_normalized_mse'] = float(np.mean(((predicted_lift-target_lift)/rms)**2))
    save_json(run/'metrics.json', record)
    return record


def main(args):
    import importlib.metadata
    out = args.output_dir.resolve()
    if out.exists() and not args.resume:
        raise SystemExit('Output exists. Use a new directory, or --resume with identical configuration.')
    out.mkdir(parents=True, exist_ok=True)
    if args.n_trajectories < 2 or args.n_trajectories % 2:
        raise ValueError('n-trajectories must be even and at least 2')
    if args.n_samples < 2 or not 0 < args.validation_fraction < 1:
        raise ValueError('n-samples must be at least 2 and validation-fraction must be between 0 and 1')
    input_path = args.input_data.resolve() if args.input_data else None
    if input_path and (len(args.dts) != 1 or args.vary_data_by_seed or args.sampling != 'fixed_count'):
        raise ValueError('--input-data requires one dt, fixed_count sampling and shared data')
    input_values = np.load(input_path, allow_pickle=False) if input_path else None
    if input_values is not None:
        if input_values.shape != (args.n_trajectories, args.n_samples, 1) or input_values.dtype != np.float64:
            raise ValueError('Input data must be float64 with shape (n_trajectories, n_samples, 1)')
        if not np.isfinite(input_values).all():
            raise ValueError('Input data contains nonfinite values')
    n_per_sign = args.n_trajectories // 2
    config = {'dt': args.dts, 'seeds': args.seeds, 'methods': args.methods,
              'n_discovery_trajectories': args.n_trajectories, 'sampling': args.sampling,
              'n_samples_fixed_count': args.n_samples, 'horizon_fixed_horizon': 4.,
              'data_seed': args.data_seed, 'data_reused_across_seeds': not args.vary_data_by_seed,
              'input_data_path': str(input_path) if input_path else None,
              'input_data_sha256': hashlib.sha256(input_path.read_bytes()).hexdigest() if input_path else None,
              'initial_condition_magnitude': [.2, 1.2], 'n_positive': n_per_sign, 'n_negative': n_per_sign,
              'validation_fraction': args.validation_fraction, 'noise': 0., 'timeout_seconds_per_fit': args.timeout,
              'engine_sha256': ENGINE_SHA256, 'report_support_tolerance': 1e-8}
    if (out/'config.json').exists():
        if json.loads((out/'config.json').read_text()) != config:
            raise SystemExit('Refusing resume with a different configuration.')
    save_json(out/'config.json', config)
    save_json(out/'environment.json', {'python': sys.version, 'platform': platform.platform(),
        'engine': str(ENGINE), 'engine_sha256': ENGINE_SHA256,
        'packages': {p: importlib.metadata.version(p) for p in ['numpy', 'scipy', 'sympy', 'threadpoolctl']},
        'command': sys.argv, 'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}})
    rows = []
    shared_rng = np.random.default_rng(args.data_seed)
    shared_x0 = np.r_[-shared_rng.uniform(.2, 1.2, n_per_sign),
                       shared_rng.uniform(.2, 1.2, n_per_sign)]
    for seed in args.seeds:
        if args.vary_data_by_seed:
            rng = np.random.default_rng(args.data_seed + seed)
            x0 = np.r_[-rng.uniform(.2, 1.2, n_per_sign), rng.uniform(.2, 1.2, n_per_sign)]
        else:
            x0 = shared_x0
        for dt in args.dts:
            if args.sampling == 'fixed_horizon' and not np.isclose(round(4./dt)*dt, 4.):
                raise ValueError('Fixed horizon requires dt to divide 4 exactly.')
            n = args.n_samples if args.sampling == 'fixed_count' else int(round(4./dt))+1
            times = np.arange(n)*dt
            X = input_values if input_values is not None else reference_flow(x0[:, None], times[None, :])[..., None]
            data_dir = out/'data'
            data_dir.mkdir(exist_ok=True)
            data = data_dir/(f'seed{seed}_dt{dt:g}.npy' if args.vary_data_by_seed else f'dt{dt:g}.npy')
            if data.exists(): np.testing.assert_array_equal(np.load(data), X)
            elif input_path: shutil.copyfile(input_path, data)
            else: np.save(data, X)
            for method in args.methods:
                run = out/'runs'/f'seed{seed}_dt{dt:g}_{method}'
                run.mkdir(parents=True, exist_ok=True)
                if not (run/'fit.json').exists():
                    command = [sys.executable, '-B', str(HERE/'experiment.py'), '--worker', '--data', str(data),
                               '--output-dir', str(run), '--dt', str(dt), '--seed', str(seed), '--method', method,
                               '--validation-fraction', str(args.validation_fraction)]
                    with (run/'training.log').open('w') as log:
                        try:
                            p = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                            if not (run/'fit.json').exists():
                                save_json(run/'fit.json', dict(status='failed', failure=f'worker exited {p.returncode}', seed=seed, dt=dt, method=method))
                        except subprocess.TimeoutExpired:
                            save_json(run/'fit.json', dict(status='timeout', failure=f'Exceeded {args.timeout}s', seed=seed, dt=dt, method=method))
                row = score(run, n)
                row.update(sampling=args.sampling, n_samples=n, observation_horizon=float(times[-1]),
                           data_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
                rows.append(row)
                save_json(out/'results.json', rows)
                final = row.get('stages', {}).get('refined', {})
                print(f"{args.sampling} seed={seed} dt={dt:g} {method}: {row['status']}; final={final.get('equation_full_precision', 'N/A')}", flush=True)
    print(f'Finished {len(rows)} fits: {out}', flush=True)




# Independent test-set generation and scoring (merged from test_evaluation.py).
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def nmse(prediction, target):
    prediction = np.asarray(prediction, float)
    target = np.asarray(target, float)
    if prediction.shape != target.shape or not np.isfinite(prediction).all():
        raise ValueError('Invalid prediction')
    return float(np.sum((prediction-target)**2)/np.sum(target**2))


def make_test_set(root, seed, n_test, supplied=None):
    config = json.loads((root/'config.json').read_text(encoding='utf-8'))
    if len(config['dt']) != 1 or n_test < 2 or n_test % 2:
        raise ValueError('Expected one dt and a positive even test trajectory count')
    dt = config['dt'][0]
    n_samples = config['n_samples_fixed_count']
    rng = np.random.default_rng(seed)
    n_per_sign = n_test//2
    x0 = np.r_[-rng.uniform(.2, 1.2, n_per_sign),
                rng.uniform(.2, 1.2, n_per_sign)]
    supplied_values = np.load(supplied, allow_pickle=False) if supplied else None
    if supplied_values is not None:
        if supplied_values.shape != (n_test, n_samples, 1) or not np.isfinite(supplied_values).all():
            raise ValueError('Unexpected independent test-data shape or values')
        x0 = supplied_values[:, 0, 0]
    training = np.load(root/'data'/f'dt{dt:g}.npy', allow_pickle=False)
    train_x0 = training[:, 0, 0]
    separation = float(np.min(np.abs(x0[:, None]-train_x0[None, :])))
    if len(np.unique(x0)) != n_test or separation <= 1e-8:
        raise ValueError('Test initial conditions overlap the training trajectories')
    times = np.arange(n_samples)*dt
    test = supplied_values if supplied_values is not None else reference_flow(x0[:, None], times[None, :])[..., None]
    out = root/f'test_seed{seed}'
    out.mkdir(parents=True, exist_ok=True)
    data = out/f'cubic_test_traj{n_test}_N{n_samples}_dt{str(dt).replace(".", "p")}_seed{seed}.npy'
    if data.exists():
        np.testing.assert_array_equal(np.load(data, allow_pickle=False), test)
    else:
        np.save(data, test, allow_pickle=False)
    n_validation = round(config['validation_fraction']*training.shape[0])
    manifest = {'test_data': str(data.resolve()), 'test_seed': seed,
                'dt': dt, 'shape': list(test.shape), 'dtype': str(test.dtype),
                'test_sha256': digest(data), 'training_data_sha256': digest(root/'data'/f'dt{dt:g}.npy'),
                'train_validation_test_counts': [training.shape[0]-n_validation, n_validation, n_test],
                'minimum_initial_state_distance_to_training': separation}
    write_json(out/'test_manifest.json', manifest)
    return data, test, out, manifest


def score_models(root, test, out, manifest):
    records = json.loads((root/'results.json').read_text(encoding='utf-8'))
    config = json.loads((root/'config.json').read_text(encoding='utf-8'))
    dt = config['dt'][0]
    steps = test.shape[1]-1
    true_states = test[:, :, 0]
    test_x0 = test[:, 0, :]
    x = sp.Symbol('x')
    engine = load_engine()
    rows = []
    for record in records:
        row = {'seed': record['seed'], 'method': record['method'], 'dt': dt,
               'n_test_trajectories': len(test), 'test_seed': manifest['test_seed'],
               'test_sha256': manifest['test_sha256'], 'status': record['status']}
        if record['status'] == 'ok':
            run = root/'runs'/f"seed{record['seed']}_dt{dt:g}_{record['method']}"
            with np.load(run/'fit_arrays.npz', allow_pickle=False) as arrays:
                terms = [restore_term(engine, tree) for tree in record['dictionary_term_trees']]
                Z = engine.feature_uncached(test_x0, terms)
                predicted = []
                for _ in range(steps):
                    Z = Z @ arrays['K']
                    predicted.append(Z[:, 1].copy())
            operator_states = np.asarray(predicted).T
            row['operator_one_step_nmse'] = nmse(operator_states[:, 0], true_states[:, 1])
            row['operator_full_horizon_nmse'] = nmse(operator_states, true_states[:, 1:])

            equation = record['stages']['refined']['equation_full_precision']
            field = sp.lambdify(x, sp.sympify(equation), modules='numpy')
            def rhs(time, states):
                return np.broadcast_to(np.asarray(field(states), float), states.shape)
            times = np.arange(test.shape[1])*dt
            solution = solve_ivp(rhs, (0., float(times[-1])), test_x0[:, 0],
                                 t_eval=times, rtol=1e-12, atol=1e-14)
            if not solution.success:
                row['status'] = 'test_rollout_failed'
                row['failure'] = solution.message
            else:
                final_states = solution.y
                row['final_one_step_nmse'] = nmse(final_states[:, 1], true_states[:, 1])
                row['final_full_horizon_nmse'] = nmse(final_states[:, 1:], true_states[:, 1:])
                row['final_field_nmse'] = nmse(rhs(0., true_states), -true_states**3)
                row['final_equation'] = equation
        rows.append(row)
    write_json(out/'test_results.json', rows)
    metrics = ['operator_one_step_nmse', 'operator_full_horizon_nmse',
               'final_one_step_nmse', 'final_full_horizon_nmse', 'final_field_nmse']
    with (out/'test_results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['method', 'seed', 'dt', 'status']+metrics,
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for method in config['methods']:
        group = [row for row in rows if row['method']==method]
        result = {'method': method, 'n_total': len(group),
                  'n_valid': sum(row['status']=='ok' for row in group)}
        for metric in metrics:
            values = np.asarray([row[metric] for row in group if metric in row], float)
            result[metric+'_median'] = float(np.median(values)) if len(values) else None
            result[metric+'_q25'] = float(np.quantile(values, .25)) if len(values) else None
            result[metric+'_q75'] = float(np.quantile(values, .75)) if len(values) else None
        summary.append(result)
    write_json(out/'test_summary.json', summary)
    with (out/'test_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f'Test data: {manifest["test_data"]}')
    print(f'Evaluated {len(rows)} fitted models; counts {manifest["train_validation_test_counts"]}')
    for row in summary:
        print(f"{row['method']}: {row['n_valid']}/{row['n_total']} valid, "
              f"operator 1-{steps} NMSE median={row['operator_full_horizon_nmse_median']:.4g}, "
              f"final 1-{steps} NMSE median={row['final_full_horizon_nmse_median']:.4g}")



def write_compact_results(root, test_seed=None):
    """Write compact per-seed and across-seed model-effect tables."""
    records = json.loads((root/'results.json').read_text(encoding='utf-8'))
    test_dir = root/f'test_seed{test_seed}' if test_seed is not None else None
    test_rows = (json.loads((test_dir/'test_results.json').read_text(encoding='utf-8'))
                 if test_dir is not None and (test_dir/'test_results.json').exists() else [])
    test_by_key = {(row['seed'], row['method']): row for row in test_rows}
    rows = []
    for record in records:
        row = {
            'seed': record['seed'], 'method': record['method'], 'dt': record['dt'],
            'status': record['status'],
            'train_count': len(record.get('train_ids', [])),
            'validation_count': len(record.get('valid_ids', [])),
            'operator_dictionary': '; '.join(record.get('dictionary', [])),
            'final_equation_terms': '; '.join(record.get('stages', {}).get('refined', {}).get('terms', [])),
            'same_operator_lineage': record.get('final_operator_has_same_lineage'),
            'grid_operator_one_step_nmse': record.get('operator_one_step_state_nmse'),
            'grid_operator_14_step_nmse': record.get('operator_full_horizon_state_nmse'),
            'normalized_design_condition': record.get('condition_rms_scaled'),
        }
        for stage in STAGES:
            item = record.get('stages', {}).get(stage, {})
            row[stage+'_equation'] = item.get('equation_full_precision')
            row[stage+'_field_nmse'] = item.get('field_nmse')
            row[stage+'_cubic_abs_error'] = item.get('x3_coefficient_abs_error')
            row[stage+'_complete_recovery'] = item.get('complete_recovery_5pct')
        test = test_by_key.get((record['seed'], record['method']), {})
        row['test_status'] = test.get('status')
        for metric in ('operator_one_step_nmse', 'operator_full_horizon_nmse',
                       'final_one_step_nmse', 'final_full_horizon_nmse', 'final_field_nmse'):
            row['test_'+metric] = test.get(metric)
        rows.append(row)
    with (root/'model_results_by_seed.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    metrics = ('grid_operator_one_step_nmse', 'grid_operator_14_step_nmse',
               'normalized_design_condition', 'generator_field_nmse',
               'sparse_field_nmse', 'refined_field_nmse',
               'test_operator_one_step_nmse', 'test_operator_full_horizon_nmse',
               'test_final_full_horizon_nmse')
    methods = list(dict.fromkeys(row['method'] for row in rows))
    for method in methods:
        group = [row for row in rows if row['method']==method]
        item = {'method': method, 'n_total': len(group),
                'n_valid': sum(row['status']=='ok' for row in group),
                'n_final_complete_recovery': sum(row['refined_complete_recovery'] is True for row in group)}
        for metric in metrics:
            values = np.asarray([float(row[metric]) for row in group
                                 if row[metric] is not None and np.isfinite(float(row[metric]))], float)
            for suffix, q in (('q25', .25), ('median', .5), ('q75', .75)):
                item[metric+'_'+suffix] = float(np.quantile(values, q)) if len(values) else None
        summary.append(item)
    with (root/'model_summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    if test_dir is not None and (test_dir/'test_summary.csv').exists():
        shutil.copyfile(test_dir/'test_summary.csv', root/'test_summary.csv')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Cubic dt=0.1 experiment: fit and test in one script.')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--dts', type=float, nargs='+', default=[.1])
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--methods', nargs='+', choices=list(DICTIONARIES)+['SEEK'], default=list(DICTIONARIES)+['SEEK'])
    p.add_argument('--sampling', choices=['fixed_count', 'fixed_horizon'], default='fixed_count')
    p.add_argument('--n-trajectories', type=int, default=30)
    p.add_argument('--n-samples', type=int, default=15)
    p.add_argument('--data-seed', type=int, default=3407)
    p.add_argument('--input-data', type=Path)
    p.add_argument('--vary-data-by-seed', action='store_true')
    p.add_argument('--validation-fraction', type=float, default=.3)
    p.add_argument('--timeout', type=int, default=180)
    p.add_argument('--worker', action='store_true')
    p.add_argument('--data', type=Path)
    p.add_argument('--dt', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--method', choices=list(DICTIONARIES)+['SEEK'])
    p.add_argument('--with-test', action='store_true', help='After fitting, evaluate six held-out trajectories.')
    p.add_argument('--test-data', type=Path, help='Use the actual archived independent test trajectories.')
    p.add_argument('--test-seed', type=int, default=3408)
    p.add_argument('--n-test', type=int, default=6)
    args = p.parse_args()
    if args.worker:
        worker(args)
    else:
        main(args)
        if args.with_test:
            _, test, test_dir, manifest = make_test_set(args.output_dir, args.test_seed, args.n_test, args.test_data)
            score_models(args.output_dir, test, test_dir, manifest)
        write_compact_results(args.output_dir, args.test_seed if args.with_test else None)
