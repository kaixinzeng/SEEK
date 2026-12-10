"""Replay all four ablations and the sensitivity archive; never fit."""
from pathlib import Path
import argparse
import csv
import functools
import importlib.util
import json
import sys
import numpy as np
from scipy.stats import t as student_t
import sympy as sp
from delivery_utils import protect_output, sha256

ROOT = Path(__file__).resolve().parent


def load_plotter():
    spec = importlib.util.spec_from_file_location('seek_archive_plotter', ROOT/'01_main_method/make_figs.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def structure(equations, m):
    aux = {}
    for i, expression in m.parse_aux_defs(equations):
        aux[sp.Symbol(f's{i}')] = sp.sympify(expression).subs(aux)
    result = []
    for rhs in m.parse_rhs_by_output(equations, 2):
        expr = sp.expand(sp.sympify(rhs).subs(aux))
        terms = [sp.srepr(term.as_coeff_Mul()[1]) for term in sp.Add.make_args(expr) if term != 0]
        result.append(tuple(sorted(terms)))
    return tuple(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--ablation-root', type=Path, default=ROOT/'02_ablation')
    p.add_argument('--sensitivity-root', type=Path, default=ROOT/'03_hyperparameter_sensitivity/results')
    p.add_argument('--figures', choices=['all', 'ablation', 'sensitivity'], default='all')
    p.add_argument('--quick', action='store_true', help='First two seeds only, explicitly not paper statistics')
    p.add_argument('--reference-validation', type=float, choices=[.25, .30], default=None,
                   help='Paper reference is .30; the archive configuration uses .25. Both are available in the sweep.')
    a = p.parse_args()
    try: out = protect_output(a.output_dir)
    except ValueError as exc: p.error(str(exc))
    if a.reference_validation is None:
        plan = a.sensitivity_root.parent/'plan.json'
        protocol = json.loads(plan.read_text()).get('protocol') if plan.exists() else 'default'
        a.reference_validation = .30 if protocol in ('default', 'si1107') else .25
    if out.exists(): p.error('Choose a fresh output directory.')
    out.mkdir(parents=True)
    m = load_plotter()
    m.FULL_RUN = not a.quick
    m.ABL_ROOT = str(a.ablation_root.resolve())
    m.SENS_ROOT = str(a.sensitivity_root.resolve())
    m.SCRIPT_DIR = str(out)
    # Identical protected primitives to the exported SEEK vector field.
    m._FUNC_ENV['logabs'] = lambda x: np.log(np.sqrt(x*x + 1e-8) + 1e-4)
    m._FUNC_ENV['sqrtabs'] = lambda x: np.sqrt(np.sqrt(x*x + 1e-8) + 1e-8)
    m.median_field = lambda recs, field: float(np.median([r[field] for r in recs])) if recs else None
    m.mean_field = lambda recs, field: float(np.mean([r[field] for r in recs if np.isfinite(r[field])])) if any(np.isfinite(r[field]) for r in recs) else np.inf
    detail, summaries, sensitivity, sensitivity_summary, problems = [], [], [], [], []
    grid_spec = importlib.util.spec_from_file_location('sensitivity_grid', ROOT/'03_hyperparameter_sensitivity/run_sub.py')
    grid = importlib.util.module_from_spec(grid_spec); grid_spec.loader.exec_module(grid)

    @functools.lru_cache(maxsize=None)
    def load_arm(key, directory, arm, system):
        files = m._arm_files(directory, arm)
        recs = []
        test, dim = m.load_test(system)
        for source in files:
            data = json.loads(Path(source).read_text())
            # This cached field is the supplied engine's physical structure cost.
            # A SymPy node count is a different metric; do not silently substitute it.
            complexity = data['equation_complexity']
            recs.append(dict(time=float(data['training_seconds']), complexity=float(complexity),
                             equations=data['equations'], mse=m.arm_rollout_mse(data['equations'], test, dim, dt=m._EVAL_DT[system])))
        expected = 2 if a.quick else (5 if key == 'challenge' else 10)
        if len(recs) != expected:
            problems.append(f'{key}/{Path(directory).name}/{arm}: expected {expected}, found {len(recs)}')
        seeds = [int(Path(f).stem.split('_s')[-1]) for f in files]
        if sorted(seeds) != list(range(expected)):
            problems.append(f'{key}/{Path(directory).name}/{arm}: unexpected or duplicate seeds {seeds}')
        for f, r in zip(files, recs):
            raw = json.loads(Path(f).read_text())
            hp = raw.get('hyperparameters', {})
            detail.append(dict(experiment=key, condition=Path(directory).name, arm=arm,
                               seed=int(Path(f).stem.split('_s')[-1]), source=str(Path(f).relative_to(a.ablation_root.resolve())),
                               mse=r['mse'], complexity=r['complexity'], training_seconds=r['time'],
                               finite=bool(np.isfinite(r['mse'])), source_sha256=sha256(f),
                               validation_fraction=hp.get('validation_fraction'), resource_tier=hp.get('common_dag_resource_tier'),
                               time_budget_limited=raw.get('time_budget_limited'),
                               complexity_definition='archived equation_complexity (engine physical_structure_cost)'))
        finite = [r['mse'] for r in recs if np.isfinite(r['mse'])]
        summaries.append(dict(experiment=key, condition=Path(directory).name, arm=arm,
                              n_total=len(recs), n_finite=len(finite), n_nonfinite=len(recs)-len(finite),
                              mse_mean=float(np.mean(finite)) if finite else np.inf,
                              complexity_mean=float(np.mean([r['complexity'] for r in recs])) if recs else np.nan,
                              complexity_median=m.median_field(recs, 'complexity'),
                              training_seconds_median=m.median_field(recs, 'time')))
        return recs
    m.load_arm = load_arm
    old_collect = m.collect_system_dt
    def collect(key, system, dt):
        bucket = old_collect(key, system, dt)
        if key == 'challenge':
            directory = str(Path(m.ABL_ROOT)/m.ABLATION_SPEC[key]['dir']/'results'/m._sysdt(system, dt))
            for b, (arm, _, _) in zip(bucket, m.ABLATION_SPEC[key]['arms']):
                b['complexity'] = m.mean_field(load_arm(key, directory, arm, system), 'complexity')
        return bucket
    m.collect_system_dt = collect

    def sensitivity_series(panel):
        base, dirs = m._value_dirs(panel)
        expected_values = sorted(float(v) for v in grid.PARAMS[panel['param']]['grid'])
        if [float(d) for d in dirs] != expected_values:
            problems.append(f"{panel['param']}: expected grid {expected_values}, found {dirs}")
        x = np.array([float(d) for d in dirs])
        ref_dir = next(d for d in dirs if float(d) == panel['default'])
        series, flags = [], []
        for ni, (fname, label, color) in enumerate(panel['noise']):
            ref_path = Path(base)/ref_dir/fname
            refs = {int(r['Seed']): structure(r['equations'], m) for r in m.parse_txt_blocks(ref_path)} if ref_path.exists() else {}
            mean, lo, hi = [np.full(len(dirs), np.nan) for _ in range(3)]
            for xi, directory in enumerate(dirs):
                path = Path(base)/directory/fname
                if not path.exists():
                    problems.append(f'Missing sensitivity condition: {path.relative_to(a.sensitivity_root.resolve())}')
                    continue
                recs = m.parse_txt_blocks(path)
                if len(recs) != (2 if a.quick else 5): problems.append(f'{path}: found {len(recs)} seeds')
                actual_seeds = [int(r['Seed']) for r in recs]
                if sorted(actual_seeds) != sorted(grid.SEEDS[:2] if a.quick else grid.SEEDS):
                    problems.append(f'{path}: unexpected or duplicate seeds {actual_seeds}')
                values = []
                for rec in recs:
                    if panel['param'] == 'structure_switch_delta_bic' and 'Max rel RMSE' not in rec:
                        # Same full-resolution derivative metric as worker.py, using exported equations.
                        data_root = ROOT/'dataset/clean-data/limit_cyc'
                        X = np.load(data_root/'limit_cyc_traj30_N30.npy')
                        D = np.load(data_root/'limit_cyc_traj30_N30_derivative.npy')
                        pred = m.make_vector_rhs(rec['equations'], 2)(X.reshape(-1, 2)).reshape(X.shape)
                        v = float(np.max(np.sqrt(np.mean((pred-D)**2, axis=(0,1))) / (np.sqrt(np.mean(D**2, axis=(0,1)))+1e-12)))
                        origin = 'recomputed from exported equation and full-resolution derivatives'
                    else:
                        metric_key = 'Max rel RMSE' if panel['param'] == 'structure_switch_delta_bic' else panel['metric']
                        v = float(rec[metric_key]); origin = 'saved per-seed metric'
                    seed = int(rec['Seed']); changed = seed in refs and structure(rec['equations'], m) != refs[seed]
                    if changed: flags.append((ni, xi))
                    values.append(v)
                    sensitivity.append(dict(parameter=panel['param'], system=panel['system'], value=float(directory),
                                            noise_file=fname, seed=seed, metric=v, finite=bool(np.isfinite(v)),
                                            structure_changed=changed, reference=panel['default'], origin=origin,
                                            source=str(path.relative_to(a.sensitivity_root.resolve())), source_sha256=sha256(path)))
                vals = np.asarray(values); finite = vals[np.isfinite(vals)]
                if len(finite):
                    mean[xi] = finite.mean()
                    if len(finite) > 1:
                        transformed = np.log10(finite) if panel['ylog'] else finite
                        center = transformed.mean()
                        half = student_t.ppf(.975, len(finite)-1)*transformed.std(ddof=1)/np.sqrt(len(finite))
                        lo[xi], hi[xi] = (10**(center-half),10**(center+half)) if panel['ylog'] else (center-half,center+half)
                sensitivity_summary.append(dict(parameter=panel['param'], value=float(directory), noise_file=fname,
                                                n_total=len(vals), n_finite=len(finite), mean=mean[xi], ci_low=lo[xi], ci_high=hi[xi],
                                                n_nonfinite=len(vals)-len(finite),
                                                ci_scale='log10' if panel['ylog'] else 'linear'))
            series.append((label, color, mean, lo, hi))
        return x, series, sorted(set(flags))
    m.load_sensitivity_series = sensitivity_series
    m.SENS_PANELS[0]['default'] = a.reference_validation
    builders = []
    if a.figures in ['all', 'ablation']:
        builders += [(k, getattr(m, 'fig_'+k)) for k in ['koopman','weakflow','pareto','challenge']]
    if a.figures in ['all', 'sensitivity']: builders.append(('sensitivity', m.fig_sensitivity))
    for name, fn in builders:
        try: fn()
        except Exception as e: problems.append(f'{name}: {type(e).__name__}: {e}')
    write_csv(out/'ablation_per_seed.csv', detail)
    write_csv(out/'ablation_summary.csv', summaries)
    write_csv(out/'sensitivity_per_seed.csv', sensitivity)
    write_csv(out/'sensitivity_summary.csv', sensitivity_summary)
    report = dict(training=False, quick=a.quick, n_ablation_records=len(detail), n_sensitivity_records=len(sensitivity),
                  problems=problems, reference_validation=a.reference_validation,
                  paper_alignment_checked=False, alignment_note='Replay evaluates archived equations and parameter scans; it does not rerun discovery.',
                  protocol='Finite-seed arithmetic MSE means; median runtime; challenge mean complexity. '
                  'Sensitivity arithmetic means; t confidence bands computed in log10 space for log panels (bands concern the log mean), linear otherwise. '
                  'Normalized expanded symbolic terms compared by actual seed. The four supplied ablations define the paper experiment set.')
    (out/'replay_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if problems: raise SystemExit(1)


if __name__ == '__main__':
    main()
