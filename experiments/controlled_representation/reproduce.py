"""Recompute cubic metrics and recreate Figure 2 and the Note 11 tables."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
METHODS = ('P3', 'P5', 'P7', 'P11', 'SEEK')
TERM = 'x1*x1*x1'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def stage_row(seed, name, metric):
    terms = metric['active_terms']
    cubic = [t['coefficient'] for t in terms if t['term'] == TERM]
    if len(cubic) > 1:
        raise ValueError('Repeated cubic coefficient')
    coefficient = cubic[0] if cubic else 0.0
    return dict(seed=seed, stage=name, candidate_id=metric['candidate_id'],
                correct_support=int(len(terms) == 1 and bool(cubic)),
                missing_true_terms=int(not cubic),
                spurious_terms=sum(t['term'] != TERM for t in terms),
                active_support=';'.join(t['term'] for t in terms),
                active_coefficients=json.dumps({t['term']:t['coefficient'] for t in terms}),
                cubic_coefficient=coefficient, cubic_relative_error=abs(coefficient + 1),
                n_observables=metric['n_observables'],
                expression_complexity=metric['expression_complexity'],
                operator_propagation_nmse=metric['heldout_operator_propagation_nmse'],
                raw_field_mse=metric['field_pre_mse'], sparse_field_mse=metric['field_post_mse'],
                ode_rollout_nmse=metric['post_sparsification_ode_rollout_nmse'], tag=metric['tag'])


def summarize_fixed(folder, out, seeds):
    rows = read_csv(folder / 'model_results_by_seed.csv')
    identities = [(r['method'], int(r['seed'])) for r in rows]
    expected = {(method, seed) for method in METHODS for seed in seeds}
    if len(identities) != len(set(identities)) or set(identities) != expected:
        raise ValueError('Fixed-basis archive has missing or duplicate method/seed records')
    summary, equations = [], []
    for method in METHODS:
        group = [r for r in rows if r['method'] == method]
        if any(r['status'] != 'ok' or r['test_status'] != 'ok' for r in group):
            raise ValueError('Failed fixed-basis records must be reported before aggregation')
        if any(float(r['dt']) != .1 or (int(r['train_count']), int(r['validation_count'])) != (21, 9) for r in group):
            raise ValueError('Unexpected sampling interval or split')
        values = np.array([float(r['test_operator_full_horizon_nmse']) for r in group])
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite propagation metric')
        summary.append(dict(method=method, n_total=len(group),
                            correct_final_equations=sum(r['refined_complete_recovery'] == 'True' for r in group),
                            propagation_nmse_mean=float(np.mean(values)),
                            propagation_nmse_sample_sd=float(np.std(values, ddof=1)),
                            propagation_nmse_median=float(np.median(values)),
                            propagation_nmse_q25=float(np.quantile(values, .25)),
                            propagation_nmse_q75=float(np.quantile(values, .75))))
        for r in group:
            if int(r['seed']) == 0:
                equations.append(dict(method=method, seed=0, observable_basis=r['operator_dictionary'],
                                      raw_generator_equation=r['generator_equation'], final_equation=r['refined_equation']))
    write_csv(out / 'fixed_basis_propagation.csv', summary)
    if equations:
        write_csv(out / 'fixed_basis_equations.csv', equations)
    write_csv(out / 'fixed_basis_per_seed.csv', rows)
    # Check the supplied aggregate against the independent per-seed calculation.
    if (folder / 'test_summary.csv').exists():
        old = {r['method']: r for r in read_csv(folder / 'test_summary.csv')}
        for row in summary:
            np.testing.assert_allclose(row['propagation_nmse_median'],
                                       float(old[row['method']]['operator_full_horizon_nmse_median']), rtol=1e-12)
    return summary


def summarize_feedback(folder, out, seeds):
    data = json.loads((folder / 'cubic_jprop_dt01_10seed.json').read_text())
    blocks = data['per_seed']
    if sorted(p['seed'] for p in blocks) != sorted(seeds) or len(blocks) != len(seeds):
        raise ValueError('Feedback records have missing or duplicate seeds')
    if (data['dt'], data['validation_fraction'], data['resource_tier'], data['test_point_count']) != (.1, .3, 1, 90):
        raise ValueError('Unexpected feedback experiment configuration')
    stages, paired = [], []
    metrics = {'initial_SEEK_selection': [], 'selection_without_equation_consistency': []}
    for block in sorted(blocks, key=lambda b: b['seed']):
        calls = block['selection_calls']
        if len(calls) < 2 or any('snapshot_error' in c for c in calls):
            raise ValueError('Incomplete recorded selection stages')
        first, last = calls[0], calls[-1]
        for call in calls:
            ids = [c['candidate_id'] for c in call['candidates']]
            assert ids == call['candidate_ids_native'] == call['candidate_ids_alternative']
            assert len(ids) == call['candidate_count']
            by_id = {c['candidate_id']: c for c in call['candidates']}
            for winner in [call['full'], call['jprop']['stage4_final']]:
                actual = by_id[winner['candidate_id']]
                assert actual['term_names'] == winner['term_names']
                np.testing.assert_array_equal(actual['coefficients'], winner['coefficients'])
                np.testing.assert_array_equal(actual['operator'], winner['operator'])
        native, alternative = first['full'], first['jprop']['stage4_final']
        initial = stage_row(block['seed'], 'initial_SEEK_selection', native)
        other = stage_row(block['seed'], 'selection_without_equation_consistency', alternative)
        final = stage_row(block['seed'], 'final_native_SEEK', last['full'])
        stages += [other, initial, final]
        paired.append(dict(seed=block['seed'], pool_size=first['candidate_count'],
                           observable_space_count=first['observable_space_count'],
                           correct_support_available=int(first['correct_support_available']),
                           native_correct_support=initial['correct_support'],
                           alternative_correct_support=other['correct_support'],
                           native_missing_terms=initial['missing_true_terms'],
                           alternative_missing_terms=other['missing_true_terms'],
                           native_extra_terms=initial['spurious_terms'], alternative_extra_terms=other['spurious_terms']))
        metrics['initial_SEEK_selection'].append(native)
        metrics['selection_without_equation_consistency'].append(alternative)
    table = []
    names = {'n_observables': 'observables', 'expression_complexity': 'structural_complexity',
             'heldout_operator_propagation_nmse': 'validation_operator_propagation_nmse',
             'field_pre_mse': 'test_raw_field_mse', 'field_post_mse': 'test_sparse_field_mse',
             'post_sparsification_ode_rollout_nmse': 'test_ode_rollout_nmse'}
    for name, group in metrics.items():
        selected = [r for r in stages if r['stage'] == name]
        row = dict(selector=name, n_total=len(group), correct_support=sum(r['correct_support'] for r in selected),
                   runs_missing_true_terms=sum(r['missing_true_terms'] > 0 for r in selected),
                   runs_with_spurious_terms=sum(r['spurious_terms'] > 0 for r in selected),
                   spurious_terms_median=float(np.median([r['spurious_terms'] for r in selected])),
                   spurious_terms_min=min(r['spurious_terms'] for r in selected),
                   spurious_terms_max=max(r['spurious_terms'] for r in selected),
                   active_terms_median=float(np.median([len(r['active_terms']) for r in group])),
                   cubic_relative_error_median=float(np.median([r['cubic_relative_error'] for r in selected])))
        for source, label in names.items():
            values = np.asarray([r[source] for r in group], float)
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite selection metric')
            row[label + '_median'] = float(np.median(values))
            row[label + '_min'] = float(np.min(values))
            row[label + '_max'] = float(np.max(values))
        table.append(row)
    native_stages = []
    for name in ['initial_SEEK_selection', 'final_native_SEEK']:
        group = [r for r in stages if r['stage'] == name]
        errors = [r['cubic_relative_error'] for r in group]
        native_stages.append(dict(stage=name, n_total=len(group), correct_support=sum(r['correct_support'] for r in group),
                                  missing_true_terms=sum(r['missing_true_terms'] for r in group),
                                  spurious_terms_median=float(np.median([r['spurious_terms'] for r in group])),
                                  spurious_terms_min=min(r['spurious_terms'] for r in group),
                                  spurious_terms_max=max(r['spurious_terms'] for r in group),
                                  cubic_relative_error_mean=float(np.mean(errors)),
                                  cubic_relative_error_sample_sd=float(np.std(errors, ddof=1)),
                                  cubic_relative_error_median=float(np.median(errors)),
                                  cubic_relative_error_min=min(errors), cubic_relative_error_max=max(errors)))
    write_csv(out / 'mechanism_stage_records.csv', stages)
    write_csv(out / 'prop_complexity.csv', table)
    write_csv(out / 'prop_complexity_paired.csv', paired)
    write_csv(out / 'native_stage_recovery.csv', native_stages)
    return table, native_stages


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--results-root', type=Path, default=ROOT / 'results')
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    a = p.parse_args()
    out = a.output_dir.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        p.error('Choose a fresh output directory outside the source and archives.')
    (out / 'statistics').mkdir(parents=True)
    (out / 'figures').mkdir()
    statistics = out / 'statistics'
    fixed = summarize_fixed(a.results_root / 'fixed_basis', statistics, a.seeds)
    feedback, stages = summarize_feedback(a.results_root / 'feedback_selection', statistics, a.seeds)
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    env.setdefault('MPLCONFIGDIR', str(out / '.mplcache'))
    publication_archive = a.results_root.resolve() == (ROOT / 'results').resolve()
    renderer = 'plot_mechanism.py' if publication_archive else 'plot_mechanism_generic.py'
    plot_args = ['--results-root', str(a.results_root.resolve())] if publication_archive else []
    subprocess.run([sys.executable, '-B', str(ROOT / 'source' / renderer),
                    '--input-dir', str(statistics), '--output-dir', str(out / 'figures'), *plot_args], env=env, check=True)
    report = dict(training=False, per_seed_fixed_basis_records=len(METHODS)*len(a.seeds),
                  feedback_seeds=len(a.seeds), fixed_basis_summary=fixed,
                  initial_selection_summary=feedback, native_stage_summary=stages,
                  alternative_independently_refined=False, weak_integral_only_snapshot_available=False,
                  paper_scope='Main Figure 2 and Supplementary Note 11; table identifiers follow LaTeX labels.',
                  source_sha256={str(f.relative_to(a.results_root)): hashlib.sha256(f.read_bytes()).hexdigest()
                                 for f in a.results_root.rglob('*') if f.is_file() and f.suffix in ('.csv', '.json')})
    (out / 'replay_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
