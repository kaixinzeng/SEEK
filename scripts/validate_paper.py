"""Check current manuscript statistics and the assembled six-figure replay."""
from pathlib import Path
import argparse
import csv
import hashlib
import json

import numpy as np
import pymupdf as fitz

ROOT=Path(__file__).resolve().parents[1]


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def check_quantity_artwork():
    """Check the four-line natural-frequency annotation in the vector asset."""
    with fitz.open(ROOT/'scripts/figures/assets/physical_quantities.pdf') as doc:
        page = doc[0]
        region = fitz.Rect(124, 20, 188, 56)
        spans = [s for b in page.get_text('dict')['blocks'] if 'lines' in b
                 for line in b['lines'] for s in line['spans']
                 if region.contains(fitz.Rect(s['bbox'])) and s['text'].strip()]
        spans.sort(key=lambda s:s['bbox'][1])
        assert [' '.join(s['text'].split()) for s in spans] == ['Natural frequency', '(rad/s)']
        drawings = page.get_drawings()
        numeric_lines = []
        for top, bottom in [(41.0, 47.0), (48.0, 54.0)]:
            box = fitz.Rect(130, top, 180, bottom)
            paths = [p for p in drawings if box.contains(p['rect'])
                     and p['type']=='f' and p['fill']==(0, 0, 0)]
            assert paths
            bounds = fitz.Rect(paths[0]['rect'])
            for path in paths[1:]:
                bounds |= path['rect']
            numeric_lines.append(bounds)
        lines = [fitz.Rect(s['bbox']) for s in spans] + numeric_lines
        assert all(abs((box.x0+box.x1)/2-155)<0.05 for box in lines)
        assert all(a.y1<b.y0 for a,b in zip(lines,lines[1:]))
    return dict(natural_frequency_lines=4, centered=True, numeric_lines_are_vector=True)


def check(replay, figures):
    checks={}
    cubic=ROOT/'experiments/controlled_representation/results'
    out=replay/'controlled_representation'
    statistics=out/'statistics'
    summary={r['group']:r for r in read_csv(statistics/'summary_statistics.csv')}
    fixed=read_csv(cubic/'fixed_basis/model_results_by_seed.csv')
    for group in ['P3','P5','P7','P11']:
        values=[float(r['test_operator_full_horizon_nmse']) for r in fixed if r['method']==group]
        assert len(values)==10
        for key,expected in [('arithmetic_mean',np.mean(values)),('median',np.median(values)),('sample_sd',np.std(values,ddof=1))]:
            np.testing.assert_allclose(float(summary[group][key]),expected,rtol=1e-12,atol=0)
    raw=json.loads((cubic/'feedback_selection/cubic_jprop_dt01_10seed.json').read_text())
    for label,call_index in [('selected',0),('refined',-1)]:
        values=[abs(b['selection_calls'][call_index]['full']['active_terms'][0]['coefficient']+1) for b in raw['per_seed']]
        for key,expected in [('arithmetic_mean',np.mean(values)),('median',np.median(values)),('sample_sd',np.std(values,ddof=1))]:
            np.testing.assert_allclose(float(summary[label][key]),expected,rtol=1e-12,atol=0)
    candidates=read_csv(statistics/'candidate_pools.csv')
    matrix=read_csv(statistics/'native_observables_and_refinement.csv')
    assert len(candidates)==647 and len(matrix)==70
    assert len({(r['seed'],r['candidate_id']) for r in candidates})==647
    native=[r for r in candidates if r['selected_native']=='True']
    alternative=[r for r in candidates if r['selected_alternative']=='True']
    assert len(native)==len(alternative)==10
    assert sum(r['cubic_only']=='True' for r in native)==10
    assert sum(r['cubic_only']=='True' for r in alternative)==8
    assert all(len(r['operator_lineage'])==64 for r in candidates)
    for b in raw['per_seed']:
        pool=b['selection_calls'][0]
        actual=[r for r in candidates if int(r['seed'])==b['seed']]
        assert len(actual)==pool['candidate_count']
        by_id={r['candidate_id']:r for r in actual}
        for r in pool['candidates']:
            a=by_id[str(r['candidate_id'])]
            assert json.loads(a['active_terms'])==r['active_terms']
            np.testing.assert_allclose(float(a['propagation_nmse']),r['heldout_operator_propagation_nmse'],rtol=1e-12,atol=0)
            np.testing.assert_allclose(float(a['test_field_mse']),r['field_post_mse'],rtol=1e-12,atol=0)
        cells=[r for r in matrix if int(r['seed'])==b['seed']]
        for r in cells:
            assert (r['observable_present']=='True') == (r['term'] in pool['full']['term_names'])
            assert (r['active_equation_term']=='True') == (r['term']=='x1*x1*x1')
    layout=json.loads((out/'figures/layout_audit.json').read_text())
    assert layout['equal_width_cells']==70 and layout['c_refined_sd']==0
    checks['figure2']=dict(candidate_records=647,observable_matrix_cells=70,
        native_correct=10,alternative_correct=8,arithmetic_means_verified=True,
        sample_sd_verified=True,legacy_medians_retained=True,zero_sd_not_inflated=True)

    md=replay/'mdbench/results/physical_parameter_analysis_clean'
    recovery=read_csv(md/'complete_recovery_matrix.csv')
    audit=json.loads((md/'figure4_audit.json').read_text())
    assert len(recovery)==63
    assert len({r['ID'] for r in recovery})==63
    for method,count in audit['recovery_counts'].items():
        assert sum(int(r[method]) for r in recovery)==count
    assert audit['recovery_counts']['SEEK']==34 and audit['recovery_counts']['PySR']==14
    assert audit['row_totals_style']=='black numbers at row ends; no total bars'
    caption=(replay/'mdbench/figures/combined_figure_caption.tex').read_text()
    assert 'numbers at the end of each row' in caption and 'bars give totals' not in caption
    checks['figure4']=dict(recovery_cells=63*9,recovery_counts=audit['recovery_counts'],caption_matches_totals=True)

    canonical=read_csv(replay/'canonical/statistics/mse_per_seed.csv')
    canonical_checks={}
    for method,finite_count,median in [('SEEK',30,7.48961333e-13),('WSINDy',28,.1389180845)]:
        values=np.array([float(r['mse']) for r in canonical if r['system']=='vanderpol'
                         and np.isclose(float(r['dt']),.5) and r['method']==method])
        assert len(values)==30 and np.isfinite(values).sum()==finite_count
        np.testing.assert_allclose(np.median(values[np.isfinite(values)]),median,rtol=1e-8,atol=0)
        canonical_checks[method]=dict(total=30,finite=finite_count,median=median)
    checks['figure3']=dict(vanderpol_largest_interval=canonical_checks)

    # Static quantity-illustration annotations must agree with computed values.
    physical=read_csv(replay/'real/physical_summary.csv')
    quantities={r['system']:r for r in physical if r['method']=='SEEK' and
                np.isclose(float(r['sampling_period_s']),
                           {'Pendulum':.3,'Wheel_shimmy':.11,'Neural_integration':.02,'Inverted_Flag':.2}[r['system']])}
    for system,estimate,error in [('Pendulum',.423,1.00),('Wheel_shimmy',14.766,.19),('Inverted_Flag',1.604,1.93)]:
        assert round(float(quantities[system]['estimated_value']),3)==estimate
        assert round(float(quantities[system]['relative_error_percent']),2)==error
    recordings=read_csv(replay/'real/physical_per_trajectory.csv')
    neuronal=sorted([r for r in recordings if r['system']=='Neural_integration' and r['method']=='SEEK'
                     and np.isclose(float(r['sampling_period_s']),.02)],key=lambda r:int(r['trajectory_index']))
    assert [round(float(r['estimated_value']),2) for r in neuronal]==[-83.18,-78.16]
    assert [round(float(r['relative_error_percent']),2) for r in neuronal]==[.41,.64]
    # Auxiliary wheel quantities support the natural-frequency calculation.
    wheel=quantities['Wheel_shimmy']
    assert round(float(wheel['auxiliary_estimate']),3)==.031
    damping_error=100*abs(float(wheel['auxiliary_estimate'])/float(wheel['auxiliary_reference'])-1)
    assert round(damping_error,2)==15.83
    checks['figure5']=dict(physical_illustration_annotations_match_recomputed_quantities=True,
                          neuronal_recordings=2,physical_quantity_systems=4,
                          wheel_auxiliary_values_verified=True,
                          annotation_layout=check_quantity_artwork())

    power=json.loads((replay/'power/main/figure_audit.json').read_text())
    assert power['c_extra_diamond_removed'] and power['c_conditional_subset_label_retained']
    assert '5/10' in power['finite_count_labels']
    table=read_csv(ROOT/'experiments/power_systems/paper_inputs/main/tables/all_480runs_resource_aligned_memory_audited.csv')
    selected=[r for r in table if r['case']=='case39' and r['display_method']=='PySR' and np.isclose(float(r['dt']),.1)]
    assert len(selected)==10 and sum(np.isfinite(float(r['MSE'])) for r in selected)==5
    strip=json.loads((figures/'components/hspc_strip_provenance.json').read_text())
    assert [r['positions'] for r in strip['interval_labels']]==[6,7,11,16,31]
    checks['figure6']=dict(extra_diamond_removed=True,pysr_finite=5,pysr_total=10,
                          failed_records_retained=True,hspc_positions=[6,7,11,16,31])

    manifest=json.loads((figures/'paper_figure_manifest.json').read_text())
    assert manifest['manuscript']=='SEEK' and not manifest['training']
    assert sorted(f['number'] for f in manifest['figures'])==list(range(1,7))
    for f in manifest['figures']:
        pdf=figures/f['file']
        assert hashlib.sha256(pdf.read_bytes()).hexdigest()==f['sha256']
        with fitz.open(pdf) as doc:
            assert len(doc)==1 and doc[0].rect.width>0 and doc[0].rect.height>0
        assert pdf.with_suffix('.png').is_file()
    for name,record in manifest['inputs'].items():
        prefix,relative=name.split('/',1)
        base={'package':ROOT,'replay':replay,'generated':figures}[prefix]
        assert hashlib.sha256((base/relative).read_bytes()).hexdigest()==record['sha256'],name
    checks['assembled_figures']=dict(figures=6,input_files=len(manifest['inputs']),all_hashes_verified=True)
    return checks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay-root',type=Path,required=True)
    p.add_argument('--figure-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():p.error('Choose a new report path.')
    errors=[]
    checks={}
    try:
        checks=check(a.replay_root.resolve(),a.figure_dir.resolve())
    except (AssertionError,ValueError,KeyError,OSError) as exc:
        import traceback
        errors.append(traceback.format_exc())
    result=dict(passed=not errors,manuscript='SEEK',checks=checks,errors=errors,
                scope='Archived statistics, selected publication display conventions and assembled figure/source integrity; no training.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=not errors,report=str(a.output)),indent=2))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
