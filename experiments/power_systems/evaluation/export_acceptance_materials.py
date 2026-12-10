"""Export evidence tables for the power-system acceptance checklist; never train."""
from pathlib import Path
import argparse,csv,hashlib,json,math,statistics
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
CASES=[('case9',3,.1),('case14',5,.05),('case57',7,.05),('case39',10,.1)]
METHODS=['SEEK','PSE','WSINDy','SINDy','PySR','EQL']
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    out=a.output_dir.resolve()
    if out.exists():p.error('Choose a fresh output directory')
    out.mkdir(parents=True)
    runs=read(ROOT/'paper_inputs/main/tables/all_480runs_resource_aligned_memory_audited.csv')
    archived=read(ROOT/'provenance/archive_coverage.csv')
    summaries=[];coverage=[];mapping=[]
    for case,n,larger in CASES:
        for regime,dt in [('dt001',.01),('mixed',larger)]:
            g=[r for r in runs if (r['case'],r['regime'])==(case,regime)]
            if len(g)!=60:raise ValueError('Incomplete condition: '+case+'/'+regime)
            c=[r for r in archived if r['case']==case and float(r['dt'])==dt]
            original=ROOT/f'power_systems/{n}_machine/historical_inputs/dt{dt:g}/original_observations.npy'
            reference=ROOT/f'power_systems/{n}_machine/reference/dt{dt:g}/test.npy'
            plan=ROOT/f'power_systems/{n}_machine/reference/dt{dt:g}/plan.json'
            coverage.append(dict(system=f'{n}_machine',states=2*n,dt=dt,metrics=len(c),
                equations=sum(r['equations']=='True' for r in c),
                native_metadata=sum(r['native_model_metadata']=='True' for r in c),
                rerun_data_shape=f'12x21x{2*n}',historical_full_observations_verified=original.exists(),
                historical_test_reference=reference.exists(),historical_plan=plan.exists(),
                exact_input_sha256=sha(original) if original.exists() else '',
                note='Exact historical input recovered and hash-verified' if original.exists() else 'Packaged rerun arrays are regenerated; full historical input identity remains unverified'))
            for method in METHODS:
                h=sorted([r for r in g if r['display_method']==method],key=lambda r:int(r['seed']))
                if len(h)!=10 or [int(r['seed']) for r in h]!=list(range(42,52)):raise ValueError('Wrong seed set')
                errors=[float(r['MSE']) for r in h];finite=[v for v in errors if math.isfinite(v)]
                times=[float(r['train_seconds']) for r in h];nodes=[float(r['complexity']) for r in h]
                summaries.append(dict(case=case,states=2*n,regime=regime,dt=dt,method=method,n=10,
                    reported_complete=sum(r['status']=='complete' for r in h),finite_MSE=len(finite),nonfinite_MSE=10-len(finite),
                    MSE_median_all10=statistics.median(errors),MSE_mean_all10=statistics.mean(errors),
                    MSE_std_finite_only=statistics.stdev(finite) if len(finite)>1 else '',
                    MSE_Q1_finite_only=float(np.quantile(finite,.25)) if finite else '',
                    MSE_Q3_finite_only=float(np.quantile(finite,.75)) if finite else '',
                    native_time_median_s=statistics.median(times),native_time_mean_s=statistics.mean(times),
                    native_time_std_s=statistics.stdev(times),complexity_median=statistics.median(nodes),
                    seeds='42-51',failed_rollout_seeds=','.join(r['seed'] for r in h if not math.isfinite(float(r['MSE']))),
                    statistics_scope='MSE mean/median include inf; error SD and quartiles are explicitly finite-only; status is archived, not a new rerun'))
            for figure,panel in [('Figure5','a' if regime=='dt001' else 'b'),('SupplementaryFigure2','a' if regime=='dt001' else 'b')]:
                mapping.append(dict(figure=figure,panel=panel,case=case,dt=dt,
                    input='paper_inputs/main/tables/all_480runs_resource_aligned_memory_audited.csv' if figure=='Figure5' else 'paper_inputs/tradeoff/inputs/all_480runs_resource_aligned_memory_audited.csv',
                    selection=f'regime={regime}; case={case}; 6 methods x 10 seeds',
                    renderer='plot/renderers/main_figure.py' if figure=='Figure5' else 'plot/renderers/tradeoff.py',
                    rule='Finite-only boxes with counts' if figure=='Figure5' else 'Native time/MSE medians; temporal residual variance; finite subset explicitly hollow when median MSE is inf'))
    for figure,panel,file,rule,renderer in [
        ('Figure5','c','paper_inputs/main/tables/main_residual_VAR_bubble_summaries.csv','case39; coarse-period MSE/native-time medians and residual-variance radius','main_figure.py'),
        ('Figure5','d','paper_inputs/main/tables/G4_test0_fixed_representatives_2406samples.csv','actual fifth-ranked pooled-MSE fit per method; original coordinates; G4/test0','main_figure.py'),
        ('Figure5','e','paper_inputs/main/tables/all_480runs_resource_aligned_memory_audited.csv','mixed regime; native time median and IQR across ten fits','main_figure.py'),
        ('Figure5','f','paper_inputs/main/tables/verified_per_run_records.csv','80 observer records; per-fit sampled parent+descendant RSS peak; median and IQR; distinct batch from native timing','main_figure.py'),
        ('SupplementaryFigure3','all','paper_inputs/phase/case39_existing_predictions.npz','test0; all machines; fixed representative_selection.csv','phase_portraits.py'),
        ('SupplementaryFigure4','all','paper_inputs/phase/case39_existing_predictions.npz','test1; same representative models as test0','phase_portraits.py')]:
        mapping.append(dict(figure=figure,panel=panel,case='case39' if panel in ['c','d','all'] else 'all',dt=.1 if panel in ['c','d','all'] else 'both/system-specific',input=file,selection=rule,renderer='plot/renderers/'+renderer,rule=rule))
    write(out/'summary_48conditions_with_failure_policy.csv',summaries)
    write(out/'condition_coverage_8conditions.csv',coverage)
    write(out/'paper_panel_input_map.csv',mapping)
    for case,n,larger in CASES:write(out/f'SI_case{n}_two_period_statistics.csv',[r for r in summaries if r['case']==case])
    scripts={'SEEK':'koopman_symbolic_Sep02.py','PSE':'run_python_pse.py','WSINDy':'wsindy_for_handi.py','SINDy':'sindy_for_handi.py','PySR':'pysr_for_handi.py','EQL':'eql_for_handi.py'}
    versions=[dict(method=m,source='utils/core/'+name,sha256=sha(ROOT/'utils/core'/name),
        pin_scope='Bundled source exact bytes; does not pin third-party training dependencies',
        historical_commands_scope='Only archived plans can establish the exact historical invocation; current configs are rerun settings') for m,name in scripts.items()]
    write(out/'engine_source_map.csv',versions)
    missing=[r for r in archived if r['equations']!='True' or r['native_model_metadata']!='True']
    write(out/'missing_per_run_artifacts.csv',missing)
    (out/'export_record.json').write_text(json.dumps(dict(conditions=48,runs=480,panels=len(mapping),equation_files=360,native_metadata=140,
        numerical_values_changed=False,no_training=True,source_table_sha256=sha(ROOT/'paper_inputs/main/tables/all_480runs_resource_aligned_memory_audited.csv')),
        indent=2),encoding='utf-8')
    print(json.dumps(dict(output=str(out),conditions=len(summaries),panel_mappings=len(mapping),exact_historical_inputs=sum(r['historical_full_observations_verified'] for r in coverage)),indent=2))
if __name__=='__main__':main()
