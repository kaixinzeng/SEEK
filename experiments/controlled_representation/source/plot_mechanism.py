"""Figure 2: fixed-space control, paired selection, native SEEK refinement.

All values come from archived experiments. No training or model fitting.
Run with a Python environment containing numpy, matplotlib and sympy.
"""
from pathlib import Path
import csv
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input-dir', type=Path, required=True, help='Statistics output directory')
parser.add_argument('--results-root', type=Path, default=Path(__file__).resolve().parents[1] / 'results')
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
ROOT = args.output_dir.resolve()
SOURCE = args.results_root.resolve()
ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplcache'))
import numpy as np
import sympy as sp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
from matplotlib.transforms import ScaledTranslation

DATA = args.input_dir.resolve()
DATA.mkdir(parents=True, exist_ok=True)
FIXED = SOURCE / 'fixed_basis/model_results_by_seed.csv'
NATIVE = SOURCE / 'feedback_selection/cubic_jprop_dt01_10seed.json'
fixed = list(csv.DictReader(FIXED.open()))
archive = json.loads(NATIVE.read_text())
BLUE, TEAL, ORANGE = '#326F98', '#2A8B7B', '#CF7843'
GRAY, AUX, INK, LIGHT = '#B4BEC6', '#D1E1E8', '#25333D', '#EDF0F2'
plt.rcParams.update({
    'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 8, 'mathtext.fontset': 'stix',
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .6, 'axes.labelpad': 3,
    'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.pad': 3, 'ytick.major.pad': 3,
    'text.color': INK, 'axes.labelcolor': INK,
})


def write_csv(name, rows):
    with (DATA / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def is_cubic(r):
    return [t['term'] for t in r['active_terms']] == ['x1*x1*x1']


def coeff_error(r):
    assert is_cubic(r)
    return abs(r['active_terms'][0]['coefficient'] + 1)


pools, chosen, failures, candidate_rows = [], [], [], []
for run in archive['per_seed']:
    call = run['selection_calls'][0]
    full, alt = call['full'], call['jprop']['stage4_final']
    final = run['selection_calls'][-1]['full']
    rr = call['candidates']
    assert is_cubic(full) and is_cubic(final)
    for term, coefficient in zip(full['term_names'], full['coefficients']):
        if term != 'x1*x1*x1':
            assert coefficient == [0.0]
    assert call['candidate_ids_native'] == call['candidate_ids_alternative']
    for label, selection in [('native', full), ('alternative', alt)]:
        matches = [r for r in rr if r['candidate_id'] == selection['candidate_id']]
        assert len(matches) == 1
        for key in ['heldout_operator_propagation_nmse', 'field_post_mse', 'active_terms']:
            assert matches[0][key] == selection[key]
    chosen.append(dict(seed=run['seed'], initial=full, final=final,
                       selected_error=coeff_error(full), refined_error=coeff_error(final)))
    pools.append(call)
    for r in rr:
        candidate_rows.append(dict(
            seed=run['seed'], candidate_id=r['candidate_id'],
            operator_lineage=hashlib.sha256(json.dumps([r['term_names'], r['operator']], sort_keys=True).encode()).hexdigest(),
            observable_functions=json.dumps(r['term_names']),
            active_terms=json.dumps(r['active_terms']),
            propagation_nmse=r['heldout_operator_propagation_nmse'],
            test_field_mse=r['field_post_mse'], cubic_only=is_cubic(r),
            selected_native=r['candidate_id'] == full['candidate_id'],
            selected_alternative=r['candidate_id'] == alt['candidate_id']))
    if not is_cubic(alt):
        assert [t['term'] for t in alt['active_terms']] == ['1']
        matches = [r for r in rr if is_cubic(r) and r['term_names'] == alt['term_names']
                   and r['operator'] == alt['operator']]
        assert matches
        for r in matches:
            assert r['heldout_operator_propagation_nmse'] == alt['heldout_operator_propagation_nmse']
            assert np.isclose(r['expression_complexity'] - alt['expression_complexity'], 2)
        distinct = {}
        for r in matches:
            distinct.setdefault(str(r['coefficients']), r)
        failures.append(dict(seed=run['seed'], constant=alt, native=full,
                             cubic_records=matches, cubic_distinct=list(distinct.values())))
assert len(candidate_rows) == 647
assert len(chosen) == 10 and len(failures) == 2
assert sum(r['selected_native'] for r in candidate_rows) == 10
assert sum(r['selected_alternative'] and r['cubic_only'] for r in candidate_rows) == 8
write_csv('candidate_pools.csv', candidate_rows)

terms = ['1', 'x1', 'x1*x1', 'x1*x1*x1', 'x1*x1*x1*x1', 'cos(x1)', 'x1*logabs(x1)']
term_labels = ['1', '$x$', '$x^2$', '$x^3$', '$x^4$', r'$\cos x$', r'$x\,\mathrm{logabs}(x)$']
groups = defaultdict(list)
for r in chosen:
    names = r['initial']['term_names']
    assert set(names) <= set(terms)
    groups[tuple(t for t in terms if t in names)].append(r)
groups = sorted(groups.items(), key=lambda pair: len(pair[0]))
assert [len(g[1]) for g in groups] == [4, 4, 2]
selected_median = float(np.median([r['selected_error'] for r in chosen]))
refined_median = float(np.median([r['refined_error'] for r in chosen]))
selected_mean = float(np.mean([r['selected_error'] for r in chosen]))
refined_mean = float(np.mean([r['refined_error'] for r in chosen]))
assert np.isclose(selected_median, .002358011735522969, rtol=1e-12)
assert np.isclose(refined_median, 3.0896232239285837e-9, rtol=1e-12)
assert len({r['refined_error'] for r in chosen}) == 1
native_rows = []
for gi, (dictionary, runs) in enumerate(groups):
    for r in runs:
        for term in terms:
            native_rows.append(dict(seed=r['seed'], group=gi, term=term,
                                    observable_present=term in dictionary,
                                    active_equation_term=term == 'x1*x1*x1',
                                    selected_cubic_error=r['selected_error'],
                                    refined_cubic_error=r['refined_error']))
write_csv('native_observables_and_refinement.csv', native_rows)
case_rows = []
for f in failures:
    for role, rr in [('constant_alternative', [f['constant']]),
                     ('same_operator_cubic', f['cubic_records']), ('native_selection', [f['native']])]:
        for r in rr:
            case_rows.append(dict(seed=f['seed'], role=role, candidate_id=r['candidate_id'],
                                  test_field_mse=r['field_post_mse'],
                                  propagation_nmse=r['heldout_operator_propagation_nmse'],
                                  complexity=r['expression_complexity'], observables=r['n_observables']))
write_csv('paired_failure_cases.csv', case_rows)


def clean(ax):
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(length=2.6, labelsize=7.25)
    ax.set_axisbelow(True)
    ax.grid(False, which='both', axis='both')
    for spine in ax.spines.values():
        spine.set_color('#57646D')


def panel(fig, x, y, letter, title):
    fig.text(x, y, letter, size=8/(370.6102/514.8), weight='bold')
    fig.text(x + .033, y, title, size=7/(370.6102/514.8), weight='normal')


def mean_label(value, prefix='Mean '):
    exponent = int(np.floor(np.log10(value)))
    return prefix + rf'${value/10**exponent:.2f}\times10^{{{exponent}}}$'


def selected_marker(ax, x, y, kind, cubic=True, size=58):
    """Selection outline plus a visible circle at exactly the same coordinate."""
    color, marker = (BLUE, 'D') if kind == 'native' else (ORANGE, 'x')
    if kind == 'native':
        ax.scatter(x, y, marker=marker, s=size, facecolors='none', edgecolors=color,
                   linewidths=.9, zorder=6)
    else:
        ax.scatter(x, y, marker=marker, s=size, color=color, linewidths=1.05, zorder=6)
    ax.scatter(x, y, s=6, color=TEAL if cubic else GRAY,
               edgecolors='white', linewidths=.25, zorder=7)


def save(fig, name):
    for ext in ('pdf', 'svg'):
        fig.savefig(ROOT / f'{name}.{ext}', facecolor='white')
    fig.savefig(ROOT / f'{name}.png', dpi=240, facecolor='white')
    plt.close(fig)


fig = plt.figure(figsize=(7.15, 4.9))
panel(fig, .015, .963, 'a', 'Fixed-space control')
panel(fig, .370, .963, 'b', 'Candidate selection')
panel(fig, .015, .428, 'c', 'Selected spaces and refinement')
TOP_BOTTOM, TOP_HEIGHT = .540, .370
LOWER_BOTTOM, LOWER_HEIGHT = .080, .244

# a: retain the fixed-space comparison supporting the first Results paragraph.
ax_a = ax = fig.add_axes([.08, TOP_BOTTOM, .250, TOP_HEIGHT])
medians = []
means = []
sds = []
statistics_rows = []
fixed_rows = []
x = sp.Symbol('x')
for j, m in enumerate(['P3', 'P5', 'P7', 'P11']):
    rr = sorted([r for r in fixed if r['method'] == m], key=lambda r: int(r['seed']))
    assert len(rr) == 10
    for r in rr:
        poly = sp.Poly(sp.sympify(r['refined_equation']), x)
        assert all(float(c) == 0 for (power,), c in poly.terms() if power != 3)
        assert float(poly.nth(3)) != 0
        fixed_rows.append(dict(seed=r['seed'], basis=m,
                               test_propagation_nmse=r['test_operator_full_horizon_nmse'],
                               final_equation=r['refined_equation']))
    yy = np.array([float(r['test_operator_full_horizon_nmse']) for r in rr])
    medians.append(float(np.median(yy)))
    means.append(float(np.mean(yy)))
    sds.append(float(np.std(yy,ddof=1)))
    statistics_rows.append(dict(panel='a',group=m,seeds=len(yy),arithmetic_mean=means[-1],median=medians[-1],sample_sd=sds[-1]))
    ax.scatter(j + np.linspace(-.09, .09, 10), yy, s=9, color=BLUE,
               alpha=.5, edgecolor='white', lw=.3, zorder=3)
assert np.all(np.array(means)-sds>0)
ax.fill_between(range(4),np.array(means)-sds,np.array(means)+sds,
                color=BLUE,alpha=.16,lw=0,zorder=1)
ax.plot(range(4), means, '-o', lw=.85, ms=4.1, color=BLUE,
        markerfacecolor='white',markeredgewidth=1.0,zorder=4)
ax.set(yscale='log', ylim=(1e-9, 1e-2), xlim=(-.4, 3.4),
       yticks=[1e-8, 1e-6, 1e-4, 1e-2], xticks=range(4),
       xticklabels=['$P_3$', '$P_5$', '$P_7$', '$P_{11}$'],
       ylabel='Test propagation NMSE', xlabel='Fixed basis')
clean(ax)
for j,(value,offset,alignment) in enumerate(zip(means,[(6,7),(-6,-10),(-6,-10),(-6,-12)],
                                              ['left','right','right','right'])):
    ax.annotate(mean_label(value,prefix=''),xy=(j,value),xytext=offset,textcoords='offset points',
                ha=alignment,va='bottom' if j==0 else 'top',fontsize=7.0,color=BLUE)
ax.xaxis.set_label_coords(.5, -.16)
write_csv('fixed_basis_control.csv', fixed_rows)

# b: all candidate records, with support colour and selection overlay separated.
ax_b = ax = fig.add_axes([.445, TOP_BOTTOM, .360, TOP_HEIGHT])
for good, col in [(False, GRAY), (True, TEAL)]:
    rr = [r for r in candidate_rows if r['cubic_only'] == good]
    ax.scatter([r['propagation_nmse'] for r in rr], [r['test_field_mse'] for r in rr],
               s=6, color=col, alpha=.32 if not good else .48, lw=0, zorder=2)
for f in failures:
    r = f['constant']
    xx = r['heldout_operator_propagation_nmse']
    # This is an identity connector, not a search/refinement trajectory.
    ax.plot([xx,xx], [min(z['field_post_mse'] for z in f['cubic_records']), r['field_post_mse']],
            ls='-', color='#7A9AAE', lw=.6, alpha=.7, zorder=1)
for key, kind in [('selected_alternative', 'alternative'), ('selected_native', 'native')]:
    for good in [False, True]:
        rr = [r for r in candidate_rows if r[key] and r['cubic_only'] == good]
        selected_marker(ax, [r['propagation_nmse'] for r in rr],
                        [r['test_field_mse'] for r in rr], kind, good, size=24)
ax.set(xscale='log', yscale='log', xlim=(1e-11, 1), ylim=(1e-17, 30),
       xticks=[1e-10,1e-6,1e-2], yticks=[1e-16,1e-12,1e-8,1e-4,1],
       xlabel='Validation propagation NMSE', ylabel='Test vector-field MSE')
clean(ax)
ax.xaxis.set_label_coords(.5, -.16)
ax.text(.98,.025,'647 records · 10 seeds',transform=ax.transAxes,ha='right',va='bottom',
        fontsize=6.2,color='#687982')
ax.annotate(r'Missing $x^3$ (2 seeds)', xy=(5.4e-10,.0665),
            xytext=(.235,.965), textcoords='axes fraction', va='top',
            fontsize=7.0, color=ORANGE,
            arrowprops={'arrowstyle':'-', 'color':ORANGE, 'lw':.6})
ax.text(2.1e-10, 2e-6, 'Shared operator', rotation=90, ha='center', va='center',
        fontsize=6.1, color='#728F9F')
# Two distinct encodings, grouped vertically outside the right of b.
legend_ax = fig.add_axes([.840, .605, .145, .275])
legend_ax.set(xlim=(0,1), ylim=(0,1))
legend_ax.set_axis_off()
for yy, label in [(.96,'Support colour'),(.42,'Selection overlay')]:
    legend_ax.text(0, yy, label, va='center', fontsize=7.0, color='#64727C')
for xx, yy, marker, colour, label in [
    (.06,.78,'o',TEAL,'Cubic-only'), (.06,.62,'o',GRAY,'Other'),
    (.06,.24,'D',BLUE,'Native SEEK'), (.06,.06,'x',ORANGE,'No equation\nconsistency'),
]:
    if marker == 'D':
        legend_ax.plot(xx, yy, marker=marker, ms=4.6, mfc='none', mec=colour,
                       mew=.9, ls='')
    else:
        legend_ax.plot(xx, yy, marker=marker, ms=3.7 if marker=='o' else 4.6,
                       color=colour, mew=.9, ls='')
    legend_ax.text(xx+.16, yy, label, va='center', fontsize=7.0)

# c, left: enumerate every run. Pool sizes are not the selected-space count.
fig.text(.245,.385,'One selected space per seed',fontsize=7.0,color='#64727C')
ax_c_left = ax = fig.add_axes([.245, LOWER_BOTTOM, .325, LOWER_HEIGHT])
column_widths = np.ones(len(terms))
column_edges = np.r_[0, np.cumsum(column_widths)]
column_centres = (column_edges[:-1] + column_edges[1:]) / 2
seed_rows = []
for row, run in enumerate(sorted(chosen, key=lambda z:z['seed'])):
    seed = run['seed']
    call = pools[seed]
    assert len({tuple(r['term_names']) for r in call['candidates']}) == call['observable_space_count']
    dictionary = run['initial']['term_names']
    for col, term in enumerate(terms):
        face = TEAL if term == 'x1*x1*x1' else AUX if term in dictionary else 'white'
        ax.add_patch(Rectangle((column_edges[col]+.025,row-.46),.95,.92,
                              facecolor=face,edgecolor='#E4E9ED' if term not in dictionary else 'white',
                              linewidth=.4))
    yy = LOWER_BOTTOM + LOWER_HEIGHT * (1-(row+.5)/10)
    fig.text(.060, yy, str(seed), ha='center', va='center', fontsize=7.0)
    fig.text(.150, yy, str(call['observable_space_count']), ha='center', va='center', fontsize=7.0)
    seed_rows.append(dict(seed=seed, initial_candidate_records=len(call['candidates']),
                          initial_observable_spaces=call['observable_space_count'],
                          selected_observable_count=len(dictionary),
                          selected_functions=';'.join(dictionary),
                          selected_error=run['selected_error'], refined_error=run['refined_error']))
fig.text(.060,.348,'Seed',ha='center',va='center',fontsize=7.0)
fig.text(.150,.348,'Pool\nspaces',ha='center',va='center',fontsize=7.0,linespacing=1.2)
ax.set(xlim=(0,column_edges[-1]),ylim=(9.5,-.5),xticks=column_centres,xticklabels=term_labels,yticks=[])
ax.tick_params(axis='x', labeltop=True, labelbottom=False, top=False,bottom=False,pad=4,labelsize=7.2)
# The long final heading extends into the gutter without changing its cell width.
last_heading = ax.get_xticklabels()[-1]
last_heading.set_horizontalalignment('left')
last_heading.set_fontsize(7.0)
last_heading.set_transform(last_heading.get_transform() + ScaledTranslation(
    -.350 * fig.get_figwidth() * .325 / len(terms), 0, fig.dpi_scale_trans))
for spine in ax.spines.values():
    spine.set_visible(False)
write_csv('native_selection_by_seed.csv', seed_rows)

# c, right: y is a quantitative error, x is the explicitly named stage.
ax_c_right = ax = fig.add_axes([.740,LOWER_BOTTOM,.225,LOWER_HEIGHT])
stage_sds=[]
for j,(key,col,mu) in enumerate([('selected_error',BLUE,selected_mean),
                                ('refined_error',TEAL,refined_mean)]):
    errors=np.array([r[key] for r in sorted(chosen,key=lambda z:z['seed'])])
    sd=float(np.std(errors,ddof=1))
    stage_sds.append(sd)
    assert mu-sd>0
    if sd>0:
        ax.add_patch(Rectangle((j-.24,mu-sd),.48,2*sd,facecolor=col,
                               edgecolor='none',alpha=.20,zorder=1))
        ax.hlines([mu-sd,mu+sd],j-.24,j+.24,color=col,alpha=.45,lw=.45,zorder=2)
    else:
        # A zero-SD band collapses to a line; never invent visual variability.
        ax.hlines(mu,j-.24,j+.24,color=col,alpha=.55,lw=.6,zorder=2)
    ax.scatter(j+np.linspace(-.10,.10,10),errors,s=8.5,color=col,alpha=.50,
               edgecolor='white',lw=.25,zorder=3)
    ax.scatter([j],[mu],s=12,facecolor='white',edgecolor=col,lw=.95,zorder=4)
ax.annotate(mean_label(selected_mean),xy=(0,selected_mean),xytext=(1.48,selected_mean),
            textcoords='data',ha='right',va='center',fontsize=7.0,color=BLUE)
ax.annotate(mean_label(refined_mean),xy=(1,refined_mean),xytext=(.70,refined_mean),
            textcoords='data',ha='right',va='center',fontsize=7.0,color=TEAL)
ax.set(yscale='log',ylim=(1e-10,1e-2),xlim=(-.55,1.55),
       yticks=[1e-9,1e-6,1e-3],xticks=[0,1],xticklabels=['Selected','Refined'],
       ylabel='Coefficient error\n'+r'$|\widehat c_3+1|$')
clean(ax)
ax.tick_params(axis='x',labelsize=7.0)
ax.yaxis.label.set_fontsize(7.3)
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
cell_widths = [p.get_window_extent(renderer).width for p in ax_c_left.patches]
assert len(cell_widths) == 70 and np.ptp(cell_widths) < 1e-8
assert not any(line.get_visible() for axes in [ax_a,ax_b,ax_c_right]
               for line in axes.get_xgridlines()+axes.get_ygridlines())
(ROOT/'layout_audit.json').write_text(json.dumps(dict(
    equal_width_cells=len(cell_widths), cell_width_pt=cell_widths[0]/fig.dpi*72,
    maximum_cell_width_difference_pt=float(np.ptp(cell_widths)/fig.dpi*72),
    top_axes_bottoms=[ax_a.get_position().y0,ax_b.get_position().y0],
    lower_axes_bottoms=[ax_c_left.get_position().y0,ax_c_right.get_position().y0],
    legend_groups=2, legend_alignment='outside panel b on the right',
    axis_grids_visible=False,summary_statistic='arithmetic mean across ten seeds',
    uncertainty='plus/minus one sample standard deviation, computed before log scaling',
    c_stage_connecting_line=False,c_separate_sd_bands=True,c_refined_sd=stage_sds[1],
    a_grey_annotation_removed=True),indent=2)+'\n')
stage_label = ax_c_right.get_xticklabels()[0].get_window_extent(renderer)
legend_y = fig.transFigure.inverted().transform((0,(stage_label.y0+stage_label.y1)/2))[1]
fig.legend(handles=[Rectangle((0,0),1,1,fc=AUX,ec='none'),
                    Rectangle((0,0),1,1,fc=TEAL,ec='none'),
                    Rectangle((0,0),1,1,fc='white',ec='#CBD4DA',lw=.5)],
           labels=[r'Auxiliary ($c_j=0$)',r'Active ($c_j\neq0$)','Absent'],
           loc='center',bbox_to_anchor=(.4075,legend_y),frameon=False,ncol=3,
           fontsize=7.0,handlelength=1.0,columnspacing=1.25,borderaxespad=0)
assert ax_a.get_position().y0 == ax_b.get_position().y0
assert ax_c_left.get_position().y0 == ax_c_right.get_position().y0
save(fig,'figure02_mechanism_tests')
statistics_rows.extend([
    dict(panel='c',group='selected',seeds=10,arithmetic_mean=selected_mean,median=selected_median,sample_sd=stage_sds[0]),
    dict(panel='c',group='refined',seeds=10,arithmetic_mean=refined_mean,median=refined_median,sample_sd=stage_sds[1])])
write_csv('summary_statistics.csv',statistics_rows)
# Independently exported legacy summaries must agree with the current plot.
legacy_fixed = {r['method']: r for r in csv.DictReader((DATA/'fixed_basis_propagation.csv').open())}
for r in statistics_rows:
    if r['panel'] == 'a':
        np.testing.assert_allclose(r['arithmetic_mean'], float(legacy_fixed[r['group']]['propagation_nmse_mean']), rtol=1e-12)
        np.testing.assert_allclose(r['sample_sd'], float(legacy_fixed[r['group']]['propagation_nmse_sample_sd']), rtol=1e-12)
legacy_stages = list(csv.DictReader((DATA/'native_stage_recovery.csv').open()))
for r, expected in zip(legacy_stages, statistics_rows[-2:]):
    np.testing.assert_allclose(float(r['cubic_relative_error_mean']), expected['arithmetic_mean'], rtol=1e-12)
    np.testing.assert_allclose(float(r['cubic_relative_error_sample_sd']), expected['sample_sd'], rtol=1e-12)


provenance = dict(
    no_training=True,
    panel_a='Fixed P3/P5/P7/P11 spaces, ten seeds per space',
    panel_b='All 647 candidate records from the first selection pools of ten native SEEK runs',
    panel_c_left='One row per seed: first-pool space count and the one initially selected function set',
    panel_c_right='x = stage (selected/refined); y = absolute cubic coefficient error, equal to relative error because c3_truth=-1',
    initial_space_counts=[r['initial_observable_spaces'] for r in seed_rows],
    initial_candidate_counts=[r['initial_candidate_records'] for r in seed_rows],
    distinct_selected_function_sets=3,
    selected_function_set_frequency=[dict(terms=list(d),seeds=[r['seed'] for r in runs]) for d,runs in groups],
    candidate_records=647,
    structure_counts=dict(Counter('cubic_only' if r['cubic_only'] else 'other' for r in candidate_rows)),
    native_correct_support_count=10,alternative_correct_support_count=8,
    selected_coefficient_error_median=selected_median,
    refined_coefficient_error_median=refined_median,
    displayed_statistic='arithmetic mean across ten seeds',
    fixed_basis_mean_propagation_nmse=means,
    selected_coefficient_error_mean=selected_mean,
    refined_coefficient_error_mean=refined_mean,
    final_coincident_record_count=10,
    selection_overlay_coordinates_verified=True,
    shared_operator_identity_verified=True,
    zero_auxiliary_coefficients_verified=True,
    solid_connector_meaning='Each linked pair shares the same fitted operator within seed 2 or 3; not an optimization or refinement trajectory',
    selection_scope='Offline paired re-selection on native pools; alternative discovery/refinement was not run',
    test_metric_role='Post-hoc evaluation only; not E_int or a selection objective',
    source_sha256={'results/' + p.relative_to(SOURCE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [FIXED,NATIVE]},
)
(ROOT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(provenance,indent=2))
