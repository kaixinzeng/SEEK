"""Redraw the main plate from audited records; no fitting or new timing."""
from pathlib import Path
import csv, hashlib, json, math, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullFormatter, MaxNLocator

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input-dir',type=Path,required=True)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
BASE=args.input_dir.resolve()
DOC=BASE
strict_paper=(BASE/'publication_lock.json').exists()
OUT=args.output_dir.resolve()
OUT.mkdir(parents=True,exist_ok=True)
OUT.mkdir(exist_ok=True)
for folder in ['Main', 'tables', 'previews']:
    (OUT/folder).mkdir(exist_ok=True)
METHODS = ['SEEK','PSE','WSINDy','SINDy','PySR','EQL']
COLORS = dict(zip(METHODS,['#50AAD8','#D06569','#C9A1CB','#D8A0A7','#F4B36B','#4AB4B2']))
CASES = [('case9',3,.1),('case14',5,.05),('case57',7,.05),('case39',10,.1)]
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
source = DOC/'tables/all_480runs_resource_aligned_memory_audited.csv'
rows=read(source)
phase=read(DOC/'tables/G4_test0_fixed_representatives_2406samples.csv')
bubbles=read(DOC/'tables/main_residual_VAR_bubble_summaries.csv')
memory_source=BASE/'tables/verified_per_run_records.csv'
memory=read(memory_source)
assert len(rows)==480 and len(memory)==80 and len(phase)==2406
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.labelsize':10.5,
    'xtick.labelsize':11,'ytick.labelsize':11,'axes.titlesize':12,'mathtext.fontset':'stix',
    'axes.grid':False,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,
    'pdf.fonttype':42,'svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white'})

def group(regime,case,method):
    a=sorted([r for r in rows if r['regime']==regime and r['case']==case and r['display_method']==method],key=lambda r:int(r['seed']))
    assert len(a)==10 and [int(r['seed']) for r in a]==list(range(42,52))
    return a
def marker(ax,label):
    return ax.text(-.18,1.075,label,transform=ax.transAxes,fontsize=14,fontweight='bold',ha='left',va='bottom',clip_on=False)
def clean(ax):
    ax.grid(False,which='both');ax.tick_params(direction='out',length=3.5,width=.85)
def export(fig,name):
    fig.canvas.draw()
    assert all(not l.get_visible() for ax in fig.axes for l in ax.get_xgridlines()+ax.get_ygridlines())
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/'Main'/(name+'.'+ext),dpi=600,facecolor='white')
    fig.savefig(OUT/'previews'/(name+'.png'),dpi=135,facecolor='white')

count_labels=[];box_axes=[];box_ranges=[];time_summary=[];memory_summary=[]
def box(ax,regime,case,n,Ts):
    finite=[]
    for i,m in enumerate(METHODS):
        a=np.array([float(r['MSE']) for r in group(regime,case,m)])
        v=a[np.isfinite(a)]
        assert all(v>0)
        finite.extend(v)
        if len(v):
            ax.boxplot([v],positions=[i],widths=.52,manage_ticks=False,patch_artist=True,showfliers=False,
                boxprops=dict(facecolor=COLORS[m],edgecolor='#666666',alpha=.65,lw=.8),
                medianprops=dict(color='#303030',lw=1.1),whiskerprops=dict(color='#666666',lw=.8),capprops=dict(color='#666666',lw=.8))
            ax.scatter(i+np.linspace(-.12,.12,len(v)),v,s=22,color=COLORS[m],edgecolor='#666666',lw=.3,alpha=.85,zorder=4)
        if len(v)<10:
            count_labels.append(ax.text(i,1.018,f'{len(v)}/10',transform=ax.get_xaxis_transform(),color=COLORS[m],ha='center',va='bottom',fontsize=11))
    local_ylim=(min(finite)/4,max(finite)*8)
    ax.set_yscale('log');ax.set_ylim(local_ylim);ax.set_xlim(-.58,5.58)
    ax.set_xticks(range(6),METHODS,rotation=43,ha='right',fontsize=9.5)
    ax.set_title(r'$T_s$'+f' = {Ts:g} s',fontsize=11.5,pad=25)
    ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5))
    ax.yaxis.set_minor_formatter(NullFormatter())
    box_ranges.append(dict(regime=regime,case=case,Ts_s=Ts,y_limits=list(local_ylim),
        finite_points=len(finite),minimum_finite_MSE=min(finite),maximum_finite_MSE=max(finite)))
    clean(ax);box_axes.append(ax)

def bubble(ax):
    a=[r for r in bubbles if r['case']=='case39']
    allvar=[float(r['VAR']) for r in bubbles]
    for r in a:
        m=r['method'];radius=.65*(5+19*max(0.,(np.log10(float(r['VAR']))-np.log10(2.981536961837204e-7))/(np.log10(0.012341577609800897)-np.log10(2.981536961837204e-7))))
        hollow=r['hollow']=='True'
        ax.scatter(float(r['time']),float(r['MSE']),s=(2*radius*9/16.8)**2,facecolors='none' if hollow else COLORS[m],edgecolors=COLORS[m],lw=1.2,alpha=1 if hollow else .7,zorder=4)
        if hollow:
            ax.text(.98,.55,f"{r['finite_runs']}/10\nfinite",transform=ax.transAxes,ha='right',va='center',color=COLORS[m],fontsize=11.5)
    ax.set_xscale('log');ax.set_yscale('log')
    ax.set_xlim(min(float(r['time']) for r in a)/2.4,max(float(r['time']) for r in a)*2.8)
    ax.set_ylim(min(float(r['MSE']) for r in a)/4,max(float(r['MSE']) for r in a)*8)
    ax.set_xlabel('Time (s)');ax.set_ylabel('MSE')
    ax.xaxis.set_major_locator(LogLocator(base=10,numticks=4));ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5));clean(ax)
    assert not any('Nonfinite' in t.get_text() for t in ax.texts)

def phase_residual(fig,cell):
    sub=cell.subgridspec(2,1,height_ratios=[1.7,1],hspace=.72)
    upper=fig.add_subplot(sub[0,0]);lower=fig.add_subplot(sub[1,0])
    ordered={m:sorted([r for r in phase if r['method']==m],key=lambda r:float(r['t_s'])) for m in METHODS}
    q=ordered['SEEK'];t=np.array([float(r['t_s']) for r in q])
    ref=np.array([[float(r['reference_delta4_rad']),float(r['reference_v4_rad_s'])] for r in q])
    upper.plot(ref[:,0],ref[:,1],color='#171717',lw=1.25,zorder=3)
    upper.scatter(ref[::20,0],ref[::20,1],s=13,color='#171717',lw=0,zorder=6)
    points=[ref];errors=[]
    for m in METHODS[1:]+METHODS[:1]:
        g=ordered[m];v=np.array([[float(r['predicted_delta4_rad']),float(r['predicted_v4_rad_s'])] for r in g]);e=v[:,1]-ref[:,1]
        np.testing.assert_allclose(e,[float(r['v4_residual_rad_s']) for r in g],rtol=0,atol=0)
        points.append(v);errors.append(e)
        upper.plot(v[:,0],v[:,1],color=COLORS[m],ls='--',lw=1.35,marker='o',markevery=(10,65),ms=3.0,mfc='white',mew=.8,zorder=5 if m=='SEEK' else 4)
        lower.plot(t,e,color=COLORS[m],ls='--',lw=1.45 if m=='SEEK' else 1.2,zorder=5 if m=='SEEK' else 3)
    v=np.concatenate(points);span=np.ptp(v,axis=0)
    upper.set_xlim(v[:,0].min()-.075*span[0],v[:,0].max()+.075*span[0]);upper.set_ylim(v[:,1].min()-.075*span[1],v[:,1].max()+.075*span[1])
    upper.set_xlabel(r'$\delta_4$',labelpad=1);upper.set_ylabel(r'$v_4$',labelpad=2)
    limit=max(np.max(np.abs(e)) for e in errors)*1.08
    lower.set_ylim(-limit,limit);lower.set_xlim(t[0],t[-1]);lower.set_xlabel(r'$t$',labelpad=1);lower.set_ylabel(r'$e_{v,4}$',labelpad=2)
    upper.set_xticks([.24,.30]);lower.set_xticks([0,.8,1.6]);upper.set_yticks([-.2,0,.2]);lower.set_yticks([-.2,0,.2])
    for ax in [upper,lower]:
        ax.tick_params(labelsize=11.5,pad=2)
        ax.xaxis.label.set_fontsize(13.5);ax.yaxis.label.set_fontsize(13.5)
        clean(ax)
    return upper,lower

def time_plot(ax,record=False):
    for m in METHODS:
        values=[]
        for case,n,Ts in CASES:
            v=[float(r['train_seconds']) for r in group('mixed',case,m)]
            q1,med,q3=np.quantile(v,[.25,.5,.75]);values.append((q1,med,q3))
            if record:time_summary.append(dict(case=case,machines=n,Ts_s=Ts,method=m,n=10,time_Q1_s=q1,time_median_s=med,time_Q3_s=q3))
        low,med,high=np.array(values).T;x=np.array([3,5,7,10])
        ax.fill_between(x,low,high,color=COLORS[m],alpha=.19,lw=0,zorder=1)
        ax.plot(x,med,'o-',color=COLORS[m],lw=1.65,ms=4.2,mfc='white',mew=1.05,zorder=4 if m=='SEEK' else 3)
    ax.set_yscale('log')
    ax.set_ylim((4,26000) if strict_paper else (min(float(r['train_seconds']) for r in rows)/2,max(float(r['train_seconds']) for r in rows)*2))
    ax.set_xlim(2.6,10.4);ax.set_xticks([3,5,7,10])
    ax.set_xlabel('Number of\nmachines',labelpad=4,fontsize=10.5);ax.set_ylabel('Time (s)')
    ax.set_yticks([10,100,1000,10000]);ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10));ax.yaxis.set_minor_formatter(NullFormatter());clean(ax)

def memory_plot(ax,record=False):
    for i,(case,n,Ts) in enumerate(CASES):
        for regime,offset,color in [('dt001',-.19,'#67B9DE'),('mixed',.19,'#226D9C')]:
            g=sorted([r for r in memory if r['case']==case and r['protocol']==regime],key=lambda r:int(r['seed']))
            assert len(g)==10
            if strict_paper:assert len(g)==10
            v=np.array([float(r['CLI_tree_peak_GB']) for r in g]);q1,med,q3=np.quantile(v,[.25,.5,.75]);x=i+offset
            ax.bar(x,med,width=.33,color=color,edgecolor='white',lw=.5,zorder=2)
            ax.scatter(x+np.linspace(-.09,.09,10),v,s=20,facecolors='white',edgecolors='#65818E',lw=.8,zorder=3)
            ax.errorbar(x,med,yerr=[[med-q1],[q3-med]],fmt='none',color='#334C5C',capsize=2.5,elinewidth=1.1,zorder=4)
            ax.annotate(f'{med:.2f}',(x,max(v.max(),q3)+.15),xytext=(0,2),textcoords='offset points',ha='center',va='bottom',rotation=90,fontsize=8,color='black')
            if record:memory_summary.append(dict(case=case,machines=n,Ts_s=.01 if regime=='dt001' else Ts,protocol=regime,n=10,tree_RSS_Q1_GB=q1,tree_RSS_median_GB=med,tree_RSS_Q3_GB=q3))
    ax.set_xticks(range(4),[3,5,7,10]);ax.set_xlim(-.6,3.6)
    ax.set_ylim(0,14 if strict_paper else max(float(r['CLI_tree_peak_GB']) for r in memory)*1.35+1)
    if strict_paper:ax.set_yticks([0,4,8,12])
    ax.set_xlabel('Number of\nmachines',labelpad=4,fontsize=10.5);ax.set_ylabel('Memory (GB)')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#67B9DE',label=r'$T_s=0.01$ s'),Patch(color='#226D9C',label=r'Larger $T_s$')],frameon=False,loc='upper left',fontsize=10.8,handlelength=1,handletextpad=.6,borderaxespad=.25,labelspacing=.45)
    clean(ax)

fig=plt.figure(figsize=(9,10.2))
grid=fig.add_gridspec(3,4,left=.090,right=.985,bottom=.082,top=.86,wspace=.35,hspace=.65,height_ratios=[1.10,1.10,1.10])
handles=[Line2D([],[],color=COLORS[m],lw=2.6,label=m) for m in ['PSE','WSINDy','SINDy','PySR','EQL','SEEK']]+[Line2D([],[],color='#171717',lw=1.7,label='Reference')]
fig.legend(handles=handles,ncol=7,loc='upper center',bbox_to_anchor=(.525,.994),frameon=False,fontsize=12,columnspacing=1.15,handlelength=1.4,handletextpad=.45)
for ri,regime in enumerate(['dt001','mixed']):
    for ci,(case,n,Ts) in enumerate(CASES):
        ax=fig.add_subplot(grid[ri,ci]);box(ax,regime,case,n,.01 if ri==0 else Ts)
        if ci==0:ax.set_ylabel('MSE',fontsize=10.5);marker(ax,'ab'[ri])
        else:ax.tick_params(axis='y',labelleft=True)
        if ri==0:
            pos=ax.get_position();fig.text((pos.x0+pos.x1)/2-(.012 if ci==3 else 0),.937,f'{n}-machine system',ha='center',fontsize=11.5)
ax=fig.add_subplot(grid[2,0]);bubble(ax);marker(ax,'c')
upper,lower=phase_residual(fig,grid[2,1]);marker(upper,'d')
for phase_ax in [upper,lower]:
    pos=phase_ax.get_position()
    phase_ax.set_position([pos.x0+.014,pos.y0,pos.width-.006,pos.height])
ax=fig.add_subplot(grid[2,2]);time_plot(ax,True);marker(ax,'e')
pos=ax.get_position();ax.set_position([pos.x0+.008,pos.y0,pos.width-.008,pos.height])
ax=fig.add_subplot(grid[2,3]);memory_plot(ax,True);marker(ax,'f')
if strict_paper:assert [t.get_text() for t in count_labels]==['7/10','3/10','8/10','8/10','5/10']
# Result-batch provenance is supplied in the caption and paper_inputs/result_provenance.csv.
export(fig,'Figure5_axis_titles_refined_20261030')
renderer=fig.canvas.get_renderer()
memory_ax=fig.axes[-1]
value_labels=[t for t in memory_ax.texts if t.get_text().replace('.','',1).isdigit()]
assert len(value_labels)==8
assert all(t.get_rotation()==90 and t.get_color()=='black' for t in value_labels)
assert all(memory_ax.bbox.contains(*t.get_window_extent(renderer).get_points()[0]) and memory_ax.bbox.contains(*t.get_window_extent(renderer).get_points()[1]) for t in value_labels)
assert fig.axes[-2].get_yscale()=='log'

audit=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),memory_source_sha256=hashlib.sha256(memory_source.read_bytes()).hexdigest(),
    plotted_MSE_runs=480,coarse_time_records=240,process_tree_memory_records=80,main_figsize_inches=list(fig.get_size_inches()),
    panel_ab_independent_y_ranges=box_ranges,panel_ab_y_title='MSE once at the left of each row',
    panel_ab_y_ticks='independent labelled logarithmic ticks on all eight panels',
    finite_count_labels=[t.get_text() for t in count_labels],MSE_box_axes_area_sq_inches=[float(ax.get_position().width*fig.get_figwidth()*ax.get_position().height*fig.get_figheight()) for ax in box_axes],
    phase_original_coordinates=True,phase_samples_per_method=401,phase_fixed_representatives_unchanged=True,
    panel_e_y_scale='log10, explicit powers of ten',panel_f_value_rotation_degrees=90,panel_f_value_color='black',panel_f_value_placement='centered above each bar and its observed points',memory_scope='sampled sum of parent and descendant RSS over each entire original CLI; 1 s nominal interval',
    memory_is_per_fit_not_concurrent_job_total=True,memory_unit='GB=10^9 bytes',time_original_batch_not_observer_batch=False,runtime_policy='new SEEK own-fit runtime; archived baseline own-fit runtime; separate batches',
    c_nonfinite_banner_removed=True,c_conditional_subset_label_retained=True,c_extra_diamond_removed=True,
    no_training=True,no_new_MSE_in_renderer=True,no_new_timing_in_renderer=True,result_batches='80 native SEEK reruns +400 historical baseline records',all_gridlines_hidden=True,manuscript_width_mm=166,effective_tick_pt=11*(166/25.4/9),effective_axis_label_pt=10.5*(166/25.4/9),caption_target_pt=10,variance_radius_uniform_scale=9/16.8)
plt.close(fig)
for name,plot in []:
    fig,ax=plt.subplots(figsize=(6.2,5.1));fig.subplots_adjust(left=.16,right=.98,bottom=.18,top=.93);plot(ax)
    if name.startswith('Panel_e'):fig.legend(handles=handles[:-1],ncol=3,loc='upper center',frameon=False,fontsize=10.5);fig.subplots_adjust(top=.78)
    export(fig,name);plt.close(fig)
def write(path,records):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)
write(OUT/'tables/panel_e_training_time_summary.csv',time_summary)
write(OUT/'tables/panel_f_process_tree_memory_summary.csv',memory_summary)
for p in [source,DOC/'tables/G4_test0_fixed_representatives_2406samples.csv',DOC/'tables/main_residual_VAR_bubble_summaries.csv',memory_source]:
    target=OUT/'tables'/p.name
    if p.resolve()!=target.resolve():shutil.copy2(p,target)
audit.update(typography_revision='2026-10-30 axis-title refinement',global_axis_label_pt=10.5,global_tick_pt=11,method_legend_pt=12,
    panel_ab_MSE_label_pt=10.5,panel_ab_method_names_pt=9.5,
    panel_d_axis_label_pt=13.5,panel_d_tick_pt=11.5,panel_ef_x_label_pt=10.5,panel_ef_x_label='Number of machines',
    panel_f_value_pt=8,panel_f_legend_pt=10.8,input_data_not_modified_by_renderer=True,
    panel_c_geometry_and_bubble_styling_preserved=True,
    bottom_row_spacing_revision='d shifted right by 0.014 figure width and narrowed by 0.006; e shifted right and narrowed by 0.008')
audit.update(reference='Figure 4 screenshot: relative hierarchy against caption; not an absolute font-size measurement',
    panel_c_axis_label_pt=10.5,panel_ef_y_label_pt=10.5,
    panel_d_effective_label_pt=13.5*(166/25.4/9),
    panel_ef_effective_x_title_pt=10.5*(166/25.4/9),
    caption_and_ticks_and_method_names_unchanged=True,
    layout_and_coordinate_ranges_unchanged=True,
    bubble_positions_and_sizes_unchanged=True,
    native_figure_dimensions_unchanged=True)
(OUT/'figure_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
