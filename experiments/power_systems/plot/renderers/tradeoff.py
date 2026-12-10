"""Plot audited existing benchmark records; no fitting, new timing or rollouts."""
from pathlib import Path
import csv, hashlib, json, math, statistics, shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SI=ROOT/'highdim_SI_author_complete_20261028'
METHODS=['HANDI','PSE','WSINDy','SINDy','PySR','EQL']
DISPLAY=dict(zip(METHODS,['SEEK','PSE','WSINDy','SINDy','PySR','EQL']))
COLORS=dict(zip(METHODS,['#50AAD8','#D06569','#C9A1CB','#D8A0A7','#F4B36B','#4AB4B2']))
CASES=[('case9',3,.10),('case14',5,.05),('case57',7,.05),('case39',10,.10)]
# Frozen calibration from the main Figure 5c renderer (24 larger-period summaries).
MAIN_VAR_MIN=2.981536961837204e-7
MAIN_VAR_MAX=0.012341577609800897
MAIN_WIDTH_IN=9.0
def main_radius_pt(v):
    t=max(0.,math.log(v/MAIN_VAR_MIN)/math.log(MAIN_VAR_MAX/MAIN_VAR_MIN))
    return .65*(9/16.8)*(5+19*t)

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def med(rows,key):return statistics.median(float(r[key]) for r in rows)

def load():
    rows=read(HERE/'inputs/all_480runs_resource_aligned_memory_audited.csv')
    coarse=read(HERE/'inputs/residual_variance_240runs.csv')
    fine=read(HERE/'fine_240_residual_moments.csv')
    assert len(rows)==480 and len(coarse)==len(fine)==240
    moments={('mixed',r['case'],r['Method'],int(r['seed'])):r for r in coarse}
    for r in fine:
        assert r['matched']=='True' and r['residual_variance'] not in ('','None')
        moments['dt001',r['case'],r['Method'],int(r['seed'])]=r
    assert len(moments)==480
    summaries=[];joined=[]
    for regime in ['dt001','mixed']:
        for case,n,dt in CASES:
            for method in METHODS:
                group=[r.copy() for r in rows if (r['regime'],r['case'],r['Method'])==(regime,case,method)]
                assert len(group)==10 and sorted(int(r['seed']) for r in group)==list(range(42,52))
                for r in group:
                    v=moments[regime,case,method,int(r['seed'])]
                    a,b=float(r['MSE']),float(v['MSE'])
                    assert (math.isinf(a) and math.isinf(b)) or math.isclose(a,b,rel_tol=8e-8,abs_tol=1e-20)
                    if regime=='dt001':
                        assert math.isclose(float(v['MSE_recomputed']),a,rel_tol=5e-8,abs_tol=1e-20)
                    r['residual_variance']=v['residual_variance']
                finite=[r for r in group if math.isfinite(float(r['MSE']))]
                overall=med(group,'MSE');hollow=not math.isfinite(overall)
                subset=finite if hollow else group
                var=med(subset,'residual_variance')
                assert math.isfinite(var) and var>0
                summaries.append(dict(regime=regime,case=case,machines=n,Ts_s=.01 if regime=='dt001' else dt,
                    method=DISPLAY[method],runs=10,finite_runs=len(finite),hollow=hollow,MSE_median_all10=overall,
                    runtime_median_all10_s=med(group,'train_seconds'),displayed_MSE=med(subset,'MSE'),
                    displayed_runtime_s=med(subset,'train_seconds'),displayed_residual_variance=var,
                    summary_population='finite_MSE_subset' if hollow else 'all_10_runs'))
                joined.extend(group)
    assert len(summaries)==48
    paths=[HERE/'inputs/all_480runs_resource_aligned_memory_audited.csv',HERE/'inputs/residual_variance_240runs.csv',HERE/'fine_240_residual_moments.csv']
    return summaries,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def draw(summaries,hybrid=True):
    # Match the main figure's physical axes, local limits, typography and markers.
    # Fixed 9-inch export width is essential: a tight crop would break the match.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'mathtext.fontset':'stix',
        'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,
        'axes.titlesize':12,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.85,
        'axes.grid':False,'pdf.fonttype':42,'svg.fonttype':'none',
        'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})
    fig=plt.figure(figsize=(9,6.7))
    main_grid_width=.985-.090
    main_axes_width=main_grid_width/(4+3*.35)
    main_axes_height_in=(.86-.082)/(3+2*.65)*10.2
    axes=np.empty((2,4),dtype=object)
    for row,bottom_in in enumerate([3.65,.65]):
        for col in range(4):
            axes[row,col]=fig.add_axes([.09+col*main_axes_width*1.35,
                bottom_in/6.7,main_axes_width,main_axes_height_in/6.7])
    lo=min(float(s['displayed_residual_variance']) for s in summaries)
    hi=max(float(s['displayed_residual_variance']) for s in summaries)
    assert 0<lo<hi
    radius=main_radius_pt
    panel_values=[];bubble_artists=[];panel_geometry=[]
    for col,(case,n,dt) in enumerate(CASES):
        pos=axes[0,col].get_position()
        fig.text((pos.x0+pos.x1)/2,6.10/6.7,f'{n}-machine system',ha='center',va='center',fontsize=11.5)
        for row,regime in enumerate(['dt001','mixed']):
            ax=axes[row,col];group=[s for s in summaries if s['regime']==regime and s['case']==case]
            assert len(group)==6
            xlim=(min(s['displayed_runtime_s'] for s in group)/2.4,
                max(s['displayed_runtime_s'] for s in group)*2.8)
            ylim=(min(s['displayed_MSE'] for s in group)/4,
                max(s['displayed_MSE'] for s in group)*8)
            ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(*xlim);ax.set_ylim(*ylim)
            ax.set_title(r'$T_s$'+f' = {.01 if row==0 else dt:g} s',fontsize=11.5,pad=25)
            ax.set_xlabel('Time (s)')
            if col==0:ax.set_ylabel('MSE')
            ax.tick_params(direction='out',length=3.5,width=.85)
            ax.xaxis.set_major_locator(LogLocator(base=10,numticks=4))
            ax.yaxis.set_major_locator(LogLocator(base=10,numticks=5));ax.yaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            panel_geometry.append(dict(panel=f'{row+1}{col+1}',case=case,
                x_limits=xlim,y_limits=ylim,axes_bounds_figure=list(ax.get_position().bounds),
                axes_size_inches=[main_axes_width*9,main_axes_height_in]))
            incomplete=[]
            for method,s in zip(METHODS,group):
                assert DISPLAY[method]==s['method']
                x,y=s['displayed_runtime_s'],s['displayed_MSE'];color=COLORS[method]
                area=(2*radius(float(s['displayed_residual_variance'])))**2
                artist=ax.scatter(x,y,s=area,facecolors='none' if s['hollow'] else color,edgecolors=color,
                    linewidths=1.2,alpha=1. if s['hollow'] else .7,zorder=4)
                bubble_artists.append(artist)
                if s['finite_runs']<10 and not (case=='case39' and row==1):
                    incomplete.append((s['finite_runs'],color))
                if s['hollow']:
                    if case=='case39' and row==1:
                        ax.text(.98,.55,f"{s['finite_runs']}/10\nfinite",transform=ax.transAxes,
                            ha='right',va='center',color=color,fontsize=11.5)
                    ax.scatter(x,.985,s=24,marker='D',facecolors='none',edgecolors=color,
                        transform=ax.get_xaxis_transform(),clip_on=False,linewidths=.95)
                panel_values.append(dict(panel=f'{row+1}{col+1}',case=case,method=s['method'],x=x,y=y,
                    residual_variance=float(s['displayed_residual_variance']),main_native_radius_pt=radius(float(s['displayed_residual_variance'])),
                    below_main_calibration_min=float(s['displayed_residual_variance'])<MAIN_VAR_MIN,area=area))
            for x,(count,color) in zip(np.linspace(.36,.66,len(incomplete)) if len(incomplete)>1 else [.5],incomplete):
                ax.text(x,1.025,f'{count}/10',transform=ax.transAxes,ha='center',va='bottom',color=color,fontsize=11)
            ax.grid(False,which='both')
    for row,label in enumerate(['a','b']):
        pos=axes[row,0].get_position()
        axes[row,0].text(-.18,1.075,label,transform=axes[row,0].transAxes,
            fontweight='bold',fontsize=14,ha='left',va='bottom',clip_on=False)
    order=['PSE','WSINDy','SINDy','PySR','EQL','HANDI']
    handles=[Line2D([],[],marker='o',linestyle='none',color=COLORS[m],label=DISPLAY[m],markersize=6) for m in order]
    fig.legend(handles=handles,ncol=6,loc='upper center',bbox_to_anchor=(.535,.998),frameon=False,
        fontsize=12,columnspacing=1.15,handletextpad=.25,handlelength=.8)
    stem='MSE_runtime_2x4_shared_VAR_paperstyle'
    fig.canvas.draw()
    width_ratio=fig.get_figwidth()/MAIN_WIDTH_IN
    for artist,value in zip(bubble_artists,panel_values):
        value['area']*=width_ratio**2
        value['SI_native_radius_pt']=value['main_native_radius_pt']*width_ratio
        value['radius_at_166mm_mm']=value['main_native_radius_pt']*166/(72*MAIN_WIDTH_IN)
        artist.set_sizes([value['area']]);artist.set_linewidths([1.2*width_ratio])
    assert not any(l.get_visible() for ax in axes.flat for l in ax.get_xgridlines()+ax.get_ygridlines())
    assert all(not a.get_rasterized() for ax in axes.flat for a in ax.collections)
    for ext in ['pdf','svg','png']:fig.savefig(HERE/f'{stem}.{ext}',dpi=400)
    fig.savefig(HERE/f'{stem}_preview.png',dpi=150)
    plt.close(fig)
    write(HERE/f'{stem}_coordinates.csv',panel_values)
    return dict(stem=stem,panel_geometry=panel_geometry,shared_axes_all_panels=False,
        axes_limit_rule='Per panel: x=(min time/2.4,max time*2.8), y=(min MSE/4,max MSE*8); identical to main Figure 5c',panels=8,
        residual_variance_used='all eight panels',fine_row_variance_not_available=False,
        vector_formats=['pdf','svg'],circle_size_formula='r_main_pt=.65*(9/16.8)*(5+19*max(0,log(VAR/Vmin)/log(Vmax/Vmin))); r_SI_pt=r_main_pt*(SI_PDF_width_in/9)',
        calibration_VAR_min=MAIN_VAR_MIN,calibration_VAR_max=MAIN_VAR_MAX,
        calibration_source='Main Figure 5c; fixed 24 larger-period summaries',
        main_PDF_width_in=MAIN_WIDTH_IN,SI_PDF_width_in=fig.get_figwidth(),SI_marker_scale=width_ratio,
        below_main_minimum_count=sum(v['below_main_calibration_min'] for v in panel_values),
        below_main_minimum_policy='saturate at the main calibration minimum radius',
        physical_size_match_requires='insert main and supplementary figures at the same final width',
        all_48_VAR_min=lo,all_48_VAR_max=hi,system_names_shown_once=True,
        y_axis_title='MSE once at the left of each row',
        y_ticks_and_limits='independent for every panel; unchanged',
        typography_pt=dict(axes=12,ticks=11,method_legend=12,system=11.5,period=11.5,finite_counts=11),
        reduced_annotations='Incomplete fit counts only; hollow groups reproduce the main-panel finite-subset annotation and diamond',
        size_legend_in_figure=False,radius_scale_description_location='SI 8.1.2 Results prose')

def render(out, inputs):
    global HERE
    HERE=Path(inputs).resolve()
    summaries,hashes=load()
    content=json.loads((HERE/'SI_bubble_description_and_caption.json').read_text(encoding='utf-8'))
    HERE=Path(out).resolve();HERE.mkdir(parents=True,exist_ok=True)
    write(HERE/'summary_48conditions.csv',summaries)
    plot=draw(summaries,True)
    audit=dict(status='complete',runs=480,conditions=48,input_sha256=hashes,plot=plot,
        no_new_training=True,no_new_runtime_measurement=True,historical_baseline_MSE_preserved=True,native_SEEK_MSE_used=True,
        shared_radius_across_all_48_summaries=True,all_240_fine_residual_MSE_checks_passed=True,
        captured_residual_inputs_used=True,result_batches='80 native SEEK +400 historical baseline',variance_type='temporal prediction-residual variance; ddof=0')
    (HERE/'figure_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    caption=content['caption']['EN']
    si_text=content['text']['EN']
    fragment='\n'.join([r'\begin{figure}[p]',r'\centering',
        r'\includegraphics[width=\linewidth]{MSE_runtime_2x4_shared_VAR_paperstyle.pdf}',
        r'\caption{'+caption+r'}\label{fig:power_tradeoff_2x4_shared_VAR}',r'\end{figure}',''])
    (HERE/'Figure_shared_VAR_paperstyle_EN_body.tex').write_text(si_text+'\n\n'+fragment,encoding='utf-8')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--input-dir',type=Path,required=True)
    args=parser.parse_args();render(args.out,args.input_dir)
