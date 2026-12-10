"""All-machine portraits from the fixed actual fifth-ranked fits; no resimulation."""
from pathlib import Path
import argparse,csv,hashlib,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,FixedLocator
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input-dir',type=Path,required=True)
parser.add_argument('--output-dir',type=Path,required=True)
parser.add_argument('--include-times',action='store_true')
args=parser.parse_args()
SOURCE=args.input_dir.resolve();FIG=args.output_dir.resolve();FIG.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':10.7,'mathtext.fontset':'stix',
    'axes.labelsize':11,'axes.titlesize':11.2,'xtick.labelsize':10.5,'ytick.labelsize':10.5,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'axes.grid':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
    'path.simplify':False,'savefig.facecolor':'white','figure.facecolor':'white',
})
labels=['SEEK','PSE','WSINDy','SINDy','PySR','EQL']
colors=['#50AAD8','#d06569','#C9A1CB','#D8A0A7','#F4B36B','#4AB4B2']
selection=list(csv.DictReader((SOURCE/'representative_selection.csv').open(encoding='utf-8-sig')))
cache=np.load(SOURCE/'case39_existing_predictions.npz',allow_pickle=False)
truth=cache['truth'];time=cache['time']
assert truth.shape==(2,401,20) and np.array_equal(time,np.arange(401)*.005)
pred={};audit={'source_cache_sha256':hashlib.sha256((SOURCE/'case39_existing_predictions.npz').read_bytes()).hexdigest(),'representatives':{},'figures':{},'data_changes':False,'new_ODE_solves':False,'vector_formats':['PDF','SVG'],'caption_font_reference_pt':10,'latex_width_mm':164,'layout':'five rows by two columns for phase; paired angle/speed panels in five rows by four columns for time series'}
for mi,label in enumerate(labels):
    s=next(r for r in selection if r['method']==label)
    rep=int(s['rep']);p=cache['predictions'][mi,rep]
    assert cache['valid'][mi,rep].all()
    mse=float(np.mean((p-truth)**2))
    assert math.isclose(mse,float(s['selected_MSE']),rel_tol=8e-8,abs_tol=1e-16),(label,mse,s['selected_MSE'])
    pred[label]=p
    audit['representatives'][label]={'seed':int(s['seed']),'MSE':mse,'array_sha256':hashlib.sha256(p.tobytes()).hexdigest()}

def legend(fig,kind):
    ls='--' if kind=='phase' else '-'
    marker='o' if kind=='phase' else 'None'
    handles=[Line2D([],[],label=label,color=c,ls=ls,lw=1.05,marker=marker,ms=2.6,mfc='white',mew=.6) for label,c in zip(labels,colors)]
    handles.append(Line2D([],[],label='Reference',color='#171717',lw=.9))
    lg=fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.51,.998),frameon=False,fontsize=10.7,handlelength=2.15,handletextpad=.45,columnspacing=1.1,labelspacing=.45)
    return lg

def axis_style(ax):
    ax.tick_params(which='major',length=2.5,width=.65,pad=2,labelsize=10.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=2,min_n_ticks=2))
    ax.ticklabel_format(axis='both',style='plain',useOffset=False)

def limits(values,margin):
    lo=min(float(np.min(v)) for v in values);hi=max(float(np.max(v)) for v in values)
    span=max(hi-lo,1e-6)
    return lo-margin*span,hi+margin*span

def curves(ax,test,xchannel,ychannel):
    x=time if xchannel is None else truth[test,:,xchannel]
    ax.plot(x,truth[test,:,ychannel],color='#171717',lw=.8,zorder=2)
    # Predictions differ only by colour: hollow circles on dashed phase paths,
    # marker-free solid curves on time series. Reference samples remain black.
    kind='time' if xchannel is None else 'phase'
    for mi in [1,2,3,4,5,0]:
        p=pred[labels[mi]]
        xx=time if xchannel is None else p[test,:,xchannel]
        yy=p[test,:,ychannel]
        line,=ax.plot(xx,yy,color=colors[mi],ls='-' if kind=='time' else '--',lw=1.05,marker='None' if kind=='time' else 'o',markevery=50,ms=2.3,mfc='white',mec=colors[mi],mew=.55,zorder=5 if mi==0 else 3)
        assert np.array_equal(line.get_xdata(),xx) and np.array_equal(line.get_ydata(),yy)
        assert line.get_marker()==('None' if kind=='time' else 'o')
        assert line.get_linestyle()==('-' if kind=='time' else '--')
    ax.scatter(x[::20],truth[test,::20,ychannel],s=7,color='#171717',zorder=6,linewidths=0)

def save(fig,stem,axes,kind,test):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer();fb=fig.bbox
    outside=[]
    drawn_text=list(fig.texts)
    for lg in fig.legends:drawn_text.extend(lg.get_texts())
    for ax in axes:
        drawn_text.extend([ax.title,ax.xaxis.label,ax.yaxis.label])
        for axis,lim in [(ax.xaxis,ax.get_xlim()),(ax.yaxis,ax.get_ylim())]:
            for tick in axis.get_major_ticks():
                # Locators may allocate extra ticks outside the view; those
                # labels are not drawn by Matplotlib's Axis.draw.
                if min(lim)-1e-12<=tick.get_loc()<=max(lim)+1e-12:
                    drawn_text.extend([tick.label1,tick.label2])
    for a in drawn_text:
        if not a.get_visible() or not a.get_text():continue
        b=a.get_window_extent(renderer)
        if b.x0 < -1 or b.y0 < -1 or b.x1>fb.x1+1 or b.y1>fb.y1+1:outside.append((a.get_text(),tuple(round(v,1) for v in b.bounds)))
    assert not outside,(stem,'text outside canvas',outside)
    # Save at the intended journal page width, without rasterizing any artists.
    for ext in ('pdf','svg','png'):
        fig.savefig(FIG/f'{stem}.{ext}',dpi=260 if ext=='png' else 300,facecolor='white')
    svg=(FIG/f'{stem}.svg').read_text(encoding='utf-8')
    assert '<image' not in svg and '<text' in svg
    width,height=fig.get_size_inches()
    # Current SI geometry: 164 mm text width, 251 mm text height.
    scale=min((164/25.4)/width,(.78*251/25.4)/height)
    audit['figures'][stem]={'kind':kind,'test':test,'panels':len(axes),'page_inches':[width,height],'font_sizes_pt':{'ticks':10.5,'titles':11.2,'legend':10.7,'shared_axes':11},'effective_min_font_at_SI_size_pt':10.5*scale,'svg_image_elements':0,'svg_text_editable':True,'all_401_times_and_21_sparse_points_used':True}
    plt.close(fig)

for test in (0,1):
    fig,axes=plt.subplots(5,2,figsize=(6.45,7.5))
    fig.subplots_adjust(left=.105,right=.95,bottom=.065,top=.885,wspace=.30,hspace=.57)
    legend(fig,'phase')
    for i,ax in enumerate(axes.flat):
        curves(ax,test,i,10+i)
        allp=[truth]+list(pred.values())
        ax.set_xlim(limits([p[test,:,i] for p in allp],.06))
        ax.set_ylim(limits([p[test,:,10+i] for p in allp],.07))
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=2))
        axis_style(ax)
        ax.set_title(f'G{i+1}',pad=3.2,fontsize=11.2)
        for k in (80,240):
            ax.annotate('',xy=(truth[test,k+9,i],truth[test,k+9,10+i]),xytext=(truth[test,k,i],truth[test,k,10+i]),arrowprops={'arrowstyle':'->','color':'#171717','lw':.7,'mutation_scale':6},zorder=7)
    fig.supxlabel(r'Rotor angle, $\delta_i$ (rad)',x=.55,y=.008,fontsize=11)
    fig.supylabel(r'Rotor speed deviation, $v_i$ (rad/s)',x=.004,y=.47,fontsize=11)
    save(fig,f'power_coarse_phase_test{test}_largefont',list(axes.flat),'phase',test)

    if not args.include_times:
        continue
    fig,axes=plt.subplots(5,4,figsize=(6.45,7.6))
    fig.subplots_adjust(left=.09,right=.97,bottom=.065,top=.885,wspace=.95,hspace=.65)
    legend(fig,'time')
    for i in range(10):
        r=i//2;c=2*(i%2)
        for state,ax in [(i,axes[r,c]),(10+i,axes[r,c+1])]:
            curves(ax,test,None,state)
            ax.set_xlim(0,2)
            ax.set_ylim(limits([p[test,:,state] for p in [truth]+list(pred.values())],.07))
            ax.xaxis.set_major_locator(FixedLocator([0,1,2]))
            axis_style(ax)
            ax.set_title((r'$\delta_{'+str(i+1)+r'}$ (rad)' if state<10 else r'$v_{'+str(i+1)+r'}$ (rad/s)'),fontsize=11.2,pad=3.5)
    fig.supxlabel('Time (s)',x=.55,y=.008,fontsize=11)
    save(fig,f'power_coarse_times_test{test}_largefont',list(axes.flat),'time',test)


(FIG/'phase_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
