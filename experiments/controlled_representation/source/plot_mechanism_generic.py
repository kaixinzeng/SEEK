"""Plot auxiliary-observable, paired selection and coefficient-refinement evidence."""
from pathlib import Path
import argparse,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--input-dir',type=Path,required=True)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args(); ROOT=args.output_dir;ROOT.mkdir(parents=True,exist_ok=True)
def read(name):
 with (args.input_dir/name).open() as f:return list(csv.DictReader(f))
rows=read('mechanism_stage_records.csv');paired=read('prop_complexity_paired.csv')
fixed={r['method']:r for r in read('fixed_basis_propagation.csv')}
for r in rows:
 r['seed']=int(r['seed']);r['correct_support']=int(r['correct_support']);r['cubic_relative_error']=float(r['cubic_relative_error'])
stages={k:sorted([r for r in rows if r['stage']==k],key=lambda r:r['seed']) for k in dict.fromkeys(r['stage'] for r in rows)}
n=len(stages['initial_SEEK_selection']);assert all(len(v)==n for v in stages.values())
plt.rcParams.update({'font.family':'Arial','font.size':10,'mathtext.fontset':'stix','pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6})
BLUE='#287faf';TEAL='#328d8b';ORANGE='#ce784b';INK='#25313f'
fig=plt.figure(figsize=(7.5,4.6),facecolor='white')
def title(x,y,s):fig.text(x,y,s,fontsize=10.5,fontweight='bold',color=INK)
def sci(v):
 exponent=int(np.floor(np.log10(v)));return rf'${v/10.**exponent:.2f}\times10^{{{exponent}}}$'
title(.022,.958,'a  Auxiliary observables')
a=fig.add_axes([.105,.30,.315,.54]);errors=np.array([float(fixed[k]['propagation_nmse_median']) for k in ['P3','P5','P7','P11']])
a.plot(range(4),errors,'o-',color=BLUE,lw=1.3,ms=5)
a.set(yscale='log',ylim=(1e-8,5e-3),xlim=(-.3,3.3),xticks=range(4),xticklabels=['3','5','7','11'],yticks=[1e-3,1e-5,1e-7],xlabel='Highest odd power in the basis',ylabel='Test propagation NMSE')
a.tick_params(labelsize=9,length=3);a.xaxis.label.set_size(9.3);a.yaxis.label.set_size(9.3);a.grid(axis='y',which='major',color='#e9edef',lw=.65);a.set_axisbelow(True)
for i,v in enumerate(errors):
 a.annotate(sci(v),(i,v),xytext=(7,8) if i<3 else (-7,-6),textcoords='offset points',fontsize=8.6,color=BLUE,ha='left' if i<3 else 'right',va='bottom' if i<3 else 'top',bbox={'facecolor':'white','edgecolor':'none','pad':.7},zorder=5)
fig.text(.262,.155,r'Final support: $\{x^3\}$',ha='center',fontsize=11,color=TEAL,fontweight='bold')
fig.text(.262,.11,f"{int(fixed['P3']['correct_final_equations'])}/{n} runs for every fixed basis",ha='center',fontsize=9.4,color=INK)
title(.49,.958,'b  Structural selection')
available=sum(int(r['correct_support_available']) for r in paired)
fig.text(.49,.883,f'Cubic-only candidate available in {available}/{n} pools',fontsize=9,color=INK)
b=fig.add_axes([.49,.525,.475,.29]);b.set(xlim=(0,1),ylim=(0,1));b.axis('off')
xs=np.linspace(.48,.86,n)
for x,r in zip(xs,stages['initial_SEEK_selection']):b.text(x,.98,str(r['seed']),ha='center',va='center',fontsize=7.8,color='#6b747d')
b.text(.0,.98,'Seed',fontsize=8.2,color='#6b747d',va='center')
for stage,label,col,y in [('selection_without_equation_consistency','Without equation\nconsistency',ORANGE,.68),('initial_SEEK_selection','SEEK: representation\nselection',BLUE,.29)]:
 rr=stages[stage];b.text(0,y,label,va='center',fontsize=8.8,color=INK,linespacing=1.14)
 for x,r in zip(xs,rr):
  b.plot(x,y,'o' if r['correct_support'] else 'x',ms=4.6,mfc=col,mec=col,mew=.8)
 b.text(1,y,f"{sum(r['correct_support'] for r in rr)}/{n}",ha='right',va='center',fontsize=10.4,color=col,fontweight='bold')
b.text(0,-.04,r'$\bullet$ Cubic-only    $\times$ Constant-only; missing $x^3$',fontsize=8.4,color='#6b747d')
title(.49,.435,'c  Coefficient refinement')
fig.text(.49,.384,f'Correct support: {n}/{n} before and after refinement',fontsize=8.4,color='#6b747d')
c=fig.add_axes([.665,.125,.285,.195]);jitter=np.linspace(-.11,.11,n)
initial=np.array([r['cubic_relative_error'] for r in stages['initial_SEEK_selection']]);final=np.array([r['cubic_relative_error'] for r in stages['final_native_SEEK']])
for j in range(n):c.plot([initial[j],final[j]],[1+jitter[j],jitter[j]],color='#cbd7df',lw=.6,zorder=1)
c.scatter(initial,1+jitter,s=14,color=BLUE,zorder=3);c.scatter(final,jitter,s=14,color=TEAL,zorder=3)
c.set(xscale='log',xlim=(6e-10,2e-2),ylim=(-.65,1.70),yticks=[0,1],yticklabels=['Refined\nsparse law','Representation\nselection'],xticks=[1e-9,1e-6,1e-3],xlabel='Relative cubic-coefficient error')
c.tick_params(labelsize=8.7,length=2.5);c.xaxis.label.set_size(9.0);c.spines['left'].set_visible(False);c.tick_params(axis='y',length=0,pad=9)
c.text(np.median(initial),1.38,'Median: '+sci(np.median(initial)),ha='right',fontsize=8.7,color=BLUE)
c.text(np.median(final),-.43,'Median: '+sci(np.median(final)),ha='left',fontsize=8.7,color=TEAL)
fig.savefig(ROOT/'figure02_mechanism_tests.pdf');fig.savefig(ROOT/'figure02_mechanism_tests.svg');fig.savefig(ROOT/'figure02_mechanism_tests.png',dpi=200)
print('Saved mechanism figure.')
