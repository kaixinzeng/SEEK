"""SEEK Fig. 1: analytical example and equation-guided search.

All non-analytical matrices and curves are schematic. The search-stage
operator is constructed as K = exp(T_s L), not fitted experimental data.
"""
from pathlib import Path
import json
import argparse
import numpy as np
from scipy.linalg import expm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle, Polygon
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Bbox

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir', type=Path, required=True)
args = parser.parse_args()
ROOT = args.output_dir.resolve()
if ROOT.exists(): parser.error('Choose a fresh output directory.')
ROOT.mkdir(parents=True)
plt.rcParams.update({'font.family':['Arial', 'DejaVu Sans'], 'font.size':10,
                     'mathtext.fontset':'stix', 'pdf.fonttype':42,
                     'svg.fonttype':'none'})
INK='#25313f'; BLUE='#287faf'; ORANGE='#d56b40'; PURPLE='#8453ad'
GRAY='#73737C'; RULE='#d6e0e7'; LIGHT='#edf5f9'; TEAL='#4F9FA5'
fig=plt.figure(figsize=(7.5,8.333333333),facecolor='white')
ax=fig.add_axes([.015,.012,.97,.976]); ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off')
def tx(x,y,s,size=10,c=INK,**kw):
    # 540 pt source is placed at 366.904 pt in the paper layout.
    role = kw.pop('role', None)
    if role == 'panel':
        size = 8 / (366.90411/540)
        kw['weight'] = 'bold'
    else:
        size = min(size, 7 / (366.90411/540))
        kw['weight'] = 'normal'
    return ax.text(x,y,s,fontsize=size,color=c,transform=ax.transAxes,**kw)
def line(points,c=GRAY,lw=1,ls='solid'):
    xs,ys=zip(*points); ax.plot(xs,ys,color=c,lw=lw,ls=ls,transform=ax.transAxes,clip_on=False)
def arrow(p,q,c=GRAY,lw=1,rad=0):
    ax.add_patch(FancyArrowPatch(p,q,transform=ax.transAxes,arrowstyle='-|>',
                 mutation_scale=9,lw=lw,color=c,connectionstyle=f'arc3,rad={rad}'))
def rect(x,y,w,h,fc,ec='none',lw=.65):
    ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,transform=ax.transAxes))
def panel(l,t,x,y):
    tx(x,y,l,14,role='panel',va='baseline');tx(x+.031,y,t,7/(366.90411/540),va='baseline')
def node(x,y,t,r=.014,fc='#F7EEE8',ec=ORANGE,size=10):
    ax.add_patch(Circle((x,y),r,fc=fc,ec=ec,lw=.85,transform=ax.transAxes))
    tx(x,y,t,size,ec,ha='center',va='center')

# a,b: compact top row, preserving the example and the original visual style.
panel('a','Sampled evolution differs from the law',.012,.974)
panel('b','A spurious term in the fitting target',.52,.974)
curve=fig.add_axes([.085,.819,.355,.120])
t=np.linspace(0,.4,160);y=(1+2*t)**-.5
curve.plot(t,y,'--',color=GRAY,lw=1.4,label='Exact flow')
curve.plot([0,.4],[1,y[-1]],color=BLUE,lw=1.5,label='Sampled secant')
curve.plot(t,1-t,color=ORANGE,lw=1.3,label='Initial tangent')
curve.plot([0,.4],[1,y[-1]],'o',color=BLUE,mfc='white',ms=4.5,mew=1)
curve.set(xlim=(-.015,.415),ylim=(.56,1.04),xticks=[0,.4],yticks=[.6,.8,1],
          xlabel=r'Time, $t$',ylabel=r'State, $x(t)$')
curve.tick_params(labelsize=8.3,length=2.5,pad=2)
curve.xaxis.label.set_size(9.3);curve.yaxis.label.set_size(9.3)
curve.spines[['top','right']].set_visible(False)
for k in ['bottom','left']:curve.spines[k].set_color('#bdc6cd')
curve.legend(fontsize=7.8,frameon=False,loc='lower left',labelspacing=.18,
             borderpad=.2,handlelength=2.3)
tx(.065,.761,r'$\dot{x}=-x^3$',13,ORANGE)
tx(.205,.761,r'$\Phi_{T_s}(x)=x/\sqrt{1+2T_sx^2}$',13,BLUE)
tx(.551,.929,r'Fixed sampling interval; expansion about $x=0$',8.7,GRAY)
tx(.551,.884,r'$[\Phi_{T_s}(x)-x]/T_s=-x^3+(3T_s/2)x^5+\mathcal{O}(x^7)$',11.5)
rect(.551,.808,.415,.054,LIGHT)
tx(.572,.845,r'$x^3$',13,ORANGE,va='center');tx(.645,.845,'Governing-law term',9.5,va='center')
tx(.572,.820,r'$x^5$',13,BLUE,va='center');tx(.645,.820,'Finite-time contribution',9.5,va='center')
tx(.551,.755,'A flexible equation can absorb the secant bias.',9.5)

# c: exact local Taylor algebra, with a balanced three-column layout.
panel('c','The generator removes the accumulated fifth-order contribution',.012,.705)
# One shared basis above the two equally sized matrices.
tx(.50,.677,r'$\boldsymbol{\psi}_{\mathrm{ex}}=(1,x,x^3,x^5)^{\mathsf{T}}$',11.8,ha='center')
def matrix(x,y,w,h,vals,title):
    tx(x+w/2,y+h+.010,title,13,ha='center');cw=w/4;rh=h/4
    rect(x+cw,y,cw,h,'#e6f2f8')
    for i in range(4):
        for j in range(4):
            tx(x+(j+.5)*cw,y+h-(i+.5)*rh,vals[i][j],10.7,
               BLUE if j==1 else INK,ha='center',va='center')
    line([(x-.006,y+h),(x-.014,y+h),(x-.014,y),(x-.006,y)],INK,.9)
    line([(x+w+.006,y+h),(x+w+.014,y+h),(x+w+.014,y),(x+w+.006,y)],INK,.9)
matrix(.075,.548,.31,.100,
       [['$1$','$0$','$0$','$0$'],['$0$','$1$','$0$','$0$'],
        ['$0$',r'$-T_s$','$1$','$0$'],['$0$',r'$3T_s^2/2$',r'$-3T_s$','$1$']],r'$K_{\mathrm{ex}}$')
matrix(.615,.548,.31,.100,
       [['$0$','$0$','$0$','$0$'],['$0$','$0$','$0$','$0$'],
        ['$0$','$-1$','$0$','$0$'],['$0$','$0$','$-3$','$0$']],r'$L_{\mathrm{ex}}$')
arrow((.421,.598),(.579,.598),PURPLE,1.4)
tx(.50,.619,r'$T_s^{-1}\log$',11.8,PURPLE,ha='center')
# The retained state column yields the recovered equation in one result row.
tx(.365,.497,r'$C_{\mathrm{full,ex}}=L_{\mathrm{ex}}\mathbf{e}_2$',12,BLUE,ha='center')
arrow((.490,.502),(.555,.502),GRAY,.9)
tx(.655,.497,r'$f_C(x)=-x^3$',12,ORANGE,ha='center')

# d: translate the complete panel upward without changing its internal layout.
# A separate transparent axes keeps text, patches, scatter and curves together.
D_SHIFT = .020
ax=fig.add_axes([.015,.012+D_SHIFT*.976,.97,.976],facecolor='none',frameon=False)
ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
# d: open white-space layout and muted vector glyphs, following 1111_v8.
INK='#28282D'; BLUE='#3988B5'; PURPLE='#9471B1'; ORANGE='#CA855C'
GRAY='#73737C'; TEAL='#4F9FA5' 
panel('d','For an unknown law, the recovered equation guides the representation',.012,.441)
# Small tinted elements carry roles; no enclosing coloured search cards.
ax.add_patch(Polygon([(.048,.245),(.282,.245),(.297,.352),(.063,.352)],
                     closed=True,fc='#FCF8F5',ec='none',transform=ax.transAxes,zorder=0))
for x0,title in [(.048,'Construct observables'),(.383,'Propose sparse equations'),(.71,'Representation selection')]:
    tx(x0,.405,title,9.3,weight='bold',va='top')

# Reusable symbolic expressions, with a distinct auxiliary observable.
for j,s in enumerate([r'$u^2$',r'$u^3$',r'$\sin u$',r'$+$',r'$\times$']):
    xx=.049+j*.048;rect(xx,.363,.041,.018,'#EAF5FC' if j<3 else '#F3EEF8');tx(xx+.0205,.372,s,8.8,BLUE,ha='center',va='center')
arrow((.081,.325),(.138,.288),ORANGE,.95)
arrow((.166,.291),(.232,.332),ORANGE,.95)
arrow((.080,.334),(.231,.345),BLUE,.95,rad=-.24)
arrow((.168,.279),(.232,.261),BLUE,.95)
arrow((.249,.323),(.249,.268),BLUE,.95)
node(.066,.331,'$x$',r=.015)
node(.153,.284,r'$(\cdot)^2$',r=.016,size=9)
node(.248,.339,r'$\times$',r=.015)
node(.248,.253,r'$\times$',r=.015,fc='#e6f2f8',ec=BLUE)
tx(.271,.339,r'$x^3$',10,ORANGE,va='center');tx(.271,.253,r'$x^5$',10,BLUE,va='center')
tx(.166,.211,r'$\boldsymbol{\psi}=(1,x,g_1,\ldots,g_m)^{\mathsf{T}}$',10.3,BLUE,ha='center')
tx(.166,.176,'Compose and reuse expressions',8.4,GRAY,ha='center')

# Schematic K=exp(T_s L); the highlighted generator state column is not sparse.
rng=np.random.default_rng(21);L=rng.uniform(-.25,.25,(6,6));L[:,0]=0
L[:,1]=[.002,-.015,-1,.004,.008,-.005];K=expm(.4*L)
cmap=LinearSegmentedColormap.from_list('seek',[PURPLE,'#ffffff',BLUE])
def heat(x0,y0,w,h,data,selected=False):
    nr,nc=data.shape;scale=max(abs(data).max(),1e-12)
    for i in range(nr):
        for j in range(nc):
            v=np.sign(data[i,j])*np.sqrt(abs(data[i,j])/scale)
            rect(x0+j*w/nc,y0+(nr-i-1)*h/nr,w/nc,h/nr,cmap((v+1)/2),'white',.2)
    rect(x0,y0,w,h,'none','#bbc7cf',.55)
    if selected:rect(x0+w/nc,y0,w/nc,h,'none',ORANGE,.85)
tx(.499,.364,r'$F_0K\simeq F_1$',11,BLUE,ha='center')
heat(.383,.268,.055,.052,K);heat(.463,.268,.055,.052,L,True)
tx(.4105,.333,'$K$',11,BLUE,ha='center');tx(.4905,.333,'$L$',11,PURPLE,ha='center')
arrow((.442,.294),(.459,.294),PURPLE,.9)
tx(.4505,.274,'log',7.0,PURPLE,ha='center')
arrow((.524,.294),(.596,.294),ORANGE,.9)
tx(.560,.316,'Sparse fit',7.8,ORANGE,ha='center')
for i in range(6):rect(.602,.268+(5-i)*(.052/6),.023,.052/6,ORANGE if i==2 else 'white','#bfc9d0',.35)
tx(.6135,.333,'$C$',10.5,ORANGE,ha='center')
tx(.499,.239,r'$L=T_s^{-1}\log K,\quad C_{\mathrm{full}}=LE_x$',9.7,ha='center')
tx(.499,.207,r'$\mathbf{f}_C=C^{\mathsf{T}}\boldsymbol{\psi}$',10.7,ORANGE,ha='center')
tx(.499,.180,'Auxiliary observables:',8.5,BLUE,ha='center')
tx(.499,.163,r'zero rows in $C$',8.5,BLUE,ha='center')

# Original three-axis Pareto artwork from SEEK_Fig1_Illustrated_1111_v8.
# Reuse its axes, frontier coordinates, rejected points and MDL-leader glyph,
# rescaled into the current representation-selection frame.
tx(.831,.364,r'$\Delta\mathbf{x}\simeq Q[\mathbf{f}_C]$',10.5,TEAL,ha='center')
def pareto_xy(x, y):
    return (.720 + (x-8.01)*.082, .246 + (y-4.04)*.068)
o = pareto_xy(8.46,4.04)
arrow(o,pareto_xy(10.67,4.04),GRAY,.70)
arrow(o,pareto_xy(8.46,5.17),GRAY,.70)
arrow(o,pareto_xy(8.01,4.73),GRAY,.70)
tx(*pareto_xy(10.56,3.82),r'$\mathcal{C}$',10,PURPLE,ha='center')
tx(*pareto_xy(8.43,5.30),r'$E_{\rm int}$',9.5,TEAL,ha='center')
tx(*pareto_xy(8.02,4.94),r'$E_{\rm prop}$',9.0,BLUE,ha='center')
front=[(8.68,5.02),(8.91,4.70),(9.20,4.41),(9.66,4.22),(10.08,4.13)]
line([pareto_xy(x,y) for x,y in front],'#C9B8DA',.75,'dashed')
for x,y in front:
    xx,yy=pareto_xy(x,y)
    ax.scatter([xx],[yy],s=18,facecolors='white',edgecolors=PURPLE,
               linewidths=.75,transform=ax.transAxes,zorder=4)
for x,y in [(9.11,5.11),(9.58,4.84),(10.13,5.05),(10.40,4.60)]:
    xx,yy=pareto_xy(x,y)
    ax.scatter([xx],[yy],s=16,marker='x',color='#B9BDC7',
               linewidths=.75,transform=ax.transAxes,zorder=3)
xx,yy=pareto_xy(9.20,4.41)
ax.scatter([xx],[yy],marker='*',s=62,color=ORANGE,edgecolors='white',
           linewidths=.4,transform=ax.transAxes,zorder=6)
tx(*pareto_xy(9.63,4.68),'MDL leader',7.7,ORANGE)
arrow(pareto_xy(9.57,4.65),pareto_xy(9.30,4.47),ORANGE,.7)
tx(.831,.204,'Retain leader and Pareto alternatives',8.0,INK,ha='center')
tx(.831,.176,'Compare on common windows',8.1,GRAY,ha='center')
arrow((.310,.294),(.357,.294),'#BCC0C9',.85);arrow((.638,.294),(.684,.294),'#BCC0C9',.85)
line([(.830,.158),(.830,.136),(.166,.136)],PURPLE,.8)
arrow((.166,.136),(.166,.158),PURPLE,.8)
tx(.493,.142,'Equation feedback: retain, replace or expand the representation',8.5,PURPLE,
   ha='center',va='bottom',bbox={'fc':'white','ec':'none','pad':1.2})

# Integral calibration and trajectory refinement have distinct fitting targets.
rect(.03,.009,.94,.114,'white','#D3D3DA',.55)
arrow((.830,.134),(.830,.124),GRAY,.75)
tx(.048,.113,'Conditional refinement',9.7,weight='bold',va='top')
z=np.linspace(0,1,50)
cv=.039+.018*(.5+.5*np.sin(np.pi*z))
ax.fill_between(.080+.12*z,.033,cv,color='#e6f2f8',transform=ax.transAxes)
line(list(zip(.080+.12*z,cv)),TEAL,1);line([(.080,.033),(.200,.033)],GRAY,.6)
for xx in [0,.5,1]:
    ax.plot(.080+.12*xx,.039+.018*(.5+.5*np.sin(np.pi*xx)),
            'o',ms=2.5,mfc='white',mec=GRAY,mew=.7,transform=ax.transAxes)
tx(.140,.081,'Fit increments',8.8,TEAL,ha='center')
tx(.140,.020,r'Calibrate coefficients $C$',8.1,GRAY,ha='center')
arrow((.226,.050),(.285,.050),GRAY,.9)
vv=.039+.024*(.5+.45*np.cos(3*z))
line(list(zip(.310+.14*z,vv)),PURPLE,1)
for xx,off in zip([0,.25,.5,.75,1],[.001,-.002,.002,-.001,.001]):
    ax.plot(.310+.14*xx,.039+.024*(.5+.45*np.cos(3*xx))+off,
            'o',ms=2.6,mfc='white',mec=GRAY,mew=.7,transform=ax.transAxes)
for xx in [.333,.666]:line([(.310+.14*xx,.030),(.310+.14*xx,.065)],'#b9b9c4',.6,'dashed')
tx(.380,.081,'Fit trajectories',8.8,PURPLE,ha='center')
tx(.380,.020,r'Refit $C$ and block starts',8.1,GRAY,ha='center')
arrow((.478,.050),(.540,.050),GRAY,.9)
for i in range(3):
    for j in range(4):rect(.567+j*.026,.034+i*.010,.021,.0075,'#a7cfdf' if j==i else '#d7c5e3')
tx(.6165,.081,'Validate updates',8.8,PURPLE,ha='center')
tx(.6165,.020,'Rotate held-out blocks',8.1,GRAY,ha='center')
arrow((.697,.050),(.753,.050),GRAY,.9)
tx(.858,.081,'Refined sparse law',8.8,ORANGE,ha='center')
tx(.858,.047,r'$\dot{\mathbf{x}}=C_{\mathrm{final}}^{\mathsf{T}}\boldsymbol{\psi}(\mathbf{x})$',10.0,ORANGE,ha='center')
tx(.858,.020,'Retained equation structure',8.1,GRAY,ha='center')

# Trim the newly empty bottom strip; source width and all font sizes stay fixed.
crop_bottom=D_SHIFT*.976*fig.get_figheight()
export_box=Bbox.from_bounds(0,crop_bottom,fig.get_figwidth(),fig.get_figheight()-crop_bottom)
fig.savefig(ROOT/'figure01_overview.pdf',bbox_inches=export_box,pad_inches=0)
fig.savefig(ROOT/'figure01_overview.svg',bbox_inches=export_box,pad_inches=0)
fig.savefig(ROOT/'figure01_overview.png',dpi=200,bbox_inches=export_box,pad_inches=0)
plt.close(fig)
(ROOT/'schematic_matrix_check.json').write_text(json.dumps({
    'schematic':True, 'sampling_interval':.4,
    'reconstruction_error':float(np.linalg.norm(expm(.4*L)-K)),
    'note':'Panel c is local Taylor algebra; panel d uses schematic K=exp(0.4 L).'
},indent=2)+'\n')
print('Saved vector Fig. 1 and PNG preview.')
