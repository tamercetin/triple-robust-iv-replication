"""Source-backed vector figures and complete result tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
R=Path(__file__).resolve().parents[2]
S=R/'stage7';T=S/'tables';F=S/'figures'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
r=pd.read_csv(S/'results/rich_summary.csv');p=pd.read_csv(S/'results/projection_summary.csv')
names={'joint':'J','sequential':'S','MAR_diagnostic':'M','repaired_full':'R','repaired_omit_training':'E','repaired_full_compressed':'Rc','repaired_omit_training_compressed':'Ec','coherent_CP':'C','coherent_UL':'U','projection_CP':'B'}
def num(x,d=1):return '--' if pd.isna(x) else r'$\infty$' if np.isinf(x) else f'{x:.{d}f}'
def table(path,columns,header,rows,long=False):
    env='longtable' if long else 'tabular';s='\\begin{'+env+'}{'+columns+'}\n\\toprule\n'+header+r'\\\midrule'+'\n'
    if long:s+='\\endfirsthead\n\\toprule\n'+header+r'\\\midrule'+'\n\\endhead\n'
    s+='\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)+'\n\\bottomrule\n\\end{'+env+'}\n';path.write_text(s)
rows=[]
for cell in ['R08','R10','R12','R24']:
    ss=r[r.cell_id==cell].set_index('method');rr=ss.loc['repaired_full']
    rows.append([cell]+[num(100*ss.loc[m,'coverage']) for m in ['joint','sequential','repaired_full','repaired_omit_training']]+[num(100*rr.failure_rate),num(100*rr.unbounded),num(rr.median_width,3)])
table(T/'focus.tex','lrrrrrrr',r'Cell & J & S & R & E & R fail & R unbounded & R width',rows)
rows=[]
for x in r.itertuples():rows.append([x.cell_id,names[x.method],num(100*x.coverage),num(100*x.failure_rate),num(100*x.coverage_success),num(100*x.unbounded),num(x.median_width,3)])
table(T/'rich_all.tex','llrrrrr',r'Cell & Method & Cover & Fail & Cover$\mid$success & Unbounded & Median width',rows,True)
rows=[]
for x in p.itertuples():rows.append([x.cell_id,names[x.method],num(100*x.whole_set_coverage),num(100*x.full_space),num(x.mean_width,3),num(x.median_width,3),int(x.failed)])
table(T/'projection_all.tex','llrrrrr',r'Cell & Method & Set cover & Full space & Mean width & Median width & Failures',rows,True)

fig,axs=plt.subplots(2,1,figsize=(9.2,6.1),sharex=True,layout='constrained')
cells=sorted(r.cell_id.unique());xx=np.arange(len(cells))
for method,color,marker,label in [('joint','#a43a40','s','Original joint'),('repaired_full','#174c7c','o','Repaired: all block variances'),('repaired_omit_training','#cb8627','^','Repaired: evaluation variance only')]:
    ss=r[r.method==method].set_index('cell_id').loc[cells]
    axs[0].plot(xx,100*ss.coverage,color=color,marker=marker,ms=3,lw=1,label=label)
axs[0].axhline(95,color='0.4',ls='--',lw=.8);axs[0].set_ylabel('Unconditional coverage (%)');axs[0].set_ylim(20,102);axs[0].legend(loc='lower left',fontsize=8)
ss=r[r.method=='repaired_full'].set_index('cell_id').loc[cells]
axs[1].bar(xx,100*ss.failure_rate,color='#b7cddd',label='Whole-line stability fallback')
axs[1].scatter(xx,100*ss.unbounded,color='#174c7c',s=13,label='All unbounded sets')
axs[1].set_ylabel('Frequency (%)');axs[1].set_xticks(xx,cells,rotation=45);axs[1].set_ylim(0,105);axs[1].legend(loc='lower left',fontsize=8)
fig.savefig(F/'coverage_and_fallbacks.pdf');plt.close(fig)

fig,ax=plt.subplots(figsize=(7.5,3.1),layout='constrained');cells=sorted(p.cell_id.unique());xx=np.arange(15)
for shift,method,color,label in [(-.23,'projection_CP','#aaaaaa','Coefficient CP'),(0,'coherent_CP','#174c7c','Coherent CP'),(.23,'coherent_UL','#c88729','Split likelihood outer')]:
    ss=p[p.method==method].set_index('cell_id').loc[cells];ax.bar(xx+shift,ss.median_width,width=.23,color=color,label=label)
ax.set_xticks(xx,cells,rotation=45);ax.set_ylabel('Median width');ax.set_ylim(0,3.45);ax.legend(loc='lower left',fontsize=8);ax.axhline(3,color='.4',ls='--',lw=.7)
fig.savefig(F/'projection_widths.pdf');plt.close(fig)

# Exact algorithm flow; arrows encode sample/function use, not causality.
fig,ax=plt.subplots(figsize=(9.2,4.0));ax.set_xlim(0,10);ax.set_ylim(-.25,4);ax.axis('off')
def box(x,y,w,h,text,color='#edf3f8'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.05',facecolor=color,edgecolor='#406078',linewidth=.8));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
def arrow(x,y,u,v):ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=10,color='#406078',lw=.9))
box(.1,2.7,2.1,.8,'Direction block J\nIndependent joint fit\nCoefficient α')
box(.1,1.45,2.1,.8,'Recovery block W\nSelected OLS: b(v), s(v)')
box(.1,.2,2.1,.8,'Projection block H\nFull-record matrix Q')
box(3.2,2.65,2.8,.9,'Exact bridge projection\na = φᵀ[I − Q(QᵀQ)⁻¹Qᵀ]α')
box(3.2,.45,2.8,1.1,'Evaluation block E\nRecovered moment (H − b)/s\nL − tJ; no propensity fit')
box(7.1,1.3,2.7,1.4,'Observed block derivatives\nΣ = ΣW + ΣH + ΣE\nUndivided quadratic inversion','#e8f1e8')
arrow(2.25,3.1,3.12,3.1);arrow(2.25,.6,3.13,2.8);arrow(2.25,1.85,3.12,1.05);arrow(4.6,2.58,4.6,1.61)
arrow(6.07,1.,7.03,1.6);arrow(6.06,3.1,7.1,2.4)
ax.text(5,-.16,'Sampling architecture: independent blocks; W and H uncertainty remains in inference.',ha='center',va='bottom',fontsize=8,color='.3')
fig.savefig(F/'repair_architecture.pdf',bbox_inches='tight');plt.close(fig)
print('Wrote three vector figures and three tables.')
