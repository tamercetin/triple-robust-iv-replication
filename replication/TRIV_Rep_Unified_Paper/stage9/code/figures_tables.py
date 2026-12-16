from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Circle
R=Path(__file__).resolve().parents[2];O=R/'stage9/results';F=R/'stage9/figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
navy='#18324F';teal='#087F8C';red='#AD4A43';gray='#6A7380'
fig,axes=plt.subplots(1,2,figsize=(12,4.4),gridspec_kw={'width_ratios':[1,1.35]})
ax=axes[0];ax.set(xlim=(-.3,4.4),ylim=(-.9,3.9));ax.axis('off');ax.set_title('(a) Observation and audit design',loc='left',fontweight='bold')
pos={'V':(0,2.7),'Y':(1.6,2.7),'H':(1.6,.8),'S':(3.4,2.7),'U':(3.4,.8),'Z':(3.4,-.35)}
for source,target,rad in [('V','Y',0),('Y','H',0),('Y','S',0),('H','S',0),('V','S',-.4),('V','H',0),('V','U',.2),('H','U',0),('S','U',0),('Z','U',0)]:
    audit=target=='U';ax.add_patch(FancyArrowPatch(pos[source],pos[target],arrowstyle='-|>',mutation_scale=12,linewidth=1.4,color=teal if audit else gray,linestyle='--' if audit else '-',shrinkA=17,shrinkB=17,connectionstyle=f'arc3,rad={rad}'))
for key,(x,y) in pos.items():
    ax.add_patch(Circle((x,y),.24,facecolor='#EDF6F5' if key in ['U','Z'] else '#F4F6F8',edgecolor=teal if key in ['U','Z'] else navy,linewidth=1.5));ax.text(x,y,'seed' if key=='Z' else '$'+key+'$',ha='center',va='center',fontsize=9 if key=='Z' else 13)
ax.text(0,-.65,'Original selection may depend on Y and H.',fontsize=9,color=gray)
ax=axes[1];ax.axis('off');ax.set(xlim=(-.2,6),ylim=(-.9,3.9));ax.set_title('(b) Independent learning and inference',loc='left',fontweight='bold')
boxes=[(0,2.4,2,1.,'W, J₀, J₁','Predictors, direction, policies'),(3.1,2.4,2.6,1.,'J₂: pilot audits','Select target-variance loss'),(0,.45,1.7,1.,'H₀','Project causal direction'),(2.1,.45,1.7,1.,'H₁','Calibrate bridge bound'),(4.2,.45,1.5,1.,'E + audits','Invert the score')]
for x,y,w,h,title,body in boxes:
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.04,rounding_size=.08',facecolor='#F4F6F8',edgecolor=navy,linewidth=1.2));ax.text(x+w/2,y+.68,title,ha='center',va='center',fontweight='bold',fontsize=10);ax.text(x+w/2,y+.28,body,ha='center',va='center',fontsize=8)
for st,en in [((2,2.9),(3.1,2.9)),((4.4,2.35),(4.9,1.5)),((.85,2.35),(.85,1.5)),((1.75,.95),(2.05,.95)),((3.85,.95),(4.15,.95))]:ax.add_patch(FancyArrowPatch(st,en,arrowstyle='-|>',mutation_scale=12,color=teal,linewidth=1.5))
ax.text(0,-.17,'Finite bounds: H₁ + E.   Gaussian inference: H₀ + E.',fontsize=9,color=gray)
ax.text(0,-.58,'Audit costs are additional; no audit labels enter the no-audit comparator.',fontsize=8.5,color=gray)
fig.tight_layout();fig.savefig(F/'audit_design.pdf',bbox_inches='tight');fig.savefig(F/'audit_design.png',dpi=180,bbox_inches='tight');plt.close(fig)
s=pd.read_csv(O/'rich_summary.csv');focus=['R06','R09','R12','R19','R22','R25','R27','R28']
fig,axs=plt.subplots(1,2,figsize=(11.5,4.4))
for method,label,col,mk,off in [('observational_BIC','Observational BIC',red,'s',-.18),('audit_target_uniform','Target / uniform',gray,'o',0),('audit_target_adaptive','Target / adaptive',teal,'D',.18)]:
    d=s[(s.method==method)&s.cell_id.isin(focus)].set_index('cell_id').loc[focus];x=np.arange(len(focus))+off
    axs[0].errorbar(x,d.coverage*100,yerr=1.96*d.coverage_mcse*100,fmt=mk,color=col,capsize=2,ms=4,label=label)
axs[0].axhline(95,color=navy,ls='--',lw=1);axs[0].set(xticks=range(len(focus)),xticklabels=focus,ylabel='Point coverage (%)',ylim=(49,103),title='(a) Coverage; 500 fresh datasets per cell');axs[0].legend(fontsize=8,loc='lower left')
for method,label,col,off in [('observational_finite','Observational finite',red,-.18),('audit_target_uniform_finite','Audit uniform finite',gray,0),('audit_target_adaptive_finite','Audit adaptive finite',teal,.18)]:
    d=s[(s.method==method)&s.cell_id.isin(focus)].set_index('cell_id').loc[focus];axs[1].plot(np.arange(len(focus))+off,d.mean_bounded_width,'o',color=col,label=label,ms=5)
axs[1].set(xticks=range(len(focus)),xticklabels=focus,ylabel='Mean confidence-set width in Θ',ylim=(0,3.2),title='(b) Finite bounds; all coverages = 100%');axs[1].legend(fontsize=8,loc='lower left')
fig.tight_layout();fig.savefig(F/'rich_audit_results.pdf',bbox_inches='tight');fig.savefig(F/'rich_audit_results.png',dpi=180,bbox_inches='tight');plt.close(fig)
f=pd.read_csv(O/'frontier_summary.csv').merge(pd.read_csv(R/'stage9/protocols/frontier_cells.csv'),on='cell_id')
fig,axs=plt.subplots(1,2,figsize=(10.5,3.8))
for g,col in [(0.,teal),(.125,red)]:
    for k,ls in [(.05,':'),(.2,'-')]:
        d=f[(f.n==160000)&(f.rho==.02)&(f.gamma==g)&(f.kappa==k)&(f.method=='known_frontier_finite')].sort_values('beta')
        axs[0].plot(d.beta*100,d.mean_bounded_width,marker='o',color=col,ls=ls,label=f'γ={g:g}, κ={k:g}')
axs[0].set(xlabel='Audit probability among missing outcomes (%)',ylabel='Mean finite confidence width',title='(a) Known-nuisance benchmark',xticks=[0,.5,2]);axs[0].legend(fontsize=8)
b=np.linspace(0,.02,200)
for k,ls in [(.05,':'),(.2,'-')]:
    for g,col in [(0.,teal),(.125,red)]:axs[1].plot(b*100,160000*k*k*(.02*g*g+b),color=col,ls=ls,label=f'γ={g:g}, κ={k:g}')
axs[1].set(xlabel='Audit probability (%)',ylabel='n κ² (ρ γ² + b)',title='(b) Proved information order; n = 160,000, ρ = .02');fig.tight_layout();fig.savefig(F/'frontier_results.pdf',bbox_inches='tight');fig.savefig(F/'frontier_results.png',dpi=180,bbox_inches='tight');plt.close(fig)
# Main table: actual labels and both confidence routes.
lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule',r'Cell & BIC cov. & Audit cov. & Audit width & Finite width & New labels & Original labels\\',r'\midrule']
for ci in focus:
    z=s[s.cell_id==ci].set_index('method');a=z.loc['audit_target_adaptive'];b=z.loc['observational_BIC'];ff=z.loc['audit_target_adaptive_finite']
    lines.append(f"{ci} & {100*b.coverage:.1f} & {100*a.coverage:.1f} & {a.mean_bounded_width:.3f} & {ff.mean_bounded_width:.3f} & {a.new_labels:.0f} & {a.original_labels:.0f} \\\\")
lines += [r'\bottomrule',r'\end{tabular}'];(O/'main_table.tex').write_text('\n'.join(lines))
# Complete rich table with short method keys, plus unambiguous legend in supplement.
keys={'observational_BIC':'OB','observational_finite':'OF','audit_zero_uniform':'ZU','audit_BIC_uniform':'BU','audit_target_uniform':'TU','audit_target_adaptive':'TA','audit_target_uniform_finite':'TF','audit_target_adaptive_finite':'AF'}
lines=[r'\begin{longtable}{llrrrrrr}',r'\caption{All rich-model audit results. Widths are intersected with $\Theta$.}\label{mn9-tab:allrich}\\',r'\toprule Cell/view & Method & Cov. (\%) & Width & Full $\Theta$ (\%) & Fail & New labels & MCSE (\%)\\\midrule\endfirsthead',r'\toprule Cell/view & Method & Cov. (\%) & Width & Full $\Theta$ (\%) & Fail & New labels & MCSE (\%)\\\midrule\endhead']
for _,z in s.iterrows():
    compressed=z.method.endswith('_compressed');key=keys[z.method.replace('_compressed','')];ci=z.cell_id+('/B' if compressed else '/H')
    lines.append(f"{ci} & {key} & {100*z.coverage:.1f} & {z.mean_bounded_width:.3f} & {100*z.full_theta:.1f} & {z.failures:d} & {z.new_labels:.1f} & {100*z.coverage_mcse:.2f} \\\\")
lines += [r'\bottomrule\end{longtable}'];(O/'rich_all.tex').write_text('\n'.join(lines))
lines=[r'\begin{longtable}{lrrrrrrrr}',r'\caption{Known-nuisance information experiment; 1,000 replications per cell.}\label{mn9-tab:frontier}\\',r'\toprule Cell & $n/10^3$ & $\kappa$ & $\gamma$ & $\rho$ & $b$ & G cov. & F cov. & F width\\\midrule\endfirsthead',r'\toprule Cell & $n/10^3$ & $\kappa$ & $\gamma$ & $\rho$ & $b$ & G cov. & F cov. & F width\\\midrule\endhead']
for ci,z in f.groupby('cell_id'):
    zz=z.set_index('method');a=zz.loc['known_frontier_Gaussian'];b=zz.loc['known_frontier_finite'];lines.append(f"{ci} & {a.n/1000:.0f} & {a.kappa:.2f} & {a.gamma:.3f} & {a.rho:.2f} & {a.beta:.3f} & {100*a.coverage:.1f} & {100*b.coverage:.1f} & {b.mean_bounded_width:.3f} \\\\")
lines += [r'\bottomrule\end{longtable}'];(O/'frontier_all.tex').write_text('\n'.join(lines))
