"""Figures and complete tables generated only from retained result records."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];S=R/'stage8'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
rich=pd.read_csv(S/'results/rich_summary.csv');idx=rich.set_index(['cell_id','method'])
methods=['saturated','pooled_A','pooled_selected'];names=['Saturated','Pooled A','Selected']
cells=['R06','R12','R13','R21','R09','R19','R27','R28']
fig,axs=plt.subplots(1,2,figsize=(8.2,5.0),layout='constrained')
for ax,key,title,cmap,lo in zip(axs,['coverage','failure_rate'],['Coverage (%)','Whole-line fit fallback (%)'],['RdYlBu','Purples'],[50,0]):
    arr=np.array([[100*idx.loc[(c,m),key] for m in methods] for c in cells])
    im=ax.imshow(arr,vmin=lo,vmax=100,cmap=cmap,aspect='auto')
    ax.set_xticks(range(3),names);ax.set_yticks(range(len(cells)),cells);ax.set_title(title,pad=12)
    for i in range(len(cells)):
        for j in range(3):ax.text(j,i,f'{arr[i,j]:.1f}',ha='center',va='center',color='white' if (key=='coverage' and arr[i,j]>94 or key=='failure_rate' and arr[i,j]>55) else 'black',fontsize=10)
    fig.colorbar(im,ax=ax,fraction=.05,pad=.03)
fig.savefig(S/'figures/recovery_comparison.pdf');fig.savefig(S/'figures/recovery_comparison.png',dpi=150);plt.close(fig)

lines=[r'\begin{table}[!ht]\centering\small',r'\caption{Frozen Stage-8 recovery comparison, 500 independent datasets per cell. Entries are coverage / fit-fallback percentages. C denotes the compressed view. All finite-bound sets equal $[-1.5,1.5]$. R19 violates shadow exclusion and carries no coverage guarantee.}',r'\label{tab:stage8_full}',r'\begin{tabular}{lrrr}\toprule',r'Cell & Saturated & Pooled A & Selected\\\midrule']
for c in sorted(rich.cell_id.unique()):
    for suff in ['']+(['_compressed'] if c in ['R15','R16'] else []):
        vals=[]
        for m in methods:
            z=idx.loc[(c,m+suff)];vals.append(f'{100*z.coverage:.1f} / {100*z.failure_rate:.1f}')
        lines.append(' & '.join([c+('C' if suff else '')]+vals)+r'\\')
lines += [r'\bottomrule\end{tabular}',r'\end{table}'];(S/'results/rich_table.tex').write_text('\n'.join(lines))

cells=['R06','R10','R12','R24','R09','R27']
lines=[r'\begin{table}[!ht]\centering\small',r'\caption{Selected-channel recovery: gains and retained failures. Coverage has Monte Carlo SE at most 2.24 percentage points with 500 replications. Width is the unconditional median, including infinite widths on regular fit failure.}',r'\label{tab:stage8_main}',r'\begin{lrrr}'.replace('begin{lrrr}','begin{tabular}{lrrr}'),r'\toprule Cell & Coverage (\%) & Fallback (\%) & Median width\\\midrule']
for c in cells:
    z=idx.loc[(c,'pooled_selected')];lines.append(f'{c} & {100*z.coverage:.1f} & {100*z.failure_rate:.1f} & {z.median_width:.3f}'+r'\\')
lines += [r'\bottomrule\end{tabular}\end{table}'];(S/'results/main_table.tex').write_text('\n'.join(lines))

sel=pd.read_csv(S/'results/dictionary_selection.csv');pv=sel[sel.method=='selected_finite'].pivot_table(index='cell_id',columns='model',values='count',fill_value=0)
lines=[r'\begin{table}[!ht]\centering\small',r'\caption{Independent-J dictionary selection frequencies (\%). An absent model has zero selections. One R22 singular fit is not assigned a selected model.}',r'\label{tab:stage8_selection}',r'\begin{tabular}{lrrrr}\toprule Cell & Constant & $(1,ZQ)$ & A & V\\\midrule']
for c,row in pv.iterrows():lines.append(' & '.join([c]+[f'{row.get(m,0)/5:.1f}' for m in ['constant','interaction','A','V']])+r'\\')
lines += [r'\bottomrule\end{tabular}\end{table}'];(S/'results/selection_table.tex').write_text('\n'.join(lines))

if (S/'results/projection_summary.csv').exists():
    pr=pd.read_csv(S/'results/projection_summary.csv');pi=pr.set_index(['cell_id','method']);cells=sorted(pr.cell_id.unique())
    fig,ax=plt.subplots(figsize=(8.2,3.4),layout='constrained');x=np.arange(len(cells))
    for offset,method,color,label in [(-.19,'coherent_CP','#325d88','Coherent CP'),(.19,'adaptive_UL','#cc6b38','Adaptive likelihood')]:
        rows=[pi.loc[(c,method)] for c in cells];ax.bar(x+offset,[z.mean_width for z in rows],width=.36,color=color,label=label,yerr=[1.96*z.width_mcse for z in rows],error_kw={'elinewidth':.8,'capsize':2})
    ax.axhline(3,color='#404040',ls='--',lw=1,label='Fixed likelihood / full range');ax.set_xticks(x,cells,rotation=45);ax.set_ylim(0,3.55);ax.set_ylabel('Mean confidence-set width');ax.legend(ncol=3,fontsize=8,loc='upper center')
    fig.savefig(S/'figures/projection_comparison.pdf');fig.savefig(S/'figures/projection_comparison.png',dpi=150);plt.close(fig)
    lines=[r'\begin{table}[!ht]\centering\small',r'\caption{Projection comparison, 100 independent datasets per cell. All three methods contain the whole population compatible set in every replicate. Width is the unconditional mean; cap is the adaptive refinement-cap frequency.}',r'\label{tab:stage8_projection}',r'\begin{tabular}{lrrrr}\toprule Cell & CP width & Fixed UL width & Adaptive width & Cap (\%)\\\midrule']
    for c in cells:
        zs=[pi.loc[(c,m)] for m in ['coherent_CP','fixed_UL','adaptive_UL']];lines.append(' & '.join([c]+[f'{z.mean_width:.4f}' for z in zs]+[f'{100*zs[2].refinement_cap:.0f}'])+r'\\')
    lines += [r'\bottomrule\end{tabular}\end{table}'];(S/'results/projection_table.tex').write_text('\n'.join(lines))
print('Figures and tables regenerated from recorded results.')
