from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
font_manager.fontManager.addfont('/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf')
plt.rcParams.update({'font.family':'Latin Modern Roman','font.size':9,'mathtext.fontset':'cm',
                    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.linewidth':.7})
s=pd.read_csv(ROOT/'summary.csv');paired=pd.read_csv(ROOT/'paired_comparisons.csv')
methods=[('evaluation_only','Evaluation only','0.5','x','--',-.13),
         ('joint_training_variance','Training uncertainty included','0.0','o','-',0),
         ('population_nuisance_diagnostic','Population nuisances','0.7','^',':',.13)]
fig,axes=plt.subplots(2,2,figsize=(6.7,4.9),sharex=True,sharey=True)
for ax,reg,title in zip(axes.ravel(),['MQ','MH','MA','intersection'],[r'$\mathcal{M}_Q$',r'$\mathcal{M}_H$',r'$\mathcal{M}_A$','Intersection']):
 ax.axhline(95,color='.35',lw=.7,ls='--',zorder=1)
 ax.axvline(2.5,color='.8',lw=.6)
 for method,label,color,marker,style,offset in methods:
  frame=s[(s.regime==reg)&(s.method==method)&(s.M==50000)&(s.proxy_noise==1)&(s.selection==.6)].sort_values(['labels','strength'])
  x=np.arange(len(frame))+offset;y=100*frame.cover.to_numpy()
  
  for block in [slice(0,3),slice(3,6)]:
   ax.plot(x[block],y[block],style,marker=marker,color=color,lw=.8,markersize=3.7,label=label if block.start==0 else None)
  if method=='joint_training_variance':
   ax.errorbar(x,y,yerr=np.vstack([y-100*frame.cover_wilson_low,100*frame.cover_wilson_high-y]),fmt='none',color='0.1',lw=.65,capsize=2)
 ax.set_title(title,pad=4)
 ax.set_ylim(80,101);ax.set_xlim(-.4,5.4);ax.set_yticks([80,85,90,95,100])
 ax.set_xticks(range(6),['0','3','10','0','3','10'])
 ax.text(1,81,'100 labels',ha='center',fontsize=8)
 ax.text(4,81,'500 labels',ha='center',fontsize=8)
 ax.grid(axis='y',color='.9',lw=.4)
for ax in axes[:,0]:ax.set_ylabel('Coverage (%)')
for ax in axes[1,:]:ax.set_xlabel(r'Strength $\sqrt{n\rho}\,\kappa_{\mathrm{mom}}$')
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(.5,1.005))
fig.tight_layout(rect=(0,0,1,.94),h_pad=1.1,w_pad=1.3)
fig.savefig(ROOT/'coverage_diagnostic.pdf',bbox_inches='tight')
fig.savefig(ROOT/'coverage_diagnostic.png',dpi=180,bbox_inches='tight')
plt.close(fig)
# Complete main-cell table. Monte Carlo standard errors are shown for joint coverage.
reglabel={'MQ':r'$\mathcal{M}_Q$','MH':r'$\mathcal{M}_H$','MA':r'$\mathcal{M}_A$','intersection':'All','outside':'Outside'}
lines=[r'\begin{longtable}{@{}llrrrrrr@{}}',r'\caption{All prespecified diagnostic cells. Coverage and bounded-set frequency are percentages. Parentheses give the joint-coverage Monte Carlo standard error in percentage points.}\label{tab:mc_all}\\',r'\toprule Cell & Regime & Labels & Strength & Eval. only & Joint (MCSE) & Pop. nuis. & Bounded\\\midrule\endfirsthead',r'\toprule Cell & Regime & Labels & Strength & Eval. only & Joint (MCSE) & Pop. nuis. & Bounded\\\midrule\endhead',r'\bottomrule\endfoot']
for cell,g in s.groupby('cell_id',sort=True):
 joint=g[g.method=='joint_training_variance'].iloc[0];ev=g[g.method=='evaluation_only'].iloc[0];po=g[g.method=='population_nuisance_diagnostic'].iloc[0]
 lines.append(f"{cell} & {reglabel[joint.regime]} & {int(joint.labels)} & {int(joint.strength)} & {ev.cover*100:.1f} & {joint.cover*100:.1f} ({joint.cover_mcse*100:.2f}) & {po.cover*100:.1f} & {joint.bounded*100:.1f}"+r'\\')
lines+=[r'\end{longtable}']
(ROOT/'table_all_cells.tex').write_text('\n'.join(lines)+'\n')
f=pd.read_csv(ROOT/'followup_summary.csv')
lines=[r'\begin{tabular}{@{}lrrr@{}}\toprule Follow-up & Eval. only & Joint (MCSE) & Pop. nuis.\\\midrule']
labels={'F00':'Independent repeat of C17','F01':'Fourfold samples; same causal law','F02':'Known propensity; fitted other nuisances'}
for cid,g in f.groupby('cell_id'):
 j=g[g.method=='joint_training_variance'].iloc[0];e=g[g.method=='evaluation_only'].iloc[0];p=g[g.method=='population_nuisance_diagnostic'].iloc[0]
 lines.append(f'{labels[cid]} & {100*e.coverage:.2f} & {100*j.coverage:.2f} ({100*j.mcse:.2f}) & {100*p.coverage:.2f}'+r'\\')
lines+=[r'\bottomrule\end{tabular}']
(ROOT/'table_followup.tex').write_text('\n'.join(lines)+'\n')
print('Figure and all-cell tables generated directly from the replication output.')
