from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
ROOT=Path(__file__).resolve().parent
font='/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf'
font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':'Latin Modern Roman','mathtext.fontset':'cm','font.size':9,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
s=pd.read_csv(ROOT/'summary.csv')
fig,axes=plt.subplots(2,2,figsize=(7.1,5.5),sharex=True,sharey=True)
styles={'task_joint':('k','o','-','Task + training variance'),
        'task_eval':('.55','x','--','Task, evaluation variance'),
        'hard_smd':('.3','s',':','Hard SMD / rich DML')}
displayed=s[(s.design.isin(['iv','proxy']))&(s.J==16)&(s.selection==.6)&(s.proxy_reliability==.6)&s.method.isin(styles)]
low=min(75.,5*np.floor(100*displayed.cover_wilson_low.min()/5)-5)
for row,design in enumerate(['iv','proxy']):
 for col,labels in enumerate([100,500]):
  ax=axes[row,col]
  for method,(color,marker,ls,label) in styles.items():
   for offset,M in [(0,5000),(3.5,50000)]:
    g=s[(s.design==design)&(s.labels==labels)&(s.J==16)&(s.M==M)&(s.selection==.6)&(s.proxy_reliability==.6)&(s.method==method)].sort_values('strength')
    x=np.arange(3)+offset
    ax.plot(x,100*g.cover,color=color,marker=marker,linestyle=ls,ms=3,label=label if row==col==0 and M==5000 else None)
    if method=='task_joint':ax.errorbar(x,100*g.cover,yerr=100*np.array([g.cover-g.cover_wilson_low,g.cover_wilson_high-g.cover]),color=color,fmt='none',lw=.6,capsize=2)
  ax.axhline(95,color='.7',lw=.6);ax.axvline(2.75,color='.8',lw=.6)
  ax.set_ylim(low,101);ax.set_xticks([0,1,2,3.5,4.5,5.5],['0','3','10','0','3','10'])
  ax.text(1,low+1,'M/n = 1',ha='center',fontsize=8);ax.text(4.5,low+1,'M/n = 10',ha='center',fontsize=8)
  ax.set_title(('Conditional IV' if design=='iv' else 'Latent proxy')+f'; {labels} labels')
  ax.grid(axis='y',color='.9',lw=.5)
  if col==0:ax.set_ylabel('Coverage (%)')
  if row==1:ax.set_xlabel(r'Strength $\delta$')
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,fontsize=8)
fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(ROOT/'coverage.pdf',bbox_inches='tight');fig.savefig(ROOT/'coverage.png',dpi=150);plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(7.1,5.2),sharex=True,sharey=True)
ceilings=json.loads((ROOT/'population_ceilings.json').read_text())
for row,design in enumerate(['iv','proxy']):
 for col,labels in enumerate([100,500]):
  ax=axes[row,col]
  cp=ceilings[design]
  ax.plot([33,65,97],[cp['linear_ceiling'],cp['half_ceiling'],cp['full_ceiling']],color='.75',ls=':',marker='+',lw=1,label='Population ceiling')
  for M,color,marker,ls in [(5000,'.5','s','--'),(50000,'k','o','-')]:
   g=s[(s.design==design)&(s.labels==labels)&(s.J==16)&(s.M==M)&(s.strength==3)&(s.selection==.6)&(s.proxy_reliability==.6)].set_index('method')
   ix=['linear_task','half_task','task_joint'];v=g.loc[ix]
   ax.errorbar([33,65,97],v.mean_alignment,yerr=1.96*v.alignment_mcse,color=color,marker=marker,ls=ls,lw=1,capsize=2,label=f'M/n = {M//5000}')
  ax.set_ylim(0,1.03);ax.set_xticks([33,65,97]);ax.grid(axis='y',color='.9',lw=.5)
  ax.set_title(('Conditional IV' if design=='iv' else 'Latent proxy')+f'; {labels} labels')
  if col==0:ax.set_ylabel('Mean squared direction alignment')
  if row==1:ax.set_xlabel('Instrument dictionary dimension')
handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False)
fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(ROOT/'alignment.pdf',bbox_inches='tight');fig.savefig(ROOT/'alignment.png',dpi=150);plt.close(fig)

design_label={'iv':'IV','proxy':'Proxy','exclusion_failure':'Failure'}
configs=s.drop_duplicates('cell_id').sort_values('cell_id')
lines=[r'\begin{longtable}{llrrrrrrrr}',
 r'\caption{All nonlinear-study cells: coverage percentages. Parentheses contain Monte Carlo standard errors in percentage points for the task and hard-SMD procedures.}\label{tab:nonlinear_all}\\',
 r'\toprule Cell & Design & $J$ & Labels & $\delta$ & $M/n$ & Task (MCSE) & Hard (MCSE) & Linear & Half\\\midrule\endfirsthead',
 r'\toprule Cell & Design & $J$ & Labels & $\delta$ & $M/n$ & Task (MCSE) & Hard (MCSE) & Linear & Half\\\midrule\endhead']
for _,c in configs.iterrows():
 g=s[s.cell_id==c.cell_id].set_index('method')
 def cv(m):return f'{100*g.loc[m,"cover"]:.1f}'
 def ce(m):return cv(m)+f' ({100*g.loc[m,"cover_mcse"]:.2f})'
 lines.append(f'{c.cell_id} & {design_label[c.design]} & {c.J} & {c.labels} & {c.strength} & {c.M//c.n} & {ce("task_joint")} & {ce("hard_smd")} & {cv("linear_task")} & {cv("half_task")}'+r'\\')
lines += [r'\bottomrule\end{longtable}'];(ROOT/'table_coverage.tex').write_text('\n'.join(lines)+'\n')

lines=[r'\begin{longtable}{lrrrr}',
 r'\caption{Remaining coverage comparisons for every nonlinear cell (percent). Evaluation-only variance uses the same fitted task score; Prediction removes the instrument leakage penalty; IPW sets $q=0$. The raw-cue DML comparison is restricted to its conditional-IV design.}\label{tab:nonlinear_ablations}\\',
 r'\toprule Cell & Evaluation only & Prediction & IPW & DML cue\\\midrule\endfirsthead',
 r'\toprule Cell & Evaluation only & Prediction & IPW & DML cue\\\midrule\endhead']
for _,c in configs.iterrows():
 g=s[s.cell_id==c.cell_id].set_index('method')
 vals=[f'{100*g.loc[m,"cover"]:.1f}' if m in g.index else '--' for m in ['task_eval','prediction','task_ipw','dml_cue']]
 lines.append(c.cell_id+' & '+' & '.join(vals)+r'\\')
lines += [r'\bottomrule\end{longtable}'];(ROOT/'table_ablations.tex').write_text('\n'.join(lines)+'\n')

lines=[r'\begin{tabular}{llrrrrrrr}\toprule',r'Design & $M/n$ & Task & Hard & Linear & Half & Prediction & IPW & DML cue\\\midrule']
for design in ['iv','proxy']:
 for M in [5000,50000]:
  g=s[(s.design==design)&(s.J==16)&(s.labels==500)&(s.strength==3)&(s.M==M)&(s.selection==.6)&(s.proxy_reliability==.6)].set_index('method')
  vals=[f'{100*g.loc[m,"reject_false"]:.1f}' if m in g.index else '--' for m in ['task_joint','hard_smd','linear_task','half_task','prediction','task_ipw','dml_cue']]
  lines.append(design_label[design]+f' & {M//5000} & '+' & '.join(vals)+r'\\')
lines += [r'\bottomrule\end{tabular}'];(ROOT/'table_rejection.tex').write_text('\n'.join(lines)+'\n')

scale=ROOT/'scalability.csv'
if scale.exists():
 t=pd.read_csv(scale);lines=[r'\begin{tabular}{rrrrrr}\toprule',r'Raw coordinates & Features & $M$ & Median seconds [range] & Peak MiB & Moments MiB\\\midrule']
 for (J,M),g in t.groupby(['J','M']):
  times=g.seconds_total
  lines.append(f'{3*J} & {1+6*J} & {M:,} & {times.median():.2f} [{times.min():.2f}, {times.max():.2f}] & {g.peak_rss_mib.max():.1f} & {g.accumulator_bytes.max()/2**20:.3f}'+r'\\')
 lines += [r'\bottomrule\end{tabular}'];(ROOT/'table_scalability.tex').write_text('\n'.join(lines)+'\n')
print('Generated nonlinear figures and complete tables.')
