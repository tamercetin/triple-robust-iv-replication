"""Paper displays generated from complete application summaries."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/'summary.csv');ref=pd.read_csv(ROOT/'reference_diagnostics.csv')
names={'task_soft_linear':'Soft base','task_soft_nested':'Soft nested','hard_smd_nested':'Hard SMD','prediction_nested':'Prediction'}
def out(name,lines):(ROOT/name).write_text('\n'.join(lines)+'\n')
focus=df[(df.M==2000000)&(df.method=='task_soft_nested')]
lines=[r'\begin{tabular}{@{}llrrrrr@{}}\toprule',r'Outcome & $\eta$ & Labels & Gauss. $q$ & Gauss. $0$ & $B$ width $q$ & $G$ width $q$\\\midrule']
for outcome in ['conversion','visit']:
    for eta in [0.,.8]:
        for label in [1000,10000,100000]:
            g=focus[(focus.outcome==outcome)&(focus.eta==eta)&(focus.expected_labels==label)].set_index('augmentation')
            q,z=g.loc['learned'],g.loc['zero']
            lines.append(f'{outcome.title()} & {eta:.1f} & {label:,} & {100*q.gaussian_coverage:.1f} & {100*z.gaussian_coverage:.1f} & {q.bernstein_width_median:.3f} & {q.gaussian_width_median:.3f} '+r'\\')
lines += [r'\bottomrule\end{tabular}'];out('table_focus.tex',lines)
lines=[r'\begin{tabular}{@{}llrrrr@{}}\toprule',r'Outcome & Labels & $G_q$ range & $G_0$ range & Mean positives & Zero-pos. (\%)\\\midrule']
for outcome in ['conversion','visit']:
    for labels in [1000,10000,100000]:
        g=df[(df.outcome==outcome)&(df.expected_labels==labels)]
        q=g[g.augmentation=='learned'];z=g[g.augmentation=='zero']
        lines.append(f'{outcome.title()} & {labels:,} & {100*q.gaussian_coverage.min():.1f}--{100*q.gaussian_coverage.max():.1f} & {100*z.gaussian_coverage.min():.1f}--{100*z.gaussian_coverage.max():.1f} & {g.positives_mean.min():.1f}--{g.positives_mean.max():.1f} & {100*g.zero_positive_rate.min():.1f}--{100*g.zero_positive_rate.max():.1f} '+r'\\')
lines += [r'\bottomrule\end{tabular}'];out('table_ranges.tex',lines)
rr=ref[(ref.augmentation=='learned')&(ref.eta==0)&(ref.expected_labels==1000)]
lines=[r'\begin{tabular}{@{}llrrr@{}}\toprule',r'$M$ & Direction & Slope & Conversion root & Visit root\\\midrule']
for M in [200000,2000000]:
    for method in names:
        g=rr[(rr.M==M)&(rr.method==method)].set_index('outcome')
        lines.append(f'{M:,} & {names[method]} & {g.loc["conversion","slope"]:.6f} & {g.loc["conversion","reference_root"]:.5f} & {g.loc["visit","reference_root"]:.5f} '+r'\\')
lines += [r'\bottomrule\end{tabular}'];out('table_references.tex',lines)
# All 192 cells represented in 96 paired rows; both augmentation values shown.
lines=[r'{\scriptsize',r'\begin{longtable}{@{}rllrrrrrrr@{}}',r'\caption{Complete masking results. Coverage percentages; $B$ denotes Bernstein and $G$ Gaussian. Gaussian width is the median for learned $q$.}\label{tab:allcriteo}\\',
r'\toprule $M$/1000 & Direction & Outcome & $\eta$ & Labels & $B_q/B_0$ & $G_q$ & $G_0$ & $G_q$ width & $0$ fallback\\\midrule\endfirsthead',
r'\toprule $M$/1000 & Direction & Outcome & $\eta$ & Labels & $B_q/B_0$ & $G_q$ & $G_0$ & $G_q$ width & $0$ fallback\\\midrule\endhead',r'\bottomrule\endfoot']
for key,g in df.groupby(['M','method','outcome','eta','expected_labels'],sort=True):
    M,m,o,eta,labels=key;g=g.set_index('augmentation');q,z=g.loc['learned'],g.loc['zero']
    lines.append(f'{M//1000} & {names[m]} & {"Conv." if o=="conversion" else "Visit"} & {eta:.1f} & {labels:,} & {100*q.bernstein_coverage:.0f}/{100*z.bernstein_coverage:.0f} & {100*q.gaussian_coverage:.1f} & {100*z.gaussian_coverage:.1f} & {q.gaussian_width_median:.4f} & {100*z.gaussian_fallback_rate:.1f} '+r'\\')
lines += [r'\end{longtable}}'];out('table_all.tex',lines)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(9,6.4),sharex=True,sharey=True)
for i,outcome in enumerate(['conversion','visit']):
    for j,eta in enumerate([0.,.8]):
        ax=axes[i,j]
        for aug,color,marker,label in [('learned','#087f8c','o','Learned q'),('zero','#b64c3b','s','q = 0')]:
            g=focus[(focus.outcome==outcome)&(focus.eta==eta)&(focus.augmentation==aug)].sort_values('expected_labels')
            yy=100*g.gaussian_coverage.to_numpy();lo=100*g.gaussian_wilson_low.to_numpy();hi=100*g.gaussian_wilson_high.to_numpy()
            ax.errorbar(g.expected_labels,yy,yerr=[yy-lo,hi-yy],label=label,color=color,marker=marker,capsize=3,lw=1.4)
        ax.axhline(95,color='#3a3a3a',ls='--',lw=.9);ax.axhline(100,color='#b5b5b5',ls=':',lw=.8)
        ax.set_xscale('log');ax.set_title(f'{outcome.title()} | selection eta = {eta:.1f}',fontsize=10)
        ax.set_xticks([1000,10000,100000],['1,000','10,000','100,000']);ax.set_ylim(80,101.5);ax.grid(axis='y',alpha=.15)
        if j==0:ax.set_ylabel('Gaussian coverage (%)')
        if i==1:ax.set_xlabel('Expected observed labels')
axes[0,0].legend(frameon=False,loc='lower right',fontsize=9)
fig.suptitle('Rare positive outcomes limit Gaussian mask inference',fontsize=13,y=.99)
fig.text(.5,.01,'Soft nested direction; M = 2,000,000; 1,000 matched remasks. Bars: pointwise 95% Wilson intervals.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.035,1,.965));fig.savefig(ROOT/'coverage.pdf',bbox_inches='tight');fig.savefig(ROOT/'coverage.png',dpi=160,bbox_inches='tight')
plt.close(fig)
