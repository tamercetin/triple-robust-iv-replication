#!/usr/bin/env python3
"""Re-export main Figures 3 and 7 as vector PDFs from exact archived summaries.

The filters, plotted estimates, and uncertainty endpoints are those in the
archived plotting code. Only layout, typography, grayscale styling and labels
are adapted to the manuscript's current presentation. No estimation is run.
"""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
OUT=HERE.parent.parent/'figures'
PREV=HERE/'previews';PREV.mkdir(exist_ok=True)
plt.rcParams.update({
    'font.family':'DejaVu Serif','font.size':9.6,'axes.labelsize':9.6,
    'axes.titlesize':9.6,'xtick.labelsize':9.6,'ytick.labelsize':9.6,
    'legend.fontsize':9.6,'pdf.fonttype':42,'ps.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,
    'lines.linewidth':1.0,'axes.unicode_minus':True,'path.simplify':False,
})
records={}
def save(fig,name,meta):
    fig.savefig(OUT/(name+'.pdf'),metadata={
        'Title':meta['title'],'Author':'TRIV-Rep figure reproduction',
        'Subject':'Vector re-export of archived summaries; no new simulations'})
    fig.savefig(PREV/(name+'.png'),dpi=180)
    plt.close(fig);records[name]=meta

def style(ax):
    ax.grid(axis='y',color='.90',lw=.45)
    ax.tick_params(length=3,pad=3)

# Figure 3. Exact archived alignment means and 1.96*MCSE error bars.
s=pd.read_csv(DATA/'nonlinear_summary.csv')
ceilings=json.loads((DATA/'nonlinear_population_ceilings.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(6,4.8),sharex=True,sharey=True)
fig.subplots_adjust(left=.12,right=.985,bottom=.115,top=.875,hspace=.38,wspace=.18)
plot=[]
for row,design in enumerate(['iv','proxy']):
    for col,labels in enumerate([100,500]):
        ax=axes[row,col];cp=ceilings[design];x=[33,65,97]
        ax.plot(x,[cp['linear_ceiling'],cp['half_ceiling'],cp['full_ceiling']],
                color='.70',ls=':',marker='+',lw=1,ms=5,label='Population ceiling')
        for M,color,marker,ls in [(5000,'.5','s','--'),(50000,'.05','o','-')]:
            g=s[(s.design==design)&(s.labels==labels)&(s.J==16)&(s.M==M)&
                (s.strength==3)&(s.selection==.6)&(s.proxy_reliability==.6)].set_index('method')
            v=g.loc[['linear_task','half_task','task_joint']]
            assert len(v)==3
            ax.errorbar(x,v.mean_alignment,yerr=1.96*v.alignment_mcse,color=color,
                        marker=marker,ls=ls,lw=1,ms=3.5,capsize=2,
                        mfc='white' if M==5000 else color,label=f'M/n = {M//5000}')
            for dimension,(_,r) in zip(x,v.iterrows()):
                plot.append({'design':design,'labels':labels,'M':M,'dimension':dimension,
                             'mean_alignment':float(r.mean_alignment),'alignment_mcse':float(r.alignment_mcse)})
        ax.set_ylim(0,1.03);ax.set_xticks(x);ax.set_yticks([0,.25,.5,.75,1]);style(ax)
        ax.set_title(f'({chr(97+row*2+col)}) '+('Conditional IV' if design=='iv' else 'Latent proxy')+f'; {labels} labels',loc='left',pad=7)
        if col==0:ax.set_ylabel('Mean squared alignment')
        if row==1:ax.set_xlabel('Instrument dictionary dimension')
handles=[Line2D([0],[0],color='.70',ls=':',marker='+',label='Population ceiling'),
         Line2D([0],[0],color='.5',ls='--',marker='s',mfc='white',ms=3.5,label='M/n = 1'),
         Line2D([0],[0],color='.05',ls='-',marker='o',ms=3.5,label='M/n = 10')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.997),ncol=3,
           frameon=False,columnspacing=1.0,handlelength=1.6,handletextpad=.45)
save(fig,'mar_instrument_alignment',{'title':'Instrument alignment under fixed observed-outcome budgets',
    'source':'nonlinear_summary.csv and nonlinear_population_ceilings.json','records':plot,
    'population_ceilings':ceilings,'error_bars':'Mean +/- 1.96 archived Monte Carlo standard errors',
    'source_filters':'design in {iv,proxy}, labels in {100,500}, J=16, M in {5000,50000}, strength=3, selection=.6, proxy_reliability=.6',
    'all_original_panels_and_series_retained':True})

# Figure 7. Exact archived Gaussian coverages and Wilson endpoints.
s=pd.read_csv(DATA/'application_summary.csv')
focus=s[(s.M==2000000)&(s.method=='task_soft_nested')]
fig,axes=plt.subplots(2,2,figsize=(6,4.8),sharex=True,sharey=True)
fig.subplots_adjust(left=.12,right=.985,bottom=.12,top=.88,hspace=.37,wspace=.18)
plot=[]
for i,outcome in enumerate(['conversion','visit']):
    for j,eta in enumerate([0.,.8]):
        ax=axes[i,j]
        for aug,color,marker,label,ls in [('learned','.05','o','Learned q','-'),('zero','.5','s','q = 0','--')]:
            g=focus[(focus.outcome==outcome)&(focus.eta==eta)&(focus.augmentation==aug)].sort_values('expected_labels')
            assert len(g)==3
            yy=100*g.gaussian_coverage.to_numpy();lo=100*g.gaussian_wilson_low.to_numpy();hi=100*g.gaussian_wilson_high.to_numpy()
            ax.errorbar(g.expected_labels,yy,yerr=[yy-lo,hi-yy],label=label,color=color,
                        marker=marker,ls=ls,capsize=2.2,lw=1,ms=3.5,mfc='white' if aug=='zero' else color)
            for _,r in g.iterrows():
                plot.append({'outcome':outcome,'eta':eta,'augmentation':aug,
                             'expected_labels':int(r.expected_labels),'gaussian_coverage':float(r.gaussian_coverage),
                             'gaussian_wilson_low':float(r.gaussian_wilson_low),'gaussian_wilson_high':float(r.gaussian_wilson_high)})
        ax.axhline(95,color='.4',ls='--',lw=.7);ax.axhline(100,color='.7',ls=':',lw=.7)
        ax.set_xscale('log');ax.minorticks_off()
        ax.set_title(f'({chr(97+i*2+j)}) {outcome.title()}; '+r'$\eta$'+f' = {eta:.1f}',loc='left',pad=7)
        ax.set_xticks([1000,10000,100000],['1,000','10,000','100,000'])
        ax.set_xlim(650,230000)
        ax.set_ylim(80,101.5);ax.set_yticks([80,85,90,95,100]);style(ax)
        if j==0:ax.set_ylabel('Gaussian coverage (%)')
        if i==1:ax.set_xlabel('Expected observed labels')
handles=[Line2D([0],[0],color='.05',ls='-',marker='o',ms=3.5,label='Learned q'),
         Line2D([0],[0],color='.5',ls='--',marker='s',ms=3.5,mfc='white',label='q = 0')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.997),ncol=2,
           frameon=False,columnspacing=1.5,handlelength=1.8,handletextpad=.45)
save(fig,'public_release_conditional_coverage',{'title':'Conditional public-release Gaussian coverage',
    'source':'application_summary.csv','records':plot,'M':2000000,'method':'task_soft_nested',
    'error_bars':'Archived pointwise 95% Wilson confidence limits; 1000 matched remasks',
    'source_filters':'outcome in {conversion,visit}, eta in {0,.8}, augmentation in {learned,zero}',
    'all_original_panels_and_series_retained':True})

manifest={'font_points_minimum':9.6,'canvas_width_inches':6,
          'inclusion_width_fraction':.96,'minimum_final_font_points':9.6*.96,
          'no_simulation_or_estimation':True,'figures':records,
          'inputs':{p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in sorted(DATA.iterdir())}}
(HERE/'figure_provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'written':list(records),'minimum_final_font_points':9.6*.96},indent=2))
