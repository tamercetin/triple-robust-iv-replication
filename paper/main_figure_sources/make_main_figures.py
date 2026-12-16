#!/usr/bin/env python3
"""Typography-only redraw of main Figures 4--6 from archived plotting records.

No simulation, fitting, aggregation, quantile estimation, or density estimation.
Run from any directory; outputs replace only ../figures/fig0[123]_*.pdf.
The archived data and original plotting scripts remain unchanged.
"""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, PercentFormatter, LogLocator

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FIG = ROOT.parent / 'figures'
PREVIEW = ROOT / 'previews'
PREVIEW.mkdir(exist_ok=True)
BLACK, GRAY = '#171717', '#707070'
ORDER = ['B0','B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
METHODS = ['joint','sequential']
STYLE = {'joint':dict(color=BLACK,marker='o',mfc=BLACK,mec=BLACK),
         'sequential':dict(color=GRAY,marker='s',mfc='white',mec=GRAY)}
ALLOCATIONS = [('balanced','Balanced allocation','-'),
               ('training_rich','Additional training',(0,(5,2.3)))]
X_VALUES = np.array([2000.,8000.,32000.,128000.,512000.,2048000.])
plt.rcParams.update({
 'font.family':'serif','font.serif':['STIXGeneral'],'mathtext.fontset':'stix',
 'font.size':11.4,'axes.titlesize':12,'axes.labelsize':11.4,
 'xtick.labelsize':11.4,'ytick.labelsize':11.4,'legend.fontsize':11.4,
 'axes.linewidth':.65,'lines.linewidth':1.35,'lines.markersize':4,
 'xtick.major.width':.6,'ytick.major.width':.6,'xtick.minor.width':.4,
 'ytick.minor.width':.4,'pdf.fonttype':42,'ps.fonttype':42,
 'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
 'text.color':BLACK,'axes.labelcolor':BLACK,'xtick.color':BLACK,'ytick.color':BLACK,
})

# Reject an accidental change to a numerical source before plotting.
for rec in json.loads((ROOT/'input_provenance.json').read_text()):
    assert hashlib.sha256((ROOT/rec['local_path']).read_bytes()).hexdigest()==rec['sha256']


def human(x,pos=None):
    if abs(x)>=1e6:return f'{x/1e6:g}m'
    if abs(x)>=1e3:return f'{x/1e3:g}k'
    return f'{x:g}'


def clean(ax,grid='y'):
    for side in ['top','right']:ax.spines[side].set_visible(False)
    for side in ['bottom','left']:ax.spines[side].set_color('#777777')
    ax.set_axisbelow(True);ax.grid(axis=grid,color='#e5e5e5',lw=.5)
    ax.tick_params(which='major',length=3,pad=3)


def x_axis(ax,dense=False):
    ax.set_xscale('log');ax.set_xlim(X_VALUES[0]/1.24,X_VALUES[-1]*1.24)
    ax.xaxis.set_major_locator(FixedLocator(X_VALUES if dense else X_VALUES[[0,2,5]]))
    ax.xaxis.set_major_formatter(FuncFormatter(human))
    ax.xaxis.set_minor_locator(FixedLocator(X_VALUES));ax.xaxis.set_minor_formatter(NullFormatter())


def y_log(ax):
    ax.set_yscale('log');ax.yaxis.set_major_locator(LogLocator(base=10,numticks=4))
    ax.yaxis.set_minor_formatter(NullFormatter())


def method_handles():
    return [Line2D([0],[0],label=('Joint' if m=='joint' else 'Sequential'),ls='None',
                  marker=s['marker'],mfc=s['mfc'],mec=s['mec'],color=s['color'])
            for m,s in STYLE.items()]


def curve(ax,x,y,method,line,lo=None,hi=None,band=False):
    s=STYLE[method]
    if lo is not None:
        if band:ax.fill_between(x,lo,hi,color=s['color'],alpha=.085,linewidth=0,zorder=1)
        ax.errorbar(x,y,yerr=np.vstack([y-lo,hi-y]),color=s['color'],ls=line,
                    marker=s['marker'],mfc=s['mfc'],mec=s['mec'],mew=.8,
                    capsize=2,elinewidth=.6,zorder=3)
    else:
        ax.plot(x,y,color=s['color'],ls=line,marker=s['marker'],mfc=s['mfc'],
                mec=s['mec'],mew=.8,zorder=3)


def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'))
    fig.savefig(PREVIEW/(name+'.png'),dpi=150)
    plt.close(fig)


def inference():
    data=pd.read_csv(DATA/'fig01_plot_data.csv')
    fig,axs=plt.subplots(3,2,figsize=(7.2,7.4),sharex=True,sharey='row')
    fig.subplots_adjust(left=.15,right=.975,bottom=.13,top=.82,wspace=.20,hspace=.24)
    for col,(alloc,title,line) in enumerate(ALLOCATIONS):
        for method in METHODS:
            d=data[(data.plotted_allocation==alloc)&(data.method==method)].sort_values('ell')
            assert d.ell.tolist()==list(range(6))
            x=d.expected_evaluation_labels.to_numpy()
            curve(axs[0,col],x,d.coverage.to_numpy(),method,line,
                  d.coverage_wilson_lower.to_numpy(),d.coverage_wilson_upper.to_numpy())
            curve(axs[1,col],x,d.standardized_population_bias_rms.to_numpy(),method,line,
                  d.bias_rms_mc_lower.to_numpy(),d.bias_rms_mc_upper.to_numpy(),True)
            curve(axs[2,col],x,d.median_diameter_unconditional.to_numpy(),method,line)
        axs[0,col].axhline(.95,color='.35',ls=(0,(1.7,2.2)),lw=.75,zorder=0)
        axs[0,col].set_ylim(.70,1.005);axs[0,col].set_yticks([.70,.80,.90,1.00])
        axs[0,col].yaxis.set_major_formatter(PercentFormatter(1,0))
        axs[1,col].set_ylim(.0045,2.1);y_log(axs[1,col])
        axs[2,col].set_ylim(.012,.5);y_log(axs[2,col])
        for row in range(3):
            clean(axs[row,col]);x_axis(axs[row,col],True)
            axs[row,col].text(.025 if row==0 else .975,.955,chr(65+row*2+col),
                transform=axs[row,col].transAxes,va='top',ha='left' if row==0 else 'right',
                weight='bold',fontsize=11.4)
        axs[0,col].set_title(title,pad=11)
        for lab in axs[2,col].get_xticklabels():
            lab.set_rotation(35);lab.set_ha('right');lab.set_rotation_mode('anchor')
    axs[0,0].set_ylabel('Unconditional\ncoverage')
    axs[1,0].set_ylabel('Standardized\npopulation bias\n(root mean square)')
    axs[2,0].set_ylabel('Unconditional median\ndiameter')
    fig.supxlabel('Expected number of observed evaluation outcomes',y=.025,fontsize=11.4)
    handles=method_handles()+[Line2D([0],[0],color='.35',ls=(0,(1.7,2.2)),lw=.75,label='95% nominal coverage')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.992),ncol=3,frameon=False,
               handlelength=1.8,columnspacing=1.2)
    fig.text(.55,.923,'Each training block: '+r'$n_T=n_E$'+' (balanced);',ha='center',fontsize=11.4)
    fig.text(.55,.884,r'$n_T\simeq20{,}000(n_E/20{,}000)^{5/4}$'+' (additional)',ha='center',fontsize=11.4)
    save(fig,'fig01_inference')


def learning():
    data=pd.read_csv(DATA/'fig02_plot_data.csv')
    metrics=[('relative_instrument_error_limit','Relative instrument\nerror',False),
             ('normalized_conditional_residual','Conditional moment\nerror',False),
             ('normalized_recovery_residual','Recovery\nresidual',False),
             ('rW','Calibration\nerror',True),('eH','Bridge-contrast\nerror',True),
             ('minimum_norm_weight_error','Weight error\n(calibration target)',True)]
    fig,axs=plt.subplots(2,3,figsize=(7.2,6.3),sharex=True)
    fig.subplots_adjust(left=.11,right=.965,bottom=.125,top=.79,hspace=.43,wspace=.39)
    for k,(ax,(metric,title,common)) in enumerate(zip(axs.flat,metrics)):
        for alloc,alabel,line in ALLOCATIONS:
            for method in ['joint'] if common else METHODS:
                d=data[(data.metric==metric)&(data.plotted_allocation==alloc)&(data.method==method)].sort_values('ell')
                assert d.ell.tolist()==list(range(6))
                curve(ax,d.expected_evaluation_labels.to_numpy(),d.rms.to_numpy(),method,line,
                      d.mc_lower.to_numpy(),d.mc_upper.to_numpy(),True)
        ax.set_title(f'{chr(65+k)}  {title}',loc='left',pad=10,fontsize=11.4)
        clean(ax);x_axis(ax);y_log(ax)
        if common:ax.text(.98,.97,'Shared fits',transform=ax.transAxes,ha='right',va='top',fontsize=11.4,color=GRAY)
    fig.supylabel('Root mean square across successful fits',x=.019,fontsize=11.4)
    fig.supxlabel('Expected number of observed evaluation outcomes',y=.025,fontsize=11.4)
    handles=method_handles()+[Line2D([0],[0],color=BLACK,ls=line,label=title) for _,title,line in ALLOCATIONS]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.995),ncol=2,frameon=False,
               handlelength=2.6,columnspacing=1.8)
    save(fig,'fig02_learning')


def distributions():
    observations=pd.read_csv(DATA/'fig03_observations.csv')
    quantiles=pd.read_csv(DATA/'fig03_quantiles.csv')
    densities=pd.read_csv(DATA/'fig03_kernel_densities.csv')
    original_audit=json.loads((DATA/'fig03_fig05_audit.json').read_text())['fig03']
    metrics=[('standardized_population_bias','A','Standardized population bias',
              r'$\sqrt{n_E}\,b_{\widehat\eta}/\sqrt{V_{\widehat\eta}}$',0.),
             ('variance_ratio','B','Conditional variance accuracy',r'$\widehat V/V_{\widehat\eta}$',1.)]
    fig,axes=plt.subplots(1,2,figsize=(7.2,6.9),sharey=True)
    fig.subplots_adjust(left=.085,right=.985,bottom=.235,top=.835,wspace=.27)
    fig.suptitle('Distributions of fitted bias and variance accuracy',x=.085,y=.98,ha='left',fontsize=13,fontweight='semibold')
    legend=[Patch(facecolor=BLACK,edgecolor=BLACK,alpha=.72,label='Joint: upper half'),
            Patch(facecolor='#b6b6b6',edgecolor=GRAY,label='Sequential: lower half')]
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.075,.94),ncol=2,frameon=False,handlelength=1.5,columnspacing=2.)
    for ax,(metric,letter,title,xlabel,reference) in zip(axes,metrics):
        xmin,xmax=original_audit['x_limits'][metric]
        ax.axvline(reference,color='#949494',lw=.8,ls=(0,(3,3)),zorder=0)
        ax.axhspan(5.5,10.5,facecolor='#f6f6f6',zorder=-1)
        ax.axhline(5.5,color='#b5b5b5',lw=.65,zorder=0)
        for row,cell in enumerate(ORDER):
            for method in METHODS:
                choose=lambda d:d[(d.metric==metric)&(d.cell_id==cell)&(d.method==method)]
                values=choose(observations).value.to_numpy()
                q=choose(quantiles).iloc[0];den=choose(densities)
                assert len(values)==int(q.successes)==(987 if cell=='B0' else 1000)
                assert xmin<=values.min()<=values.max()<=xmax
                side=-1 if method=='joint' else 1
                shade,edge=(BLACK,BLACK) if method=='joint' else ('#b6b6b6',GRAY)
                ax.fill_between(den.grid_x.to_numpy(),row,row+side*den.half_height.to_numpy(),
                    facecolor=shade,edgecolor=edge,lw=.5,alpha=.72 if method=='joint' else .86,zorder=2)
                off=row+side*.115
                ax.plot([q.q05,q.q95],[off,off],color=edge,lw=1.2,zorder=5)
                ax.plot([q.q05,q.q95],[off,off],color=edge,marker='|',markersize=4,ls='none',mew=.65,zorder=5)
                ax.plot(q['median'],off,marker='o' if method=='joint' else 's',ms=3.3,mec=edge,
                    mfc=edge if method=='joint' else 'white',mew=.7,ls='none',zorder=7)
                tails=values[(values<q.q05)|(values>q.q95)]
                ax.plot(tails,np.full(len(tails),off),ls='none',marker='|',ms=2.4,mew=.4,color=edge,alpha=.5,zorder=4)
        ax.set_xlim(xmin,xmax);ax.set_ylim(10.55,-.55);ax.set_yticks(range(len(ORDER)),ORDER)
        ax.set_xlabel(xlabel,labelpad=8)
        ax.set_title(f'{letter}  {title}',loc='left',pad=10,fontsize=11.4)
        clean(ax,'x');ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,pad=6,labelleft=True)
    axes[0].set_xticks([-3,-2,-1,0,1,2,3]);axes[1].set_xticks([.6,.8,1.,1.2,1.4])
    fig.text(.085,.111,'Symbols: medians. Bars: empirical 5th–95th percentiles.',fontsize=11.4,ha='left')
    fig.text(.085,.078,'Ticks: every tail observation. Shading separates R from B.',fontsize=11.4,ha='left')
    fig.text(.085,.045,'Successful fits only: B0, 987 per method; all other cells, 1,000.',fontsize=11.4,ha='left')
    save(fig,'fig03_distributions')


if __name__=='__main__':
    inference();learning();distributions()
    print('Rebuilt Figures 4--6 from unchanged archived plotting records.')
