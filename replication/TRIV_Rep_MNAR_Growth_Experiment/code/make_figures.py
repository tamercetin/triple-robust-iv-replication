#!/usr/bin/env python3
"""Journal-style grayscale figures from the frozen growth-study summary.

This script reads aggregate results only. It does not run or alter estimators,
replication-level records, or the prespecified experiment.
"""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, PercentFormatter
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'results/summary.csv'
DEST = ROOT/'figures'

plt.rcParams.update({
    'font.family':'serif', 'font.serif':['DejaVu Serif'], 'font.size':9,
    'axes.titlesize':10, 'axes.labelsize':9, 'xtick.labelsize':9,
    'ytick.labelsize':9, 'legend.fontsize':9, 'axes.linewidth':.65,
    'lines.linewidth':1.15, 'lines.markersize':4.4,
    'pdf.fonttype':42, 'ps.fonttype':42, 'savefig.facecolor':'white',
    'mathtext.fontset':'dejavuserif',
})
METHODS = [('joint', 'Joint', 'black', '-', 'o'),
           ('sequential', 'Sequential', '.48', '--', 's')]
ALLOCATIONS = [('balanced', 'Balanced training'),
               ('training_rich', 'Additional training')]


def subset(frame, allocation, method):
    result = frame[(frame.method == method)&frame.allocation.isin([allocation, 'shared_baseline'])].copy()
    result = result.sort_values('nE')
    assert len(result) == 6 and result.ell.tolist() == list(range(6))
    return result


def style(ax, logy=False):
    ax.set_xscale('log')
    if logy: ax.set_yscale('log')
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', width=.6, length=3.5)
    ax.tick_params(axis='both', which='minor', width=.4, length=2)
    ax.grid(axis='y', which='major', color='.88', linewidth=.45)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=[2, 5]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(1500, 2.7e6)
    if logy:
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
        ax.yaxis.set_minor_formatter(NullFormatter())


def save(fig, name):
    fig.savefig(DEST/f'{name}.pdf', metadata={'Title':name.replace('_', ' ').title(),
                  'Subject':'Fixed-DGP MNAR growth experiment; black and gray only'})
    fig.savefig(DEST/f'{name}.png', dpi=220)
    plt.close(fig)


def inference(frame):
    fig, axs = plt.subplots(3, 2, figsize=(7, 7.5), sharex=True, sharey='row')
    fig.subplots_adjust(left=.125, right=.98, bottom=.10, top=.89, hspace=.23, wspace=.18)
    for col, (allocation, title) in enumerate(ALLOCATIONS):
        axs[0, col].set_title(title, pad=9, fontweight='normal')
        for method, label, color, line, marker in METHODS:
            d = subset(frame, allocation, method); x=.1*d.nE.to_numpy()
            cov=d.coverage.to_numpy()
            axs[0, col].errorbar(x, cov,
                yerr=np.vstack([cov-d.coverage_wilson_lower.to_numpy(),d.coverage_wilson_upper.to_numpy()-cov]),
                color=color, ls=line, marker=marker, markerfacecolor='white',
                markeredgewidth=.9, capsize=2.2, elinewidth=.65, label=label)
            for row, metric in [(1,'standardized_population_bias_rms'),(2,'median_diameter_unconditional')]:
                y=d[metric].to_numpy()
                if np.any(~np.isfinite(y)) or np.any(y <= 0):
                    raise ValueError(f'Explicit infinite/zero-value annotation needed: {metric}')
                axs[row, col].plot(x,y,color=color,ls=line,marker=marker,
                    markerfacecolor='white',markeredgewidth=.9)
        axs[0,col].axhline(.95, color='.32', linewidth=.7, linestyle=(0,(2,2)), zorder=0)
        axs[0,col].set_ylim(.70,1.005)
        axs[0,col].set_yticks([.70,.80,.90,1.00])
        axs[0,col].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axs[1,col].set_ylim(.0045,2.1)
        axs[2,col].set_ylim(.012,.5)
        for row in range(3): style(axs[row,col], row>0)
        axs[2,col].set_xlabel('Expected observed evaluation outcomes')
    axs[0,0].set_ylabel('Unconditional coverage')
    axs[1,0].set_ylabel('Standardized population bias\n(root mean square)')
    axs[2,0].set_ylabel('Unconditional median diameter')
    handles=[Line2D([0],[0],color=c,ls=l,marker=m,markerfacecolor='white',label=lab)
             for _,lab,c,l,m in METHODS]
    handles.append(Line2D([0],[0],color='.32',ls=(0,(2,2)),lw=.7,label='Nominal coverage: 95%'))
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.54,.99),
               ncol=3, frameon=False, columnspacing=1.7, handlelength=2.4)
    save(fig,'inference_growth')


def learning(frame):
    """Four distinct diagnostics; each panel reports both fixed allocations."""
    fig, axs = plt.subplots(2,2,figsize=(7,6.3),sharex=True)
    fig.subplots_adjust(left=.13,right=.98,bottom=.12,top=.86,hspace=.30,wspace=.29)
    configs=[('normalized_instrument_error_limit_rms','Instrument direction error'),
             ('normalized_conditional_residual_rms','Conditional moment residual'),
             ('normalized_recovery_residual_rms','Recovery residual')]
    # Method retains black/gray and circle/square; line pattern encodes allocation.
    lines={('joint','balanced'):'-',('sequential','balanced'):'--',
           ('joint','training_rich'):(0,(1.2,1.7)),('sequential','training_rich'):(0,(5,1.6,1,1.6))}
    for ax,(metric,title) in zip(axs.flat,configs):
        for allocation,_ in ALLOCATIONS:
            for method,label,color,_,marker in METHODS:
                d=subset(frame,allocation,method)
                ax.plot(.1*d.nE,d[metric], color=color, ls=lines[(method,allocation)],
                        marker=marker,markerfacecolor='white',markeredgewidth=.8)
        ax.set_title(title,pad=7); style(ax,True); ax.set_ylabel('Root mean square')
    ax=axs[1,1]
    for allocation,_ in ALLOCATIONS:
        d=subset(frame,allocation,'joint')
        # Common nuisance fits are identical between the two estimators.
        for metric,label,color,marker in [('rW_rms','Calibration','black','D'),('eH_rms','Bridge contrast','.48','^')]:
            ax.plot(.1*d.nE,d[metric],color=color,
                    ls='-' if allocation=='balanced' else (0,(1.2,1.7)),
                    marker=marker,markerfacecolor='white',markeredgewidth=.8,label=label)
    ax.set_title('Common nuisance errors',pad=7);style(ax,True);ax.set_ylabel('Root mean square')
    handles=[Line2D([0],[0],color='black',marker='D',ls='',markerfacecolor='white',label='Calibration'),
             Line2D([0],[0],color='.48',marker='^',ls='',markerfacecolor='white',label='Bridge contrast')]
    ax.legend(handles=handles,loc='upper right',frameon=False,handletextpad=.4)
    for ax in axs[1]:ax.set_xlabel('Expected observed evaluation outcomes')
    handles=[]
    for allocation,alabel in ALLOCATIONS:
        for method,label,color,_,marker in METHODS:
            handles.append(Line2D([0],[0],color=color,ls=lines[(method,allocation)],marker=marker,
                           markerfacecolor='white',label=f'{label}: {alabel.lower()}'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.995),ncol=2,
               frameon=False,columnspacing=2.,handlelength=3.2)
    save(fig,'learning_errors')


def main():
    frame=pd.read_csv(SOURCE)
    assert len(frame)==22 and (frame.replications==1000).all()
    DEST.mkdir(parents=True,exist_ok=True)
    inference(frame); learning(frame)
    (DEST/'CAPTIONS.md').write_text('''# Figure captions\n\n## inference_growth.pdf\n\n**Inference with increasing observed-outcome information.** Each configuration uses 1,000 independent Monte Carlo replications of the same correctly specified MNAR data-generating process. Columns distinguish balanced allocation, with all three training record counts equal to the evaluation count, from additional training, with each training count equal to round[20,000 (nE/20,000)^(5/4)]. The horizontal axis is 0.1 nE, the expected number of observed evaluation outcomes. Black solid circles denote joint estimation; gray dashed squares denote matched sequential estimation. The first allocation point is the same set of replications in both columns, not independent evidence. Top: unconditional coverage, including whole-line returns after prescribed fitting failures; error bars are pointwise 95% Wilson Monte Carlo intervals and the dotted reference is 95% nominal coverage. Middle: root mean squared standardized population-moment bias, computed among successful fits using the exact conditional evaluation influence-function variance. Bottom: median confidence-set diameter over every replication, retaining infinity for unbounded sets and assigning diameter zero to an empty set. All displayed medians are finite. The vertical axes in the lower two rows are logarithmic.\n\n## learning_errors.pdf\n\n**Estimation errors along the fixed MNAR information sequences.** All panels show root mean squared errors among successful fits. The horizontal axis is the expected observed evaluation count; both axes are logarithmic. In the first three panels, black circles denote joint estimation and gray squares denote sequential estimation. Solid (joint) and dashed (sequential) lines show balanced training; dotted (joint) and dash-dotted (sequential) lines show additional training. Upper left: L2 distance between unit-norm fitted and estimator-specific limiting instrument functions; population targets differ between the estimators. Upper right: conditional moment residual divided by the fitted instrument's L2 norm. Lower left: adjoint recovery residual divided by the same norm. Lower right: calibration residual (black diamonds) and bridge-contrast error (gray triangles), which are common to both estimators; solid and dotted lines indicate balanced and additional training, respectively. The common baseline is shared across allocations. No physical-weight consistency requirement is imposed, and no outcomes or population diagnostics are used to select tuning.\n''')
    (DEST/'figure_metadata.json').write_text(json.dumps(dict(source='results/summary.csv',
          source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
          figures=['inference_growth.pdf','inference_growth.png','learning_errors.pdf','learning_errors.png'],
          color='black and gray only', base_font_points=9, log_tick_exponent_points=6.3),indent=2))
    print('Created inference_growth.pdf/png, learning_errors.pdf/png, CAPTIONS.md, figure_metadata.json')

if __name__=='__main__':main()
