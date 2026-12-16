#!/usr/bin/env python3
"""Publication plots of completed, frozen MNAR growth results (no simulation)."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, PercentFormatter, LogLocator
import plot_style as style

ALLOCATIONS = [('balanced', 'Balanced allocation', '-'),
               ('training_rich', 'Additional training', (0, (5, 2.3)))]
X_VALUES = np.array([2000., 8000., 32000., 128000., 512000., 2048000.])
EXPORT = style.ROOT/'data'
Z = 1.959963984540054


def rows(summary, allocation, method):
    d = summary[(summary['method']==method)&summary['allocation'].isin([allocation,'shared_baseline'])].copy()
    d = d.sort_values('ell')
    assert d['ell'].tolist()==list(range(6))
    d['plotted_allocation']=allocation
    d['expected_evaluation_labels']=.1*d['nE']
    d['shared_baseline']=d['cell_id'].eq('B0')
    return d


def x_axis(ax, dense=False):
    ax.set_xscale('log')
    ax.set_xlim(X_VALUES[0]/1.24, X_VALUES[-1]*1.24)
    values = X_VALUES if dense else X_VALUES[[0,2,5]]
    ax.xaxis.set_major_locator(FixedLocator(values))
    ax.xaxis.set_major_formatter(FuncFormatter(style.human))
    ax.xaxis.set_minor_locator(FixedLocator(X_VALUES))
    ax.xaxis.set_minor_formatter(NullFormatter())


def y_log(ax):
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=4))
    ax.yaxis.set_minor_formatter(NullFormatter())


def plot_estimate(ax,d,metric,method,linestyle,uncertainty=None,band=False):
    s=style.STYLE[method]; x=d.expected_evaluation_labels.to_numpy(); y=d[metric].to_numpy()
    if np.any(~np.isfinite(y)) or np.any(y<=0):
        raise ValueError(f'An explicit nonfinite/nonpositive plotting rule is required for {metric}')
    if uncertainty:
        se=d[uncertainty].to_numpy(); lo=y-Z*se; hi=y+Z*se
        if np.any(lo<=0):raise ValueError('Log-axis Monte Carlo interval reaches zero; annotate explicitly')
        if band: ax.fill_between(x,lo,hi,color=s['color'],alpha=.085,linewidth=0,zorder=1)
        ax.errorbar(x,y,yerr=Z*se, color=s['color'],ls=linestyle,marker=s['marker'],
                    mfc=s['mfc'],mec=s['mec'],mew=.8,capsize=2,elinewidth=.6,zorder=3)
    else:
        ax.plot(x,y,color=s['color'],ls=linestyle,marker=s['marker'],mfc=s['mfc'],
                mec=s['mec'],mew=.8,zorder=3)


def method_handles():
    return [Line2D([0],[0],label=('Joint' if m=='joint' else 'Sequential'),ls='None',
                    marker=s['marker'],mfc=s['mfc'],mec=s['mec'],color=s['color'])
            for m,s in style.STYLE.items()]


def make_inference(summary):
    fig,axs=plt.subplots(3,2,figsize=(7.2,7.0),sharex=True,sharey='row')
    fig.subplots_adjust(left=.12,right=.975,bottom=.105,top=.855,wspace=.18,hspace=.22)
    for col,(allocation,title,line) in enumerate(ALLOCATIONS):
        for method in style.METHODS:
            d=rows(summary,allocation,method);s=style.STYLE[method]
            cov=d.coverage.to_numpy();x=d.expected_evaluation_labels.to_numpy()
            axs[0,col].errorbar(x,cov,yerr=np.vstack([cov-d.coverage_wilson_lower,
                d.coverage_wilson_upper-cov]),color=s['color'],ls=line,marker=s['marker'],
                mfc=s['mfc'],mec=s['mec'],mew=.8,capsize=2,elinewidth=.65,zorder=3)
            plot_estimate(axs[1,col],d,'standardized_population_bias_rms',method,line,
                          'standardized_population_bias_rms_mcse',band=True)
            plot_estimate(axs[2,col],d,'median_diameter_unconditional',method,line)
        axs[0,col].axhline(.95,color='.35',ls=(0,(1.7,2.2)),lw=.75,zorder=0)
        axs[0,col].set_ylim(.70,1.005);axs[0,col].set_yticks([.70,.80,.90,1.00])
        axs[0,col].yaxis.set_major_formatter(PercentFormatter(1,0))
        axs[1,col].set_ylim(.0045,2.1);y_log(axs[1,col])
        axs[2,col].set_ylim(.012,.5);y_log(axs[2,col])
        for row in range(3):
            style.clean(axs[row,col]);x_axis(axs[row,col],dense=True)
            axs[row,col].text(.025 if row==0 else .975,.955,chr(65+row*2+col),transform=axs[row,col].transAxes,
                             va='top',ha='left' if row==0 else 'right',weight='bold',fontsize=10)
        axs[0,col].set_title(title,pad=10)
    axs[0,0].set_ylabel('Unconditional coverage')
    axs[1,0].set_ylabel('Standardized population bias\n(root mean square)')
    axs[2,0].set_ylabel('Unconditional median diameter')
    fig.supxlabel('Expected number of observed evaluation outcomes',y=.035,fontsize=10)
    handles=method_handles()+[Line2D([0],[0],color='.35',ls=(0,(1.7,2.2)),lw=.75,label='95% nominal coverage')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.985),ncol=3,frameon=False,
               handlelength=2.0,columnspacing=2.2)
    fig.text(.55,.919,'Each training block:  '+r'$n_T=n_E$'+'  (balanced);  '+
             r'$n_T\simeq20{,}000(n_E/20{,}000)^{5/4}$'+'  (additional)',
             ha='center',va='center',fontsize=9)
    style.save(fig,'fig01_inference')
    columns=['cell_id','method','allocation','plotted_allocation','shared_baseline','ell','nW','nJ','nH','nE',
             'expected_evaluation_labels','replications','successful_fits','coverage','coverage_wilson_lower',
             'coverage_wilson_upper','standardized_population_bias_rms','standardized_population_bias_rms_mcse',
             'median_diameter_unconditional','unbounded_frequency','empty_frequency','failed_frequency']
    data=pd.concat([rows(summary,a,m) for a,_,_ in ALLOCATIONS for m in style.METHODS],ignore_index=True)
    data['bias_rms_mc_lower']=data.standardized_population_bias_rms-Z*data.standardized_population_bias_rms_mcse
    data['bias_rms_mc_upper']=data.standardized_population_bias_rms+Z*data.standardized_population_bias_rms_mcse
    data[columns+['bias_rms_mc_lower','bias_rms_mc_upper']].to_csv(EXPORT/'fig01_plot_data.csv',index=False)


def make_learning(summary):
    metrics=[('relative_instrument_error_limit','Relative instrument error',False),
             ('normalized_conditional_residual','Conditional moment error',False),
             ('normalized_recovery_residual','Recovery residual',False),
             ('rW','Calibration error',True),('eH','Bridge-contrast error',True),
             ('minimum_norm_weight_error','Weight error\n(calibration target)',True)]
    fig,axs=plt.subplots(2,3,figsize=(7.2,5.8),sharex=True)
    fig.subplots_adjust(left=.095,right=.96,bottom=.12,top=.82,hspace=.33,wspace=.30)
    exports=[]
    for k,(ax,(metric,title,common)) in enumerate(zip(axs.flat,metrics)):
        for allocation,alabel,line in ALLOCATIONS:
            methods=['joint'] if common else style.METHODS
            if common:
                dj=rows(summary,allocation,'joint');ds=rows(summary,allocation,'sequential')
                for suffix in ('_rms','_rms_mcse'):
                    assert np.allclose(dj[metric+suffix],ds[metric+suffix],rtol=1e-12,atol=1e-15), metric
                assert dj.successful_fits.tolist()==ds.successful_fits.tolist()
            for method in methods:
                d=rows(summary,allocation,method)
                plot_estimate(ax,d,metric+'_rms',method,line,metric+'_rms_mcse',band=True)
                out=d[['cell_id','method','allocation','plotted_allocation','shared_baseline','ell','nE',
                       'expected_evaluation_labels','replications','successful_fits']].copy()
                out['metric']=metric;out['common_to_methods']=common
                out['rms']=d[metric+'_rms'].to_numpy();out['rms_mcse']=d[metric+'_rms_mcse'].to_numpy()
                out['mc_lower']=out.rms-Z*out.rms_mcse;out['mc_upper']=out.rms+Z*out.rms_mcse
                exports.append(out)
        style.label(ax,chr(65+k),title); ax.title.set_fontsize(10); style.clean(ax);x_axis(ax);y_log(ax)
        if common:
            ax.text(.98,.97,'Shared fits',transform=ax.transAxes,ha='right',va='top',fontsize=9,color=style.GRAY)
    fig.supylabel('Root mean square across successful fits',x=.012,fontsize=10)
    fig.supxlabel('Expected number of observed evaluation outcomes',y=.036,fontsize=10)
    handles=method_handles()+[Line2D([0],[0],color=style.BLACK,ls=line,label=title)
                              for _,title,line in ALLOCATIONS]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.98),ncol=2,frameon=False,
               handlelength=2.6,columnspacing=2.3)
    style.save(fig,'fig02_learning')
    pd.concat(exports,ignore_index=True).to_csv(EXPORT/'fig02_plot_data.csv',index=False)


def main():
    summary,raw,paired=style.load()
    assert len(summary)==22 and (summary.replications==1000).all()
    assert len(raw)==22000
    make_inference(summary);make_learning(summary)
    caption='''# Growth and learning figures\n\n## Figure 1: Inference as all four information blocks increase\n\n**Fixed-data-generating-process MNAR growth experiment.** Panels A, C, and E use balanced training, with each of the three independent training blocks containing nE records; panels B, D, and F use additional training, with each training block containing round[20,000 (nE/20,000)^(5/4)] records. The evaluation block contains nE records in both allocations. The response fraction is 0.1, so the horizontal axis gives expected observed evaluation outcomes: 2,000; 8,000; 32,000; 128,000; 512,000; and 2,048,000. Joint estimation is black with filled circles, sequential estimation gray with open squares; solid lines denote balanced allocation and dashed lines denote additional training. Each distinct configuration has 1,000 replications. The first point, B0, is the same baseline in both columns and must not be counted twice as independent evidence.\n\nPanels A-B report **unconditional** coverage of the structural parameter, including whole-line confidence sets returned after prescribed failures. Bars are pointwise 95% Wilson Monte Carlo intervals. The horizontal dotted line is the 95% nominal level. Panels C-D report the root mean square of sqrt(nE) times the conditional population-moment bias divided by the square root of the exact conditional evaluation influence-function variance. These diagnostics condition on successful fitting; bars and light ribbons are pointwise normal-approximation Monte Carlo intervals computed from the delta-method standard error of the RMS. They are neither confidence bands over sample sizes nor inferential intervals for the causal coefficient. Panels E-F report unconditional median confidence-set diameter, with infinity retained for unbounded sets and diameter zero assigned to an empty set. All plotted medians are finite; diameter intervals are not displayed. The horizontal axes and the vertical axes in C-F are logarithmic. Connecting lines guide the eye across prespecified sample sizes; samples at different sizes are independent. The two estimators use exactly the same observations within a replication.\n\nSource: data/fig01_plot_data.csv, which records original configuration identifiers, both methods, all counts, uncertainty quantities, failure frequencies, and the shared-baseline flag.\n\n## Figure 2: Estimation errors under the two sample allocations\n\n**Learning diagnostics for the same fixed MNAR experiment.** Every point is a root mean squared error across successful fits; all axes are logarithmic. Black filled circles denote joint estimation and gray open squares sequential estimation. Solid lines denote balanced training and dashed lines additional training. Bars and light ribbons are pointwise approximate 95% Monte Carlo intervals obtained from the delta-method standard error of each RMS. The B0 baseline is shared.\n\nPanel A is the L2 instrument estimation error divided by the L2 norm of that estimator's limiting population instrument. This is a relative function error, not the distance between unit-normalized directions, and the joint and sequential population targets differ. Panel B is the conditional moment residual divided by the fitted instrument's L2 norm. Panel C is the adjoint recovery residual divided by the same fitted-instrument norm. Panel D is the calibration residual in the full-data auxiliary-measurement marginal norm. Panel E is the structural bridge-contrast error relative to h0(C). Panel F is the distance of the fitted weight function to the minimum-coefficient-norm population calibrator, evaluated in the selected-(V,Y) L2 norm. The weight target is not generally the physical inverse-response weight; consistency for that physical weight is not imposed.\n\nPanels D-F concern fits shared by both estimators. Each allocation therefore appears once, in black, rather than plotting duplicate method curves; the shared numerical summaries and success counts are checked by the plotting script. The reported norms and bias diagnostics are computed after feasible inference and are not used to tune the estimators, choose the data-generating process, or trigger fallback. No conclusion of uniform validity or universal rate superiority follows from these finite-grid plots.\n\nSource: data/fig02_plot_data.csv, which includes every plotted original cell identifier, metric definition, method/shared-fit indicator, conditioning denominator, RMS, and Monte Carlo standard error and interval.\n'''
    (style.ROOT/'captions_growth_learning.md').write_text(caption)
    (style.FIG/'growth_learning_metadata.json').write_text(json.dumps({
        'source_sha256':hashlib.sha256((style.DATA/'summary.csv').read_bytes()).hexdigest(),
        'figures':['fig01_inference','fig02_learning'],
        'formats':['pdf','svg','png450dpi'], 'palette':'black, gray, white',
        'new_simulations':0,'frozen_results_modified':False},indent=2))
    print('Created fig01_inference and fig02_learning: PDF, SVG, 450-dpi PNG; plot data and captions.')

if __name__=='__main__':main()
