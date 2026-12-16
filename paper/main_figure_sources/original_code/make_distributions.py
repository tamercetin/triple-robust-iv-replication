#!/usr/bin/env python3
"""Descriptive distributions and normal-quantile diagnostics from frozen records.

No model fitting, random draws, trimming, winsorization, or result changes.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from plot_style import ROOT, FIG, ORDER, METHODS, BLACK, GRAY, load, clean, label, save

PLOT_DATA = ROOT/'plot_data'
PLOT_DATA.mkdir(exist_ok=True)


def checked_success(raw):
    records = raw.loc[raw.failed.eq(0)].copy()
    for cell in ORDER:
        for method in METHODS:
            actual = len(records.loc[records.cell_id.eq(cell)&records.method.eq(method)])
            assert actual == (987 if cell == 'B0' else 1000)
    return records


def make_distribution_plot(records):
    metrics = [('standardized_population_bias', 'A', 'Standardized population bias',
                r'$\sqrt{n_E}\,b_{\widehat\eta}/\sqrt{V_{\widehat\eta}}$', 0.),
               ('variance_ratio', 'B', 'Conditional variance accuracy',
                r'$\widehat V/V_{\widehat\eta}$', 1.)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 6.6), sharey=True)
    fig.subplots_adjust(left=.085, right=.985, bottom=.19, top=.855, wspace=.22)
    fig.suptitle('Distributions of fitted bias and variance accuracy', x=.085,
                 y=.98, ha='left', fontsize=13, fontweight='semibold')
    legend = [Patch(facecolor=BLACK, edgecolor=BLACK, alpha=.72, label='Joint: upper half'),
              Patch(facecolor='#b6b6b6', edgecolor=GRAY, label='Sequential: lower half')]
    fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(.075,.946),
               ncol=2, frameon=False, handlelength=1.5, columnspacing=2.)
    plot_records, summaries, density_records = [], [], []
    limits = {}
    for ax, (metric, letter, title, xlabel, reference) in zip(axes, metrics):
        observed = records[metric].to_numpy(float)
        assert np.isfinite(observed).all()
        low, high = observed.min(), observed.max()
        pad = .055*(high-low)
        xmin, xmax = low-pad, high+pad
        limits[metric] = [float(xmin), float(xmax)]
        ax.axvline(reference, color='#949494', lw=.8, ls=(0,(3,3)), zorder=0)
        ax.axhspan(5.5, 10.5, facecolor='#f6f6f6', zorder=-1)
        ax.axhline(5.5, color='#b5b5b5', lw=.65, zorder=0)
        for row, cell in enumerate(ORDER):
            series = {}
            for method in METHODS:
                group = records.loc[records.cell_id.eq(cell)&records.method.eq(method)]
                values = group[metric].to_numpy(float)
                kde = gaussian_kde(values, bw_method='scott')
                # Local grids resolve the narrow large-sample distributions.
                # Every observed value remains within the displayed x-axis.
                margin = .10*(values.max()-values.min())
                grid = np.linspace(max(xmin, values.min()-margin),
                                   min(xmax, values.max()+margin), 401)
                density = kde(grid)
                series[method] = (group, values, kde, grid, density)
            pair_peak = max(np.max(series[m][4]) for m in METHODS)
            for method in METHODS:
                group, values, kde, grid, density = series[method]
                joint = method == 'joint'
                side = -1 if joint else 1
                shade, edge = (BLACK, BLACK) if joint else ('#b6b6b6', GRAY)
                height = .36*density/pair_peak
                ax.fill_between(grid, row, row+side*height, facecolor=shade,
                                edgecolor=edge, lw=.5, alpha=.72 if joint else .86,
                                zorder=2)
                q05, med, q95 = np.quantile(values, [.05,.5,.95])
                offset = row+side*.115
                ax.plot([q05,q95], [offset,offset], color=edge, lw=1.2, zorder=5)
                ax.plot([q05,q95], [offset,offset], color=edge, marker='|',
                        markersize=4, ls='none', mew=.65, zorder=5)
                ax.plot(med, offset, marker='o' if joint else 's', ms=3.3,
                        mec=edge, mfc=edge if joint else 'white', mew=.7,
                        ls='none', zorder=7)
                tails = values[(values<q05)|(values>q95)]
                ax.plot(tails, np.full(len(tails),offset), ls='none', marker='|',
                        ms=2.4, mew=.4, color=edge, alpha=.5, zorder=4)
                assert xmin <= values.min() <= values.max() <= xmax
                summaries.append(dict(metric=metric,cell_id=cell,method=method,
                    successes=len(values),minimum=float(values.min()),q05=float(q05),
                    median=float(med),q95=float(q95),maximum=float(values.max()),
                    scott_factor=float(kde.factor),pair_density_peak=float(pair_peak)))
                plot_records.extend(dict(metric=metric,cell_id=cell,method=method,
                    rep=int(rep),value=float(value)) for rep,value in zip(group.rep,values))
                density_records.extend(dict(metric=metric,cell_id=cell,method=method,
                    grid_x=float(x),density=float(y),half_height=float(.36*y/pair_peak))
                    for x,y in zip(grid,density))
        ax.set_xlim(xmin,xmax)
        ax.set_ylim(10.55,-.55)
        ax.set_yticks(range(len(ORDER)), ORDER)
        ax.set_xlabel(xlabel, labelpad=8)
        label(ax, letter, title)
        clean(ax,grid='x')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=6,labelleft=True)
    axes[0].set_xticks([-3,-2,-1,0,1,2,3])
    axes[1].set_xticks([.6,.8,1.,1.2,1.4])
    fig.text(.085,.060,'Symbols: medians. Bars: empirical 5th–95th percentiles. Ticks: every tail observation.',
             fontsize=8.7, ha='left')
    fig.text(.085,.031,'Successful fits only: B0, 987 per method; all other cells, 1,000. Shading separates R from B.',
             fontsize=8.7, ha='left')
    pd.DataFrame(plot_records).to_csv(PLOT_DATA/'fig03_observations.csv',index=False)
    pd.DataFrame(summaries).to_csv(PLOT_DATA/'fig03_quantiles.csv',index=False)
    pd.DataFrame(density_records).to_csv(PLOT_DATA/'fig03_kernel_densities.csv',index=False)
    save(fig,'fig03_distributions')
    return dict(observation_rows=len(plot_records),quantile_rows=len(summaries),
                density_grid_rows=len(density_records),x_limits=limits,
                all_observed_tails_within_axes=True,distribution_intervals='empirical, not confidence intervals')


def make_studentization_plot(records):
    selected = ['B0','B3','R5']
    metrics = ['standardized_score','standardized_centered_score']
    row_labels = ['Observed studentized score','Oracle-centered diagnostic']
    titles = ['B0 · shared baseline','B3 · equal allocation','R5 · additional training']
    chosen = records.loc[records.cell_id.isin(selected)]
    all_y = chosen[metrics].to_numpy().ravel()
    assert np.isfinite(all_y).all()
    ymin,ymax = min(-3.5,float(all_y.min())), max(3.5,float(all_y.max()))
    pad=.055*(ymax-ymin)
    ylim = (ymin-pad,ymax+pad)
    xlim=(-3.55,3.55)
    fig,axes = plt.subplots(2,3,figsize=(7.2,6.),sharex=True,sharey=True)
    fig.subplots_adjust(left=.11,right=.985,bottom=.17,top=.82,hspace=.25,wspace=.16)
    fig.suptitle('Normal-quantile diagnostics of the evaluated moment', x=.11,
                 y=.98, ha='left', fontsize=13, fontweight='semibold')
    legend = [Line2D([0],[0],color=BLACK,lw=1.15,marker='o',ms=3.5,
                    mfc=BLACK,mec=BLACK,label='Joint'),
              Line2D([0],[0],color=GRAY,lw=1.2,ls=(0,(3,2)),marker='s',ms=3.5,
                    mfc='white',mec=GRAY,label='Sequential'),
              Line2D([0],[0],color='#a9a9a9',lw=.8,ls=(0,(2,2)),label='Standard normal reference')]
    fig.legend(handles=legend,loc='upper left',bbox_to_anchor=(.1,.946),
               ncol=3,frameon=False,handlelength=2.,columnspacing=1.5)
    output = []
    for row,metric in enumerate(metrics):
        for col,cell in enumerate(selected):
            ax=axes[row,col]
            ax.plot(xlim,xlim,color='#a9a9a9',lw=.8,ls=(0,(2,2)),zorder=1)
            for method in ['sequential','joint']:
                group=records.loc[records.cell_id.eq(cell)&records.method.eq(method)]
                group=group.sort_values(metric,kind='mergesort')
                values=group[metric].to_numpy(float);n=len(values)
                probability=(np.arange(n)+.5)/n
                quantile=norm.ppf(probability)
                joint=method=='joint';color=BLACK if joint else GRAY
                ax.plot(quantile,values,color=color,lw=.95 if joint else 1.3,
                        ls='-' if joint else (0,(3,2)),zorder=3 if joint else 2)
                # Curves use every order statistic. Sparse markers identify methods.
                marks=np.unique(np.r_[np.arange(0,n,50),np.arange(min(8,n)),
                                      np.arange(max(0,n-8),n)])
                ax.plot(quantile[marks],values[marks],ls='none',color=color,
                        marker='o' if joint else 's',ms=2.5,mew=.55,
                        mfc=color if joint else 'white',mec=color,zorder=4)
                assert xlim[0]<=quantile.min() and quantile.max()<=xlim[1]
                assert ylim[0]<=values.min() and values.max()<=ylim[1]
                output.extend(dict(cell_id=cell,method=method,metric=metric,
                    successful_fits=n,rep=int(rep),rank=rank+1,plotting_probability=float(p),
                    normal_quantile=float(q),observed_quantile=float(v))
                    for rank,(rep,p,q,v) in enumerate(zip(group.rep,probability,quantile,values)))
            if row==0:
                label(ax,chr(ord('A')+col),titles[col])
            else:
                label(ax,chr(ord('D')+col),'')
            ax.set_xlim(*xlim);ax.set_ylim(*ylim)
            ax.set_xticks([-3,0,3]);ax.set_yticks([-4,-2,0,2,4,6])
            clean(ax,grid='both')
            if col==0:ax.set_ylabel(row_labels[row],labelpad=8)
    fig.text(.55,.105,'Standard normal quantile',ha='center',fontsize=10)
    fig.text(.11,.061,'All order statistics and tails retained; the same x- and y-scales apply to every panel.',
             fontsize=8.7,ha='left')
    fig.text(.11,.033,'B0: 987 successful fits per method; B3 and R5: 1,000. Oracle centering is diagnostic only.',
             fontsize=8.7,ha='left')
    pd.DataFrame(output).to_csv(PLOT_DATA/'fig05_normal_quantiles.csv',index=False)
    save(fig,'fig05_studentization')
    return dict(quantile_rows=len(output),cells=selected,x_limits=xlim,y_limits=ylim,
                all_order_statistics_within_axes=True,all_panels_share_axes=True,
                plotting_positions='(rank - 0.5) / successful_fits')


def main():
    _,raw,_=load();records=checked_success(raw)
    audit=dict(fig03=make_distribution_plot(records),
               fig05=make_studentization_plot(records),
               source_rows=len(raw),successful_source_rows=len(records),
               no_simulations=True,no_source_records_modified=True)
    (PLOT_DATA/'fig03_fig05_audit.json').write_text(json.dumps(audit,indent=2))
    print(json.dumps(audit,indent=2))


if __name__=='__main__':main()
