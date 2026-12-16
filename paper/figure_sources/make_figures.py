#!/usr/bin/env python3
"""Replot archived simulation summaries; never runs a simulation.

All PDF canvases are exactly 6 inches wide. Text is at least 9.3 points,
so inclusion at 6 inches (or at .98 of a 6-inch text block) keeps it >=9pt.
"""
from pathlib import Path
import csv, json, math, hashlib, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter

HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
OUT=HERE.parent/'figures'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({
 'font.family':'DejaVu Serif','font.size':9.3,'axes.labelsize':9.3,
 'axes.titlesize':10.0,'xtick.labelsize':9.3,'ytick.labelsize':9.3,
 'legend.fontsize':9.3,'pdf.fonttype':42,'ps.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,
 'lines.linewidth':1.0,'savefig.dpi':250,'axes.unicode_minus':True,
 'path.simplify':False,
})
COLORS=['.08','.42','.66']
MARKERS=['o','s','^']
META={}
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--only', nargs='+', help='Regenerate only the named figure(s); default: all.')
ONLY=set(parser.parse_args().only or [])

def read(name):
 with (DATA/name).open(newline='') as f:return list(csv.DictReader(f))
def f(row,key):return float(row[key])
def clean(ax,axis='y'):
 ax.grid(axis=axis,color='.89',lw=.45,zorder=0)
 ax.tick_params(length=3,pad=3)
def save(fig,name,meta):
 if not ONLY or name in ONLY:
  fig.savefig(OUT/(name+'.pdf'),metadata={'Title':meta['title'],'Author':'TRIV-Rep figure reproduction','Subject':'Replot of archived observations; no new simulations'})
  fig.savefig(OUT/(name+'.png'),dpi=250)
 plt.close(fig);META[name]=meta

def wilson(p,n,z=1.959963984540054):
 den=1+z*z/n;center=(p+z*z/(2*n))/den
 half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return max(0.0,center-half),min(1.0,center+half)

# 1. All archived order statistics; exact archived common axes.
qq=read('fig05_normal_quantiles.csv')
audit=json.loads((DATA/'fig03_fig05_audit.json').read_text())['fig05']
fig,axes=plt.subplots(2,3,figsize=(6,4.1),sharex=True,sharey=True)
fig.subplots_adjust(left=.105,right=.985,bottom=.12,top=.85,wspace=.20,hspace=.31)
cells=['B0','B3','R5']; metrics=['standardized_score','standardized_centered_score']
titles=['B0: baseline','B3: equal allocation','R5: added training']
for i,metric in enumerate(metrics):
 for j,cell in enumerate(cells):
  ax=axes[i,j];clean(ax,'both')
  ax.plot(audit['x_limits'],audit['x_limits'],color='.65',ls=':',lw=.9,zorder=1)
  for method,color,ls in [('joint','.08','-'),('sequential','.45','--')]:
   rows=sorted([r for r in qq if r['metric']==metric and r['cell_id']==cell and r['method']==method],key=lambda r:int(r['rank']))
   x=np.array([f(r,'normal_quantile') for r in rows]);y=np.array([f(r,'observed_quantile') for r in rows])
   assert len(rows) in (987,1000)
   ax.plot(x,y,color=color,ls=ls,lw=.75,marker='.',markersize=1.15,zorder=3)
  ax.set_xlim(audit['x_limits']);ax.set_ylim(audit['y_limits'])
  ax.set_xticks([-3,0,3]);ax.set_yticks([-4,-2,0,2,4,6])
  ax.set_title(chr(65+i*3+j)+'  '+(titles[j] if i==0 else ''),loc='left',pad=5)
axes[0,0].set_ylabel('Evaluated score')
axes[1,0].set_ylabel('Oracle-centered score')
fig.supxlabel('Standard normal quantile',fontsize=9.3,y=.015)
handles=[Line2D([0],[0],color='.08',label='Joint'),Line2D([0],[0],color='.45',ls='--',label='Sequential'),Line2D([0],[0],color='.65',ls=':',label='Standard normal')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.995),ncol=3,frameon=False,columnspacing=1.2,handlelength=1.9)
save(fig,'mnar_score_qq',{'title':'Normal-quantile diagnostics of the evaluated moment','source':'fig05_normal_quantiles.csv','rows':len(qq),'all_order_statistics_drawn':True,'axes':audit,'conditional_on_success':True,'successful_per_method':{'B0':987,'B3':1000,'R5':1000},'lower_row':'Exact conditional bias subtracted AND exact conditional evaluation variance used'})

# 2. Original joint MNAR information-budget contrasts.
rows=read('mnar_summary.csv');joint={r['cell_id']:r for r in rows if r['method']=='joint'}
sequences=[['R14','R06','R13'],['R23','R06','R24']]
xs=[[10000,20000,80000],[5000,20000,80000]]
fig,axes=plt.subplots(3,2,figsize=(6,4.3))
fig.subplots_adjust(left=.14,right=.98,bottom=.13,top=.86,wspace=.30,hspace=.21)
plotrecords=[]
for col,(seq,x) in enumerate(zip(sequences,xs)):
 rr=[joint[k] for k in seq]
 for row in range(3):
  ax=axes[row,col];clean(ax);ax.set_xscale('log',base=2);ax.set_xticks(x)
  ax.xaxis.set_major_formatter(FixedFormatter([str(int(v/1000))+'k' for v in x]))
  ax.set_xlim(min(x)*.78,max(x)*1.28)
  if row<2:ax.tick_params(labelbottom=False)
 y=np.array([100*f(r,'cover') for r in rr])
 lo=np.array([100*f(r,'cover_wilson_low') for r in rr]);hi=np.array([100*f(r,'cover_wilson_high') for r in rr])
 axes[0,col].errorbar(x,y,yerr=[y-lo,hi-y],fmt='o-',color='.08',capsize=2.2,ms=3.8)
 axes[0,col].axhline(95,color='.55',ls=':',lw=.9);axes[0,col].set_ylim(55,100);axes[0,col].set_yticks([60,80,95])
 rms=[]
 for r in rr:
  n=f(r,'standardized_population_drift_valid_n');mu=f(r,'standardized_population_drift_mean');sd=f(r,'standardized_population_drift_sd')
  rms.append(math.sqrt(mu*mu+(n-1)/n*sd*sd))
 axes[1,col].plot(x,rms,'o-',color='.08',ms=3.8);axes[1,col].set_ylim(.9,2.1);axes[1,col].set_yticks([1,1.5,2])
 vr=[f(r,'variance_ratio_mean') for r in rr]
 axes[2,col].plot(x,vr,'o-',color='.08',ms=3.8);axes[2,col].axhline(1,color='.55',ls=':',lw=.9);axes[2,col].set_ylim(.99,1.006);axes[2,col].set_yticks([.99,1,1.005]);axes[2,col].set_yticklabels(['.990','1.000','1.005'])
 axes[2,col].set_xlabel('Records per block' if col==0 else 'Calibration records')
 for cell,r,b in zip(seq,rr,rms):plotrecords.append({'cell_id':cell,'coverage':f(r,'cover'),'failed_frequency':f(r,'failed'),'successful':int(f(r,'successful_replications')),'rms_standardized_bias':b,'variance_ratio':f(r,'variance_ratio_mean')})
 for row in range(3):
  if col==1:axes[row,col].tick_params(labelleft=False)
axes[0,0].set_ylabel('Coverage (%)');axes[1,0].set_ylabel('Standardized\nbias (RMS)');axes[2,0].set_ylabel('Variance ratio\n(mean)')
axes[0,0].set_title('A  Fixed outcome budget\nR14 / R06 / R13',loc='left',pad=8)
axes[0,1].set_title('B  More calibration data\nR23 / R06 / R24',loc='left',pad=8)
save(fig,'joint_budget_diagnostics',{'title':'Original joint MNAR information-budget contrasts','source':'mnar_summary.csv','records':plotrecords,'coverage_intervals':'Pointwise 95% Wilson; all 1000 replications','bias_variance':'Successful fits only','rms_derivation':'sqrt(mean**2 + (n-1)/n * sample_sd**2)','no_rms_intervals':True,'constant_expected_outcomes_left':8000,'constant_evaluation_expected_outcomes':2000})

# 3. Pooled recovery: balanced/adverse cells, all selected methods.
rich=read('rich_summary.csv');cells=['R06','R09','R12','R19','R25','R27','R28']
methods=['saturated','pooled_A','pooled_selected'];names=['Saturated','Fixed pooling','Selected pooling']
rr={(r['cell_id'],r['method']):r for r in rich}
fig=plt.figure(figsize=(6,4.7));gs=fig.add_gridspec(3,1,height_ratios=[1.1,1.0,1.05],left=.13,right=.985,bottom=.045,top=.88,hspace=.48)
ax1=fig.add_subplot(gs[0]);ax2=fig.add_subplot(gs[1],sharex=ax1);ax3=fig.add_subplot(gs[2]);ax3.axis('off')
for ax in [ax1,ax2]:clean(ax);ax.set_xlim(-.55,6.55);ax.set_xticks(range(7));ax.set_xticklabels(cells);ax.set_ylim(-4,104)
ax1.tick_params(labelbottom=False);ax1.set_ylim(45,104);ax1.set_yticks([50,75,95]);ax1.axhline(95,color='.65',ls=':',lw=.9);ax1.set_ylabel('Coverage (%)');ax1.set_title('A  Unconditional coverage',loc='left',pad=3)
ax2.set_yticks([0,50,100]);ax2.set_ylabel('Failed fits (%)');ax2.set_title('B  Required-check failures',loc='left',pad=3)
medianstrings=[];plotrecords=[]
for j,(method,name,color,marker) in enumerate(zip(methods,names,COLORS,MARKERS)):
 x=np.arange(7)+(j-1)*.18;sub=[rr[c,method] for c in cells]
 y=np.array([100*f(r,'coverage') for r in sub]);lo=np.array([100*f(r,'coverage_lo') for r in sub]);hi=np.array([100*f(r,'coverage_hi') for r in sub])
 ax1.errorbar(x,y,yerr=[y-lo,hi-y],fmt=marker,color=color,ms=4,capsize=2,label=name,mfc='white' if j==1 else color)
 y=np.array([100*f(r,'failure_rate') for r in sub]);ci=np.array([wilson(f(r,'failure_rate'),int(f(r,'reps'))) for r in sub])*100
 ax2.errorbar(x,y,yerr=np.maximum(0,[y-ci[:,0],ci[:,1]-y]),fmt=marker,color=color,ms=4,capsize=2,mfc='white' if j==1 else color)
 medianstrings.append([r'$\infty$' if math.isinf(f(r,'median_width')) else f"{f(r,'median_width'):.3f}" for r in sub])
 for r in sub:plotrecords.append({k:r[k] for k in ['cell_id','method','reps','coverage','failed','successful','failure_rate','median_width']})
ax3.text(0,1.02,'C  Unconditional median diameter',transform=ax3.transAxes,fontsize=10,va='bottom')
table=ax3.table(cellText=medianstrings,rowLabels=names,colLabels=cells,cellLoc='center',rowLoc='right',bbox=[.16,.02,.84,.88])
table.auto_set_font_size(False);table.set_fontsize(9.3)
for (i,j),cell in table.get_celld().items():
 cell.set_edgecolor('.82');cell.set_linewidth(.35);cell.PAD=.03
 if i==0:cell.set_facecolor('.94')
fig.legend(*ax1.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,.995),ncol=3,frameon=False,columnspacing=1.0,handletextpad=.45)
save(fig,'pooled_recovery_comparison',{'title':'Pooled recovery under favorable and adverse designs','source':'rich_summary.csv','records':plotrecords,'coverage_failure_intervals':'Pointwise 95% Wilson, 500 replications per cell/method','median_diameter':'Unconditional, infinity explicitly retained; no diameter uncertainty intervals','failure_definition':'Failure of a required numerical or statistical admissibility check, including the slope-strength check; not restricted to numerical solver failure','R19':'Violates shadow exclusion; not an assumed-validity comparison','selected_finite':'Not plotted: finite-bias allowance returns full prespecified parameter space'})

# 4. Paired differences, including all eleven information allocations.
pairs=read('paired_comparisons.csv');order=['B0','B1','B2','B3','B4','B5','R1','R2','R3','R4','R5'];pairs=sorted(pairs,key=lambda r:order.index(r['cell_id']))
fig,axes=plt.subplots(1,2,figsize=(6,4.1),sharey=True)
fig.subplots_adjust(left=.095,right=.965,bottom=.14,top=.87,wspace=.27)
y=np.arange(11)
for ax in axes:clean(ax,'x');ax.axvline(0,color='.55',lw=.8);ax.set_ylim(10.6,-.6);ax.set_yticks(y);ax.set_yticklabels(order)
for j,(key,se,scale,title,xlabel) in enumerate([
 ('coverage_joint_minus_sequential','coverage_difference_mcse',100,'A  Coverage difference','Percentage points'),
 ('mean_diameter_joint_minus_sequential','diameter_difference_mcse',1000,'B  Mean diameter difference','1000 × diameter difference')]):
 vals=np.array([f(r,key)*scale for r in pairs]);errs=np.array([1.959963984540054*f(r,se)*scale for r in pairs])
 axes[j].errorbar(vals,y,xerr=errs,fmt='o',color='.08',ms=3.8,capsize=2.3)
 axes[j].set_title(title,loc='left',pad=8);axes[j].set_xlabel(xlabel)
 axes[j].axhline(5.5,color='.75',lw=.6,ls='--')
axes[0].set_xlim(-19,3);axes[0].set_xticks([-15,-10,-5,0]);axes[1].set_xlim(-11,10);axes[1].set_xticks([-10,-5,0,5,10])
fig.text(.5,.97,'Joint minus sequential',ha='center',va='top',fontsize=10)
save(fig,'mnar_paired_comparison',{'title':'Paired joint-versus-sequential comparisons','source':'paired_comparisons.csv','cell_ids':order,'coverage_denominator':1000,'finite_width_pairs':{r['cell_id']:int(r['finite_pairs']) for r in pairs},'intervals':'Difference +/- 1.95996398454 times paired Monte Carlo standard error','width_scaling':1000,'no_conditional_width_claim_for_failures':True})

# 5. Full projection grid: numerical-cap frequency and nontrivial width cell.
proj=read('projection_summary.csv');adaptive={r['cell_id']:r for r in proj if r['method']=='adaptive_UL'}
fig=plt.figure(figsize=(6,3.85));gs=fig.add_gridspec(2,1,height_ratios=[1.35,1],left=.23,right=.98,bottom=.13,top=.91,hspace=.52)
ax1=fig.add_subplot(gs[0]);ax2=fig.add_subplot(gs[1]);clean(ax1);clean(ax2,'x')
pcells=[f'P{i:02}' for i in range(1,16)];vals=np.array([100*f(adaptive[c],'refinement_cap') for c in pcells]);ci=np.array([wilson(f(adaptive[c],'refinement_cap'),100) for c in pcells])*100
ax1.errorbar(range(15),vals,yerr=np.maximum(0,[vals-ci[:,0],ci[:,1]-vals]),fmt='o',color='.08',ms=3.3,capsize=2)
ax1.set_xticks(range(15));ax1.set_xticklabels([str(i) for i in range(1,16)]);ax1.set_xlabel('Projection cell P01–P15');ax1.set_ylabel('Cap reached (%)');ax1.set_ylim(20,105);ax1.set_yticks([25,50,75,100]);ax1.set_title('A  Adaptive-refinement cap',loc='left',pad=6)
orderp=['fixed_UL','adaptive_UL','coherent_CP'];namesp=['Fixed grid','Adaptive cuts','Joint CP'];sub=[next(r for r in proj if r['cell_id']=='P15' and r['method']==m) for m in orderp]
vals=np.array([f(r,'mean_width') for r in sub]);err=np.array([1.959963984540054*f(r,'width_mcse') for r in sub]);ax2.errorbar(vals,np.arange(3),xerr=err,fmt='o',color='.08',ms=4,capsize=2.5)
ax2.set_yticks(np.arange(3));ax2.set_yticklabels(namesp);ax2.set_ylim(2.6,-.6);ax2.set_xlim(0,3.2);ax2.set_xticks([0,1,2,3]);ax2.set_xlabel('Mean confidence-set diameter');ax2.set_title('B  P15: width under the same 100 datasets',loc='left',pad=6)
save(fig,'projection_comparison',{'title':'Projection informativeness and numerical refinement','source':'projection_summary.csv','all_cells':pcells,'replications_per_cell':100,'cap_intervals':'Pointwise 95% Wilson','width_intervals':'Mean +/- 1.95996398454 MCSE','P15_methods':[{k:r[k] for k in ['method','reps','whole_set_coverage','mean_width','width_mcse','refinement_cap']} for r in sub],'whole_identified_set_coverage_every_cell_method':all(f(r,'whole_set_coverage')==1 for r in proj),'all_other_mean_widths_equal_3':all(f(r,'mean_width')==3 for r in proj if r['cell_id']!='P15'),'no_simulations':True})

files=sorted(DATA.glob('*'))
manifest={'files':{p.name:{'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in files},'figures':META,'font_points_minimum':9.3,'canvas_width_inches':6,'no_simulations':True}
(HERE/'figure_provenance.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'written':[n for n in META if not ONLY or n in ONLY],'output':str(OUT)},indent=2))
