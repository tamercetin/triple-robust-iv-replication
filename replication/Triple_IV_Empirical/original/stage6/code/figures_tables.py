"""All-cell publication tables and vector figures generated from checked summaries."""
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];P=R/'stage6/results';F=R/'stage6/figures';T=R/'stage6/tables';F.mkdir(exist_ok=True);T.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
LABEL={'raw':'Raw','dual_only':'Dual','direct_anchor':'Direct','full_system':'Full','full_covariate':'Full X','oracle_anchor':'Oracle A','joint':'Joint','sequential':'Sequential','MAR_diagnostic':'MAR','oracle_weight':'Oracle W','uncentered_variance':'Uncentered','joint_compressed':'Compressed','projection_CP':'CP','projection_Hoeffding':'Hoeffding','plug_in_projection':'Plug-in'}
def fm(x,d=2):return '--' if pd.isna(x) else f'{x:.{d}f}'
def write_table(path,header,rows,cols):
 lines=[r'\begingroup\footnotesize\setlength{\tabcolsep}{3pt}',r'\begin{longtable}{'+cols+'}',r'\toprule '+header+r'\\\midrule\endhead']
 lines += [' & '.join(row)+r'\\' for row in rows];lines += [r'\bottomrule\end{longtable}\endgroup']
 path.write_text('\n'.join(lines)+'\n')
for family in ['mar','mnar','projection']:
 s=pd.read_csv(P/f'{family}_summary.csv');rows=[]
 for _,q in s.iterrows():
  row=[q.cell_id,LABEL[q.method],fm(100*q.cover,1),fm(100*q.cover_mcse,2),fm(100*q.failed,1)]
  if family=='projection':row += [fm(100*q.whole_set_cover,1),fm(q.width_median,3),fm(100*q.full_space,1)]
  else:row += [fm(100*q.unbounded,1),fm(q.finite_width_median,3),fm(q.cover_given_success*100,1)]
  rows.append(row)
 header='Cell & Method & Cov. & MCSE & Fail. & '+('Set cov. & Width & Full $\\Theta$' if family=='projection' else 'Unbound. & Finite width & Cov.$\\mid$OK')
 write_table(T/f'{family}_all.tex',header,rows,'llrrrrrr')
 # Each cell's scientific parameters appear once, not repeated across method rows.
 if family=='mar':
  meta=pd.read_csv(R/'next_study/cells.csv');rr=[[q.cell_id,q.regime,str(q.n_each_labeled_block),fm(q.rho,3),str(q.M_outcome_free),str(q.K),q.strength] for q in meta.itertuples()];hh='Cell & Regime & $n$ & $\\rho$ & $M$ & $K$ & Strength'
 elif family=='mnar':
  meta=pd.read_csv(R/'stage6/protocols/MNAR_cells.csv');rr=[[q.cell_id,str(q.n),str(q.n_weight),fm(q.rho,3),fm(q.kappa,2),fm(q.gamma,3),str(q.strata),q.panel.replace('_',r'\_')] for q in meta.itertuples()];hh='Cell & $N$ & $N_W$ & $\\rho$ & $\\kappa$ & $\\gamma$ & Strata & Panel'
 else:
  meta=pd.read_csv(R/'stage6/protocols/MNAR_projection_cells.csv');rr=[[q.cell_id,str(q.n),fm(q.rho,3),fm(q.kappa,2),fm(q.gamma,3)] for q in meta.itertuples()];hh='Cell & $N$ & $\\rho$ & $\\kappa$ & $\\gamma$'
 write_table(T/f'{family}_grid.tex',hh,rr,'l'+'r'*(len(rr[0])-1))
 # Actual counts common within each paired experiment, averaged over replications.
 budget=s[s.method=={'mar':'full_system','mnar':'joint','projection':'projection_CP'}[family]];rr=[]
 for q in budget.itertuples():
  if family=='projection':rr.append([q.cell_id,str(q.n),fm(q.labels_mean,1)])
  elif family=='mnar':rr.append([q.cell_id,fm(q.records_total_mean,0),fm(q.labels_weight_mean,1),fm(q.labels_joint_mean,1),fm(q.labels_heads_mean,1),fm(q.labels_evaluation_mean,1),fm(q.labels_total_mean,1)])
  else:rr.append([q.cell_id,fm(q.records_total_mean,0),fm(q.labels_nuisance_mean,1),fm(q.labels_dual_mean,1),fm(q.labels_derivative_mean,1),fm(q.labels_evaluation_mean,1),fm(q.labels_total_mean,1)])
 write_table(T/f'{family}_budgets.tex','Cell & Records & '+('Labels' if family=='projection' else 'Train 1 & Train 2 & Train 3 & Eval. & Total labels'),rr,'l'+'r'*(len(rr[0])-1))
# MAR complete grid: separate blocks by scientific nuisance regime.
s=pd.read_csv(P/'mar_summary.csv');methods=['raw','dual_only','direct_anchor','full_system','full_covariate','oracle_anchor'];fig,axs=plt.subplots(1,3,figsize=(10,5.6),layout='constrained')
for ax,reg in zip(axs,['Q','L','P']):
 g=s[s.regime==reg];cells=sorted(g.cell_id.unique());arr=g.pivot(index='cell_id',columns='method',values='cover').reindex(index=cells,columns=methods).to_numpy()*100
 im=ax.imshow(arr,vmin=50,vmax=100,cmap='cividis',aspect='auto');ax.set_title('Regime '+reg);ax.set_xticks(range(6),[LABEL[m] for m in methods],rotation=55,ha='right');ax.set_yticks(range(len(cells)),cells)
 for i in range(len(cells)):
  for j in range(6):ax.text(j,i,f'{arr[i,j]:.1f}',ha='center',va='center',fontsize=6.7,color='white' if arr[i,j]<75 else 'black')
fig.colorbar(im,ax=axs,shrink=.75,label='Coverage (%)');fig.savefig(F/'mar_all_coverage.pdf');fig.savefig(F/'mar_all_coverage.png',dpi=170);plt.close(fig)
# MNAR all declared cells, plus a diagnostic separating evaluation noise from training drift.
s=pd.read_csv(P/'mnar_summary.csv');d=pd.read_csv(P/'mnar_drift_diagnostic.csv');methods=['joint','sequential','MAR_diagnostic','oracle_weight','uncentered_variance'];cells=sorted(s.cell_id.unique())
fig,(ax,bx)=plt.subplots(1,2,figsize=(10,7),gridspec_kw={'width_ratios':[1.1,1]},layout='constrained');arr=s.pivot(index='cell_id',columns='method',values='cover').reindex(index=cells,columns=methods).to_numpy()*100;im=ax.imshow(arr,vmin=0,vmax=100,cmap='cividis',aspect='auto');ax.set_xticks(range(5),[LABEL[m] for m in methods],rotation=45,ha='right');ax.set_yticks(range(24),cells);ax.set_title('All rich-law cells: coverage (%)')
for i in range(24):
 for j in range(5):ax.text(j,i,f'{arr[i,j]:.1f}',ha='center',va='center',fontsize=6.8,color='white' if arr[i,j]<50 else 'black')
g=s[(s.method=='joint')&s.cell_id.isin(cells[:12])].set_index('cell_id').reindex(cells[:12]);h=d[d.method=='joint'].set_index('cell_id').reindex(cells[:12]);yy=np.arange(12)
bx.errorbar(g.cover*100,yy,xerr=1.96*g.cover_mcse*100,fmt='o',label='Joint: original set',color='#176b8a');bx.scatter(h.oracle_drift_removed_coverage*100,yy,marker='x',label='Oracle drift removed',color='#bd681a');bx.axvline(95,ls='--',c='black',lw=1);bx.set_yticks(yy,cells[:12]);bx.invert_yaxis();bx.set_xlim(50,100);bx.set_xlabel('Coverage (%)');bx.set_title('Primary grid: diagnostic only');bx.legend(loc='lower left',fontsize=8);bx.grid(axis='x',alpha=.2)
fig.savefig(F/'mnar_coverage_drift.pdf');fig.savefig(F/'mnar_coverage_drift.png',dpi=170);plt.close(fig)
# Projection: precision must accompany containment.
s=pd.read_csv(P/'projection_summary.csv');fig,axs=plt.subplots(1,2,figsize=(9.7,4.6),layout='constrained');cells=sorted(s.cell_id.unique());styles={'projection_CP':('o','#176b8a'),'projection_Hoeffding':('s','#bd681a'),'plug_in_projection':('x','#666666')}
for method,(mark,col) in styles.items():
 g=s[s.method==method].set_index('cell_id').reindex(cells);axs[0].plot(range(15),100*g.whole_set_cover,mark+'-',label=LABEL[method],c=col,ms=4,lw=1);axs[1].plot(range(15),g.width_median,mark+'-',label=LABEL[method],c=col,ms=4,lw=1)
for ax in axs:ax.set_xticks(range(15),cells,rotation=60);ax.grid(alpha=.2);ax.legend(fontsize=8)
axs[0].axhline(95,c='black',ls='--',lw=1);axs[0].set_ylabel('Whole-set containment (%)');axs[0].set_ylim(-3,103);axs[1].set_ylabel('Median set width');axs[1].set_ylim(-.05,3.1);fig.savefig(F/'projection_containment_width.pdf');fig.savefig(F/'projection_containment_width.png',dpi=170);plt.close(fig)
print('All tables and three vector figures written.')
# Compact main-paper MAR comparison: declared primary grid, two feasible methods.
s=pd.read_csv(P/'mar_summary.csv');s=s[s.panel=='primary'];fig,axs=plt.subplots(2,3,figsize=(8.4,5.5),layout='constrained',sharex=True)
for col,reg in enumerate(['Q','L','P']):
 for n,ls in [(10000,'-'),(40000,'--')]:
  for method,mark,color in [('full_system','o','#176b8a'),('full_covariate','s','#bd681a')]:
   g=s[(s.regime==reg)&(s.n_each_labeled_block==n)&(s.method==method)].set_index('strength').reindex(['zero','local1','local4','fixed']);label=f'{LABEL[method]}, n={n//1000}k'
   axs[0,col].plot(range(4),100*g.cover,marker=mark,ls=ls,c=color,label=label,ms=4);axs[1,col].plot(range(4),100*g.failed,marker=mark,ls=ls,c=color,ms=4)
 axs[0,col].set_title('Regime '+reg);axs[0,col].axhline(95,c='black',ls=':',lw=1);axs[0,col].set_ylim(90,100);axs[1,col].set_ylim(-1,25);axs[1,col].set_xticks(range(4),['Zero','Local 1','Local 4','Fixed'],rotation=25);axs[1,col].set_xlabel('Relevance setting')
 for row in range(2):axs[row,col].grid(alpha=.2)
axs[0,0].set_ylabel('Coverage (%)');axs[1,0].set_ylabel('Fit failures (%)');axs[0,1].legend(fontsize=6.8,ncol=2,loc='lower center');fig.savefig(F/'mar_primary.pdf');fig.savefig(F/'mar_primary.png',dpi=180);plt.close(fig)
s=pd.read_csv(P/'mnar_summary.csv');d=pd.read_csv(P/'mnar_drift_diagnostic.csv');cells=[f'R{i:02d}' for i in range(1,13)];methods=['joint','sequential','MAR_diagnostic'];fig,(ax,bx)=plt.subplots(1,2,figsize=(8.2,4.9),layout='constrained');arr=s.pivot(index='cell_id',columns='method',values='cover').reindex(index=cells,columns=methods).to_numpy()*100
ax.imshow(arr,vmin=0,vmax=100,cmap='cividis',aspect='auto');ax.set_xticks(range(3),[LABEL[m] for m in methods]);ax.set_yticks(range(12),cells);ax.set_title('Primary grid: coverage (%)')
for i in range(12):
 for j in range(3):ax.text(j,i,f'{arr[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if arr[i,j]<50 else 'black')
g=s[s.method=='joint'].set_index('cell_id').reindex(cells);h=d[d.method=='joint'].set_index('cell_id').reindex(cells);yy=np.arange(12)
bx.errorbar(g.cover*100,yy,xerr=1.96*g.cover_mcse*100,fmt='o',label='Original joint set',color='#176b8a',ms=4);bx.scatter(h.oracle_drift_removed_coverage*100,yy,marker='x',label='Oracle drift removed',color='#bd681a',s=24);bx.axvline(95,ls='--',c='black',lw=1);bx.set_yticks(yy,cells);bx.invert_yaxis();bx.set_xlim(50,100);bx.set_xlabel('Coverage (%)');bx.set_title('Infeasible diagnostic');bx.legend(loc='lower left',fontsize=7);bx.grid(axis='x',alpha=.2);fig.savefig(F/'mnar_primary.pdf');fig.savefig(F/'mnar_primary.png',dpi=180);plt.close(fig)
