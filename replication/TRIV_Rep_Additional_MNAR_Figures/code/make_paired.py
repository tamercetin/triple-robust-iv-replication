"""Paired Monte Carlo comparisons, with pointwise Monte Carlo intervals."""
from plot_style import *
from scipy.stats import norm

def main():
    summary,raw,paired=load();rows=[]
    for cell in ORDER:
        sub=raw[raw.cell_id==cell]
        j=sub[sub.method=='joint'].set_index('rep').sort_index()
        s=sub[sub.method=='sequential'].set_index('rep').sort_index()
        assert np.array_equal(j.index,s.index)
        delta=j.cover.to_numpy()-s.cover.to_numpy()
        diff=delta.mean();se=delta.std(ddof=1)/np.sqrt(len(delta))
        mask=np.isfinite(j.finite_diameter)&np.isfinite(s.finite_diameter)
        x=j.loc[mask,'finite_diameter'].to_numpy();z=s.loc[mask,'finite_diameter'].to_numpy()
        ratio=x.mean()/z.mean()
        se_log=np.std(x-ratio*z,ddof=1)/(np.sqrt(len(x))*z.mean()*ratio)
        lo,hi=np.exp(np.log(ratio)+np.array([-1,1])*norm.ppf(.975)*se_log)
        ref=paired[paired.cell_id==cell].iloc[0]
        assert abs(ref.coverage_joint_minus_sequential-diff)<1e-12
        assert abs(ref.coverage_difference_mcse-se)<1e-12
        rows.append(dict(cell_id=cell,expected_evaluation_labels=j.nE.iloc[0]*.1,
          coverage_difference_pp=100*diff,coverage_mcse_pp=100*se,
          coverage_lower_pp=100*(diff-norm.ppf(.975)*se),
          coverage_upper_pp=100*(diff+norm.ppf(.975)*se),
          mean_diameter_ratio=ratio,diameter_ratio_lower=lo,diameter_ratio_upper=hi,
          log_diameter_ratio_mcse=se_log,finite_pairs=len(x),coverage_pairs=len(delta)))
    data=pd.DataFrame(rows);data.to_csv(DATA/'fig04_paired.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(7.2,6.6),sharey=True)
    fig.subplots_adjust(left=.14,right=.96,bottom=.22,top=.82,wspace=.44)
    ys=np.array([11,10,9,8,7,6,4.5,3.5,2.5,1.5,.5])
    for ax in axs:
        clean(ax,grid='x');ax.set_ylim(-.2,11.9)
        ax.set_yticks(ys)
        for y in ys:ax.axhline(y,color='#ececec',lw=.6,zorder=0)
        ax.axhline(5.25,color='#a0a0a0',lw=.6,ls='--')
        ax.tick_params(axis='y',length=0)
    axs[0].set_yticklabels(ORDER)
    axs[0].axvline(0,color=GRAY,lw=.85,ls='--')
    axs[1].axvline(1,color=GRAY,lw=.85,ls='--')
    d=data.coverage_difference_pp.to_numpy()
    axs[0].errorbar(d,ys,xerr=np.vstack([d-data.coverage_lower_pp,data.coverage_upper_pp-d]),
       fmt='o',mfc=BLACK,mec=BLACK,color=BLACK,ms=4.5,capsize=2.5,elinewidth=1.05,zorder=3)
    r=data.mean_diameter_ratio.to_numpy()
    axs[1].errorbar(r,ys,xerr=np.vstack([r-data.diameter_ratio_lower,data.diameter_ratio_upper-r]),
       fmt='o',mfc=BLACK,mec=BLACK,color=BLACK,ms=4.5,capsize=2.5,elinewidth=1.05,zorder=3)
    axs[0].set_xlim(-19,4);axs[0].set_xticks([-15,-10,-5,0])
    axs[1].set_xlim(.90,1.05);axs[1].set_xticks([.90,.95,1,1.05]);axs[1].xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:.2f}'))
    axs[0].set_xlabel('Coverage difference\nJoint minus sequential (percentage points)',labelpad=9)
    axs[1].set_xlabel('Ratio of mean finite diameters\nJoint / sequential',labelpad=9)
    label(axs[0],'A','Coverage difference')
    label(axs[1],'B','Confidence-set diameter')
    fig.text(.14,.94,'Matched estimator comparisons',fontsize=15,weight='semibold')
    fig.text(.14,.895,'Points and pointwise 95% Monte Carlo intervals',fontsize=10,color=GRAY)
    fig.text(.14,.06,'B: equal block sizes.  R: additional training.  B0: shared baseline.\nFinite pairs: 987 at B0; 1,000 elsewhere. Coverage uses all 1,000 pairs.',fontsize=9,color=GRAY)
    save(fig,'fig04_paired')

if __name__=='__main__':main()
