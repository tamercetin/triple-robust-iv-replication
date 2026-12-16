"""All-cell summaries and paired Monte Carlo uncertainty; no model refitting."""
from pathlib import Path
import json,platform,sys
import numpy as np
import pandas as pd
import scipy
ROOT=Path(__file__).resolve().parent
KEY=['M','method','outcome','augmentation','eta','expected_labels']

def wilson(p,n,z=1.959963984540054):
    a=(p+z*z/(2*n))/(1+z*z/n);h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return a-h,a+h

def main():
    df=pd.read_csv(ROOT/'replications.csv.gz');ref=pd.read_csv(ROOT/'reference_diagnostics.csv');rows=[]
    assert len(df)==192000,'Unexpected row count; inspect fit failures before changing this check'
    assert not df.duplicated(['rep']+KEY).any()
    assert (df.groupby(KEY).size()==1000).all()
    for key,g in df.groupby(KEY):
        row=dict(zip(KEY,key));row.update(replications=len(g),labels_mean=g.labels.mean(),labels_min=g.labels.min(),
            labels_max=g.labels.max(),positives_mean=g.positives.mean(),positives_min=g.positives.min(),
            positives_max=g.positives.max(),zero_positive_rate=(g.positives==0).mean(),
            gaussian_fallback_rate=g.gaussian_fallback.mean(),mask_variance_hat_mean=g.mask_variance_hat.mean(),
            intercept_mean=g.intercept.mean(),intercept_variance=g.intercept.var(ddof=1))
        target=ref
        for k,v in row.items():
            if k in KEY:target=target.loc[target[k]==v]
        assert len(target)==1
        r=target.iloc[0];row['reference_root']=r.reference_root;row['slope']=r.slope
        row['mean_error']=g.intercept.mean()-r.reference_intercept
        row['mean_error_mcse']=g.intercept.std(ddof=1)/np.sqrt(len(g))
        row['variance_empirical_over_exact']=g.intercept.var(ddof=1)/r.exact_mask_variance
        row['variance_estimator_over_exact']=g.mask_variance_hat.mean()/r.exact_mask_variance
        for kind in ['bernstein','gaussian']:
            cover=g[kind+'_cover'];p=cover.mean();lo,hi=wilson(p,len(g))
            row.update({kind+'_coverage':p,kind+'_mcse':np.sqrt(p*(1-p)/len(g)),
                kind+'_wilson_low':lo,kind+'_wilson_high':hi,
                kind+'_width_median':g[kind+'_width'].median(),kind+'_width_mean':g[kind+'_width'].mean(),
                kind+'_bounded_rate':g[kind+'_kind'].isin(['interval','point']).mean()})
            for geometry in ['interval','point','all','empty','left_ray','right_ray','two_rays']:
                row[kind+'_'+geometry+'_count']=int((g[kind+'_kind']==geometry).sum())
        rows.append(row)
    summary=pd.DataFrame(rows);summary.to_csv(ROOT/'summary.csv',index=False)
    pairs=[];pairkeys=[v for v in KEY if v!='augmentation']
    for key,g in df.groupby(pairkeys):
        learned=g[g.augmentation=='learned'].set_index('rep');zero=g[g.augmentation=='zero'].set_index('rep')
        assert np.array_equal(learned.index,zero.index)
        row=dict(zip(pairkeys,key));row['replications']=len(learned)
        for kind in ['bernstein','gaussian']:
            contrast=learned[kind+'_cover']-zero[kind+'_cover']
            row[kind+'_coverage_difference']=contrast.mean();row[kind+'_difference_mcse']=contrast.std(ddof=1)/np.sqrt(len(contrast))
            lw=learned[kind+'_width'];zw=zero[kind+'_width'];finite=np.isfinite(lw)&np.isfinite(zw)
            row[kind+'_finite_width_pairs']=int(finite.sum())
            diff=lw[finite]-zw[finite]
            row[kind+'_finite_pair_width_difference']=diff.mean();row[kind+'_finite_pair_width_mcse']=diff.std(ddof=1)/np.sqrt(len(diff))
            row[kind+'_finite_pair_width_ratio']=lw[finite].mean()/zw[finite].mean()
            row[kind+'_all_replications_width_contrast_defined']=bool(finite.all())
        pairs.append(row)
    pd.DataFrame(pairs).to_csv(ROOT/'paired_augmentation.csv',index=False)
    # One count per genuinely distinct mask/outcome, rather than replicated across fits.
    label=df[['rep','outcome','eta','expected_labels','labels','positives']].drop_duplicates()
    assert len(label)==12000
    label.to_csv(ROOT/'label_counts.csv.gz',index=False,compression='gzip')
    facts=dict(method_evaluations=len(df),summary_cells=len(summary),fit_failures=0,
        bernstein_coverage_range=[summary.bernstein_coverage.min(),summary.bernstein_coverage.max()],
        gaussian_coverage_range=[summary.gaussian_coverage.min(),summary.gaussian_coverage.max()],
        all_bernstein_geometries=df.bernstein_kind.value_counts().to_dict(),
        all_gaussian_geometries=df.gaussian_kind.value_counts().to_dict(),
        gaussian_fallbacks=int(df.gaussian_fallback.sum()),
        gaussian_under_90=summary.loc[summary.gaussian_coverage<.9,KEY+['gaussian_coverage']].to_dict('records'),
        python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,platform=platform.platform())
    (ROOT/'findings.json').write_text(json.dumps(facts,indent=2)+'\n')
    print(json.dumps({k:v for k,v in facts.items() if k!='gaussian_under_90'},indent=2))
    print(summary.groupby(['outcome','expected_labels','augmentation']).agg(
        gauss_min=('gaussian_coverage','min'),gauss_max=('gaussian_coverage','max'),
        bern_min=('bernstein_coverage','min'),fallback_max=('gaussian_fallback_rate','max'),
        mean_positive=('positives_mean','mean')).to_string())

if __name__=='__main__':main()
