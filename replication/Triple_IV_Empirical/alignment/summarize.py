from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parent
df=pd.read_csv(ROOT/'replications.csv.gz')
assert len(df)==4000 and not df.duplicated(['rep','case','method']).any()
blocks=[v for v in df if v.endswith(('_m','_n'))]
assert df.groupby('rep')[blocks].nunique().eq(1).all().all()
df['absolute']=df.std_drift.abs()
def rms(x): return np.sqrt(np.mean(x*x))
rows=[]
for (case,method),t in df.groupby(['case','method']):
    d=t.std_drift.dropna(); r=rms(d); geometry=t.geometry.value_counts()
    rows.append(dict(case=case,method=method,n=len(t),success=len(d),cover=t.cover.mean(),cover_mcse=t.cover.sem(),cover_success=t.loc[t.failed==0,'cover'].mean(),signed=d.mean(),signed_mcse=d.sem(),mean_abs=d.abs().mean(),rms=r,rms_mcse=(d*d).sem()/(2*r),finite_n=t.finite_width.count(),finite_mean=t.finite_width.mean(),finite_median=t.finite_width.median(),unconditional_mean=t.set_length.mean(),unbounded=t.unbounded.sum(),whole=t.whole_line.sum(),whole_success=((t.whole_line==1)&(t.failed==0)).sum(),disconnected=geometry.get('disconnected',0),half_line=geometry.get('half_line',0),empty=t['empty'].sum(),singleton=geometry.get('singleton',0),failures=t.failed.sum()))
summary=pd.DataFrame(rows)
summary.to_csv(ROOT/'summary.csv',index=False)
contrasts=[]
for metric in ['cover','std_drift','rms','absolute','finite_width','failed','unbounded','whole_line','empty']:
    p=df.pivot(index='rep',columns=['case','method'],values='std_drift' if metric=='rms' else metric)
    for cname,cases,sign in [('aligned',['aligned'],[1]),('mixed',['mixed'],[1]),('mixed_minus_aligned',['mixed','aligned'],[1,-1])]:
        cols=[(c,m) for c in cases for m in ('joint','sequential')]
        complete=p[cols].dropna()
        coef=np.array([s*d for s in sign for d in [1,-1]])
        x=complete.to_numpy()
        if metric=='rms':
            means=np.sqrt((x*x).mean(0))
            diff=coef@means
            influence=((x*x-means**2)/(2*means))@coef
        else:
            influence=x@coef
            diff=influence.mean()
        se=influence.std(ddof=1)/np.sqrt(len(x))
        contrasts.append(dict(metric=metric,contrast=cname,n=len(x),estimate=diff,mcse=se,mc_low=diff-1.96*se,mc_high=diff+1.96*se))
contrasts=pd.DataFrame(contrasts)
contrasts.to_csv(ROOT/'paired_contrasts.csv',index=False)
print(summary.to_string(index=False))
print(contrasts[contrasts.metric.isin(['cover','std_drift','rms','finite_width'])].to_string(index=False))
