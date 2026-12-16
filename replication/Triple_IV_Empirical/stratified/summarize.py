from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
df=pd.read_csv(R/'replications.csv.gz')
key=['gamma','K','direction','recovery']
assert len(df)==7680 and not df.duplicated(['rep','missing_J']+key).any()
assert df.groupby('rep')[['mW','mJ','mH','mE']].nunique().eq(1).all().all()
assert (df.mJ==400).all()
df['bias']=df.root-.4
df['unbounded']=np.isinf(df.width).astype(int)
df['empty']=(df.geometry=='empty').astype(int)
df['finite_nonempty_width']=df.width.where((df.unbounded==0)&(df.empty==0))
rows=[]
for k,t in df.groupby(key+['missing_J']):
    rows.append(dict(zip(key+['missing_J'],k),N=len(t),roots=t.root.count(),mean_bias=t.bias.mean(),median_bias=t.bias.median(),bias_mcse=t.bias.sem(),score_bias=t.score.mean(),score_mcse=t.score.sem(),coverage=t.cover.mean(),coverage_mcse=t.cover.sem(),coverage_mc_lower=(t.cover.sum()+1.9208)/(len(t)+3.8416)-1.96*np.sqrt(t.cover.mean()*(1-t.cover.mean())/len(t)+3.8416/(4*len(t)**2))/(1+3.8416/len(t)),coverage_mc_upper=(t.cover.sum()+1.9208)/(len(t)+3.8416)+1.96*np.sqrt(t.cover.mean()*(1-t.cover.mean())/len(t)+3.8416/(4*len(t)**2))/(1+3.8416/len(t)),width_mean=t.width.mean(),width_median=t.width.median(),bounded_nonempty_width_mean=t.finite_nonempty_width.mean(),bounded_nonempty_N=t.finite_nonempty_width.count(),unbounded=t.unbounded.sum(),empty=t['empty'].sum(),failures=t.failed.sum()))
s=pd.DataFrame(rows);s.to_csv(R/'results.csv',index=False)
out=[]
for col,lo,hi in [('missing_J',3600,14400),('K',2,32),('gamma',.1,.4)]:
    ix=[x for x in key+['missing_J'] if x!=col]
    for k,t in df.groupby(ix):
        for v in ['bias','score','cover','unbounded','empty','failed','finite_nonempty_width']:
            p=t.pivot(index='rep',columns=col,values=v)
            d=(p[hi]-p[lo]).dropna()
            out.append({**dict(zip(ix,k)),'contrast':col,'low':lo,'high':hi,'metric':v,'pairs':len(d),'difference':d.mean(),'paired_mcse':d.sem()})
pd.DataFrame(out).to_csv(R/'paired.csv',index=False)
# Negative controls: oracle and MAR scores with fixed direction cannot use J.
for _,t in df[(df.direction=='fixed')&(df.recovery!='fit')].groupby(['rep','gamma','recovery']):
    assert t.cover.nunique()==1 and np.ptp(t.score)<1e-12
print(s.query("K==32 and direction=='joint'")[['gamma','recovery','missing_J','mean_bias','median_bias','coverage','width_mean','width_median','unbounded','failures']].to_string(index=False))
print(pd.DataFrame(out).query("contrast=='missing_J' and K==32 and direction=='joint' and recovery=='fit'").to_string(index=False))
