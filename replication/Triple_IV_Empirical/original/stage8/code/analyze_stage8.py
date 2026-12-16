"""All replicates, Monte Carlo uncertainty, matched comparisons, and integrity."""
from pathlib import Path
import json,hashlib,sys,itertools
import numpy as np
import pandas as pd
from scipy.stats import norm
R=Path(__file__).resolve().parents[2];S=R/'stage8'
def wilson(k,n):
    if not n:return np.nan,np.nan
    z=norm.ppf(.975);p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;rr=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return c-rr,c+rr
def main(kind):
    freeze=json.loads((S/'protocols/implementation_freeze.json').read_text())
    for name,h in freeze['hashes'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
    paths=sorted((S/'results'/kind).glob('*.csv.gz'))
    d=pd.concat([pd.read_csv(p,float_precision='round_trip') for p in paths],ignore_index=True) if paths else pd.read_csv(S/f'results/{kind}_replications.csv.gz',float_precision='round_trip')
    protocol=json.loads((S/'protocols/protocol.json').read_text());nr=protocol['replications'][kind]
    assert not d.duplicated(['cell_id','rep','method']).any()
    assert d.groupby(['cell_id','method']).size().eq(nr).all()
    assert len(d)==(60000 if kind=='rich' else 4500)
    assert d[['cell_id','rep']].drop_duplicates().shape[0]==(14000 if kind=='rich' else 1500)
    d=d.sort_values(['cell_id','rep','method']);d.to_csv(S/f'results/{kind}_replications.csv.gz',index=False)
    summary=[]
    for (cell,method),g in d.groupby(['cell_id','method']):
        ok=g[g.failed==0];lo,hi=wilson(g.cover.sum(),len(g))
        rr=dict(cell_id=cell,method=method,reps=len(g),coverage=g.cover.mean(),coverage_lo=lo,coverage_hi=hi,coverage_mcse=g.cover.std(ddof=1)/np.sqrt(len(g)),failure_rate=g.failed.mean(),failed=int(g.failed.sum()),success_coverage=ok.cover.mean(),successful=len(ok))
        if kind=='rich':
            rr.update(unbounded=g.unbounded.mean(),mean_finite_width=g.finite_width.mean(),median_finite_width=g.finite_width.median(),finite_count=int(g.finite_width.notna().sum()),median_width=np.median(np.where(g.unbounded,np.inf,g.finite_width.fillna(0))),full_space=g.full_space.mean() if 'full_space' in g else np.nan)
        else:rr.update(whole_set_coverage=g.whole_set_cover.mean(),full_space=g.full_space.mean(),mean_width=g.width.mean(),median_width=g.width.median(),width_mcse=g.width.std(ddof=1)/np.sqrt(len(g)),refinement_cap=g.refinement_cap.mean(),certificates=g.certificates.sum(),mean_seconds=g.seconds.mean())
        summary.append(rr)
    pd.DataFrame(summary).to_csv(S/f'results/{kind}_summary.csv',index=False)
    paired=[]
    for cell,g in d.groupby('cell_id'):
        for m1,m0 in itertools.combinations(sorted(g.method.unique()),2):
            aa=g[g.method==m1].set_index('rep').sort_index();bb=g[g.method==m0].set_index('rep').sort_index();assert aa.index.equals(bb.index)
            dd=aa.cover-bb.cover;rr=dict(cell_id=cell,method_1=m1,method_0=m0,coverage_difference=dd.mean(),coverage_difference_mcse=dd.std(ddof=1)/np.sqrt(len(dd)),failure_difference=(aa.failed-bb.failed).mean())
            if kind=='projection':ww=aa.width-bb.width;rr.update(width_difference=ww.mean(),width_difference_mcse=ww.std(ddof=1)/np.sqrt(len(ww)))
            else:
                keep=aa.finite_width.notna()&bb.finite_width.notna();ww=aa.loc[keep,'finite_width']-bb.loc[keep,'finite_width']
                rr.update(finite_pairs=int(keep.sum()),finite_pair_width_difference=ww.mean(),finite_pair_width_mcse=ww.std(ddof=1)/np.sqrt(len(ww)) if len(ww)>1 else np.nan)
            paired.append(rr)
    pd.DataFrame(paired).to_csv(S/f'results/{kind}_paired.csv',index=False)
    d[d.failed==1].groupby(['cell_id','method','reason'],dropna=False).size().rename('count').reset_index().to_csv(S/f'results/{kind}_failures.csv',index=False)
    if kind=='rich':
        d[d.method.str.startswith('selected_finite')].groupby(['cell_id','method','model'],dropna=False).size().rename('count').reset_index().to_csv(S/'results/dictionary_selection.csv',index=False)
    else:
        a=d[d.method=='adaptive_UL'];f=d[d.method=='fixed_UL'];assert np.all(a.width.to_numpy()<=f.width.to_numpy()+1e-6)
    integrity=dict(rows=len(d),datasets=d[['cell_id','rep']].drop_duplicates().shape[0],cells=d.cell_id.nunique(),replications=nr,all_expected_keys=True,frozen_hashes_unchanged=True,failures=int(d.failed.sum()))
    (S/f'audit/{kind}_integrity.json').write_text(json.dumps(integrity,indent=2))
    (S/f'audit/{kind}_batch_hashes.json').write_text(json.dumps([dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths],indent=2))
    print(json.dumps(integrity));print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main(sys.argv[1])
