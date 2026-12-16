"""Complete-grid analysis, matched contrasts, and reproduction integrity."""
from pathlib import Path
import hashlib,json,itertools
import numpy as np
import pandas as pd
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]

def wilson(k,n):
    if not n:return (np.nan,np.nan)
    z=norm.ppf(.975);p=k/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den;rr=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (c-rr,c+rr)

def main():
    protocol=json.loads((R/'stage7/protocols/protocol.json').read_text())
    freeze=json.loads((R/'stage7/protocols/implementation_freeze.json').read_text())
    for p,h in freeze['hashes'].items():assert hashlib.sha256((R/p).read_bytes()).hexdigest()==h,p
    integrity={};batchhash=[]
    for kind in ['rich','projection']:
        paths=sorted((R/'stage7/results'/kind).glob('*.csv.gz'))
        d=pd.concat([pd.read_csv(p,float_precision="round_trip") for p in paths],ignore_index=True) if paths else pd.read_csv(R/f'stage7/results/{kind}_replications.csv.gz',float_precision='round_trip')
        assert not d.duplicated(['cell_id','rep','method']).any()
        assert d.groupby(['cell_id','method']).size().eq(protocol['replications'][kind]).all()
        assert d.cell_id.nunique()==(24 if kind=='rich' else 15)
        expected=124000 if kind=='rich' else 9000;assert len(d)==expected,(kind,len(d))
        d.sort_values(['cell_id','rep','method']).to_csv(R/f'stage7/results/{kind}_replications.csv.gz',index=False)
        for p in paths:batchhash.append(dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        ss=[]
        for (cell,method),g in d.groupby(['cell_id','method']):
            ok=g[g.failed==0];lo,hi=wilson(int(g.cover.sum()),len(g));cl,ch=wilson(int(ok.cover.sum()),len(ok))
            rr=dict(cell_id=cell,method=method,reps=len(g),coverage=g.cover.mean(),coverage_lo=lo,coverage_hi=hi,coverage_mcse=np.sqrt(g.cover.var(ddof=1)/len(g)),failed=int(g.failed.sum()),failure_rate=g.failed.mean(),successful=len(ok),coverage_success=ok.cover.mean(),success_lo=cl,success_hi=ch)
            if kind=='rich':
                rr.update(reject_08=g.reject_08.mean(),unbounded=g.unbounded.mean(),empty=(g.geometry=='empty').mean(),disconnected=(g.geometry=='disconnected').mean(),finite_count=g.finite_width.notna().sum(),median_finite_width=g.finite_width.median(),mean_finite_width=g.finite_width.mean(),median_width=np.median(np.where(g.unbounded, np.inf, g.finite_width.fillna(0))),median_root=g.root.median())
                if method.startswith('repaired') and len(ok):
                    rr.update(mean_training_variance_fraction=((ok.recovery_variance+ok.projection_variance)/(ok.recovery_variance+ok.projection_variance+ok.evaluation_variance)).mean(),min_recovery_z=ok.min_recovery_z.min())
            else:rr.update(whole_set_coverage=g.whole_set_cover.mean(),full_space=g.full_space.mean(),mean_width=g.width.mean(),median_width=g.width.median(),empty=g["empty"].mean(),endpoint_certificates=g.endpoint_certificates.sum(),max_dual_residual_penalty=g.max_dual_residual_penalty.max())
            ss.append(rr)
        s=pd.DataFrame(ss);s.to_csv(R/f'stage7/results/{kind}_summary.csv',index=False)
        paired=[]
        for cell,g in d.groupby('cell_id'):
            for m1,m0 in itertools.combinations(sorted(g.method.unique()),2):
                a=g[g.method==m1].set_index('rep');b=g[g.method==m0].set_index('rep');assert a.index.equals(b.index)
                diff=a.cover-b.cover
                rr=dict(cell_id=cell,method_1=m1,method_0=m0,reps=len(diff),coverage_difference=diff.mean(),coverage_difference_mcse=diff.std(ddof=1)/np.sqrt(len(diff)))
                if kind=='projection':dd=a.width-b.width;rr.update(mean_width_difference=dd.mean(),width_difference_mcse=dd.std(ddof=1)/np.sqrt(len(dd)))
                else:
                    finite=a.finite_width.notna()&b.finite_width.notna();dd=a.loc[finite,'finite_width']-b.loc[finite,'finite_width'];rr.update(finite_pairs=int(finite.sum()),mean_width_difference_finite_pairs=dd.mean(),width_difference_mcse_finite_pairs=dd.std(ddof=1)/np.sqrt(len(dd)) if len(dd)>1 else np.nan)
                paired.append(rr)
        pd.DataFrame(paired).to_csv(R/f'stage7/results/{kind}_paired.csv',index=False)
        d[d.failed==1].groupby(['cell_id','method','reason'],dropna=False).size().rename('count').reset_index().to_csv(R/f'stage7/results/{kind}_failures.csv',index=False)
        integrity[kind]=dict(rows=len(d),datasets=d[['cell_id','rep']].drop_duplicates().shape[0],cells=d.cell_id.nunique(),unique_keys=True,all_expected_replications=True,failures=int(d.failed.sum()))
    if batchhash:(R/'stage7/audit/batch_hashes.json').write_text(json.dumps(batchhash,indent=2))
    (R/'stage7/audit/results_integrity.json').write_text(json.dumps(dict(frozen_code_unchanged=True,**integrity),indent=2))
    print(json.dumps(integrity,indent=2))
    s=pd.read_csv(R/'stage7/results/rich_summary.csv')
    print(s[s.method.isin(['joint','sequential','repaired_full','repaired_omit_training'])][['cell_id','method','coverage','failure_rate','coverage_success','median_width','unbounded']].to_string(index=False))
    s=pd.read_csv(R/'stage7/results/projection_summary.csv');print(s[['cell_id','method','coverage','whole_set_coverage','full_space','median_width','failure_rate']].to_string(index=False))
if __name__=='__main__':main()
