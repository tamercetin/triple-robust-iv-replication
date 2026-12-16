"""Complete-grid summaries, paired uncertainty and integrity checks; no selected-cell filtering."""
from pathlib import Path
import pandas as pd,numpy as np,json,csv,math,hashlib
R=Path(__file__).resolve().parents[2];OUT=R/'stage6/results';Z=1.959963984540054

def wilson(p,n):
    den=1+Z*Z/n;mid=(p+Z*Z/(2*n))/den;rad=Z*np.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/den
    return mid-rad,mid+rad

def family(name,meta,reps,primary,expected):
    paths=sorted((OUT/name).glob('*.csv.gz'));raw=pd.concat([pd.read_csv(p,low_memory=False) for p in paths],ignore_index=True) if paths else pd.read_csv(OUT/f'{name}_replications.csv.gz',low_memory=False)
    assert len(raw)==expected,(name,len(raw),expected)
    assert not raw.duplicated(['cell_id','rep','method']).any()
    assert set(raw.cell_id)==set(meta.cell_id)
    assert raw.groupby(['cell_id','method']).size().eq(reps).all()
    assert raw.groupby(['cell_id','method']).rep.apply(lambda x:set(x)==set(range(reps))).all()
    # Verify paired information access and invariant label ledgers.
    budgets=[c for c in raw if c.startswith('labels') or c in ['records_total','n','M','K','strata']]
    assert raw.groupby(['cell_id','rep'])[budgets].nunique().le(1).all().all()
    indicators=['cover','failed','unbounded','reject_2','reject_25','reject_08','whole_set_cover','full_space','empty','disconnected','near_degenerate','psd_adjustment']
    continuous=['root','finite_width','width','moment_true','variance_true','standardized_moment','score_drift','population_variance','estimated_variance_true','standardized_population_drift','causal_leakage','bridge_error','recovery_residual','true_weight_error','max_weight_gap','max_joint_gap','endpoint_certificates']+budgets
    if name in ['mar','mnar']:
        tau=1.5 if name=='mar' else .4;raw['root_error']=raw.root-tau;raw['absolute_root_error']=abs(raw.root_error);continuous+=['root_error','absolute_root_error']
    rows=[]
    for (cell,method),g in raw.groupby(['cell_id','method']):
        row=dict(cell_id=cell,method=method,replications=len(g))
        for c in indicators:
            if c not in g:continue
            p=g[c].mean();row[c]=p;row[c+'_mcse']=np.sqrt(p*(1-p)/len(g));row[c+'_wilson_low'],row[c+'_wilson_high']=wilson(p,len(g))
        if 'geometry' in g:
            for c in ['interval','disconnected','half_line','whole_line','empty','singleton']:row['geometry_'+c]=(g.geometry==c).mean()
        ok=g.failed==0;row['successful_replications']=int(ok.sum());row['cover_given_success']=g.loc[ok,'cover'].mean()
        for c in continuous:
            if c not in g:continue
            v=g[c].replace([np.inf,-np.inf],np.nan).dropna();row[c+'_valid_n']=len(v)
            row[c+'_mean']=v.mean();row[c+'_median']=v.median();row[c+'_sd']=v.std(ddof=1);row[c+'_mcse']=v.std(ddof=1)/np.sqrt(len(v)) if len(v) else np.nan
        if 'root_error' in g:row['root_rmse_finite']=np.sqrt(np.nanmean(g.root_error**2))
        if name=='mar':
            row['empirical_moment_variance']=g.moment_true.var(ddof=1);row['mean_estimated_mean_variance']=np.mean(g.variance_true/g.n)
            row['variance_ratio']=row['mean_estimated_mean_variance']/row['empirical_moment_variance']
        if name=='mnar':row['variance_ratio_mean']=(g.estimated_variance_true/g.population_variance).mean()
        rows.append(row)
    summary=pd.DataFrame(rows).merge(meta,on='cell_id',validate='many_to_one',suffixes=('','_design'));summary.to_csv(OUT/f'{name}_summary.csv',index=False)
    pairs=[]
    for cell,g in raw.groupby('cell_id'):
        for other in sorted(set(g.method)-{primary}):
            a=g[g.method==primary].set_index('rep');b=g[g.method==other].set_index('rep');assert a.index.equals(b.index)
            row=dict(cell_id=cell,primary=primary,comparator=other,replications=reps)
            for measure in indicators+['finite_width','width','absolute_root_error']:
                if measure not in g:continue
                v=(a[measure]-b[measure]).replace([np.inf,-np.inf],np.nan).dropna();row[measure+'_difference']=v.mean();row[measure+'_paired_mcse']=v.std(ddof=1)/np.sqrt(len(v)) if len(v) else np.nan;row[measure+'_paired_n']=len(v)
            pairs.append(row)
    pd.DataFrame(pairs).merge(meta,on='cell_id',validate='many_to_one').to_csv(OUT/f'{name}_paired.csv',index=False)
    fail=raw[raw.failed==1].groupby(['cell_id','method','reason'],dropna=False).size().reset_index(name='count');fail.to_csv(OUT/f'{name}_failures.csv',index=False)
    raw.to_csv(OUT/f'{name}_replications.csv.gz',index=False)
    return dict(datasets=int(raw[['cell_id','rep']].drop_duplicates().shape[0]),method_evaluations=len(raw),failures=int(raw.failed.sum()),cells=len(meta),methods=sorted(raw.method.unique()),all_prespecified_rows_retained=True)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--family',choices=['mar','mnar','projection','all'],default='all');a=p.parse_args()
    configs={'mar':('next_study/cells.csv',1000,'full_system',252000),'mnar':('stage6/protocols/MNAR_cells.csv',1000,'joint',122000),'projection':('stage6/protocols/MNAR_projection_cells.csv',500,'projection_CP',22500)}
    for name,conf in configs.items():
        if a.family not in [name,'all']:continue
        meta=pd.read_csv(R/conf[0]);result=family(name,meta,*conf[1:]);(OUT/f'{name}_integrity.json').write_text(json.dumps(result,indent=2));print(name,result)
if __name__=='__main__':main()
