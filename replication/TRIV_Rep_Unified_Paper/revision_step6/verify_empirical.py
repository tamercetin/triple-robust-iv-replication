"""Reaggregate retained replication records; no simulation or retuning."""
from pathlib import Path
import hashlib,json,math
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent

def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    c=(p+z*z/(2*n))/den;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [c-h,c+h]

def main():
    datasets={};summaries=[];checked=0;inputs={};aggregates={}
    for stage,kind in [(6,'mar'),(6,'mnar'),(6,'projection'),(7,'rich'),(7,'projection'),(8,'rich'),(8,'projection')]:
        path=ROOT/f'stage{stage}/results/{kind}_replications.csv.gz'
        d=pd.read_csv(path,low_memory=False,float_precision='round_trip')
        assert not d.duplicated(['cell_id','rep','method']).any()
        key=f'stage{stage}_{kind}';datasets[key]=d
        inputs[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        saved=pd.read_csv(ROOT/f'stage{stage}/results/{kind}_summary.csv')
        for (cell,method),x in d.groupby(['cell_id','method']):
            n=len(x);k=int(x.cover.sum());p=k/n;f=int(x.failed.sum())
            row=dict(study=key,cell_id=cell,method=method,replications=n,covered=k,
                     coverage=p,coverage_mcse=math.sqrt(p*(1-p)/(n if stage==6 else n-1)),
                     coverage_wilson_low=wilson(k,n)[0],coverage_wilson_high=wilson(k,n)[1],
                     failed=f,fallback_rate=f/n,successful=n-f,
                     success_coverage=float(x.loc[x.failed==0,'cover'].mean()))
            ref=saved[(saved.cell_id==cell)&(saved.method==method)]
            assert len(ref)==1,(key,cell,method)
            ref=ref.iloc[0]
            for field,source in [('replications','replications' if stage==6 else 'reps'),
                                 ('coverage','cover' if stage==6 else 'coverage'),
                                 ('coverage_mcse','cover_mcse' if stage==6 else 'coverage_mcse'),
                                 ('fallback_rate','failed' if stage==6 else 'failure_rate')]:
                if source in ref:
                    assert np.isclose(row[field],ref[source],rtol=0,atol=2e-14),(key,cell,method,field,row[field],ref[source])
                    checked+=1
            if 'whole_set_cover' in x:
                row['whole_set_coverage']=x.whole_set_cover.mean()
                assert np.isclose(row['whole_set_coverage'],ref['whole_set_cover' if stage==6 else 'whole_set_coverage'])
                row['full_space']=x.full_space.mean();row['mean_width']=x.width.mean()
            else:
                # The retained positive-width summaries exclude empty/unbounded sets.
                row['finite_count']=int(np.isfinite(x.finite_width).sum())
                row['median_finite_width']=x.finite_width.median()
                if stage>=7:
                    row['median_width']=x.finite_width.fillna(np.inf).median()
                    assert np.isclose(row['median_width'],ref.median_width,equal_nan=True)
            summaries.append(row)
        aggregates[key]=dict(independent_datasets=len(d[['cell_id','rep']].drop_duplicates()),
          method_evaluations=len(d),failed=int(d.failed.sum()),
          failure_reasons={str(k):int(v) for k,v in d.loc[d.failed==1,'reason'].value_counts().items()})
    pd.DataFrame(summaries).to_csv(HERE/'recomputed_cell_summary.csv',index=False)
    pairs=[]
    def paired(key,cell,first,second,field,finite=False):
        d=datasets[key];x=d[d.cell_id==cell]
        a=x[x.method==first].set_index('rep')[field];b=x[x.method==second].set_index('rep')[field]
        assert a.index.equals(b.index),(key,cell,first,second)
        keep=np.isfinite(a)&np.isfinite(b) if finite else np.ones(len(a),bool)
        delta=(a-b)[keep]
        out=dict(study=key,cell_id=cell,first=first,second=second,outcome=field,
                 all_pairs=len(a),used_pairs=len(delta),finite_pairs_only=finite,
                 difference=delta.mean(),mcse=delta.std(ddof=1)/math.sqrt(len(delta)))
        pairs.append(out);return out
    paired('stage6_mnar','R11','joint','sequential','cover')
    paired('stage6_mnar','R12','joint','sequential','cover')
    paired('stage7_rich','R12','repaired_full','joint','cover')
    for c in ['R08','R10','R12']:
        paired('stage7_rich',c,'repaired_full','repaired_omit_training','cover')
    for c in ['R06','R10','R12']:
        paired('stage8_rich',c,'saturated','pooled_selected','finite_width',True)
    paired('stage7_projection','P15','projection_CP','coherent_CP','width')
    paired('stage8_projection','P15','fixed_UL','adaptive_UL','width')
    paired('stage8_projection','P15','adaptive_UL','coherent_CP','width')
    pd.DataFrame(pairs).to_csv(HERE/'recomputed_paired_comparisons.csv',index=False)
    d=datasets['stage6_mnar'];r21=d[(d.cell_id=='R21')&(d.method=='joint')]
    assert (int(r21.cover.sum()),int(r21.failed.sum()),int(r21.loc[r21.failed==0,'cover'].sum()))==(969,872,97)
    assert aggregates['stage6_mnar']['failed']==4583
    assert set(aggregates['stage6_mnar']['failure_reasons'])=={'recovery critic Gram gate'}
    p6=datasets['stage6_projection'];cp=p6[p6.method=='projection_CP']
    assert int(cp.full_space.sum())==7498 and int(cp.whole_set_cover.sum())==7500
    p8=datasets['stage8_projection'];ad=p8[p8.method=='adaptive_UL']
    assert int(ad.whole_set_cover.sum())==1500 and int(ad.failed.sum())==0
    original_cells=[f'R{i:02d}' for i in range(1,25)]
    s8=datasets['stage8_rich'];pooled_fallback={}
    for method in ['saturated','pooled_A','pooled_selected']:
        x=s8[(s8.cell_id.isin(original_cells))&(s8.method==method)]
        assert len(x)==12000
        pooled_fallback[method]=dict(n=len(x),failed=int(x.failed.sum()),rate=x.failed.mean())
    for key,expected in {'stage6_mar':(42000,252000),'stage6_mnar':(24000,122000),
                         'stage6_projection':(7500,22500),'stage7_rich':(24000,124000),
                         'stage7_projection':(3000,9000),'stage8_rich':(14000,60000),
                         'stage8_projection':(1500,4500)}.items():
        assert (aggregates[key]['independent_datasets'],aggregates[key]['method_evaluations'])==expected
    out=dict(status='passed',scope='Saved-record reaggregation, not a new experiment or verification of asymptotic hypotheses.',
             new_datasets=0,summary_fields_compared=checked,input_sha256=inputs,
             aggregates=aggregates,stage8_original_24_cell_fallback=pooled_fallback,
             paired_comparisons=pairs,
             boundary_uncertainty='Report cellwise Wilson intervals; no pooled binomial confidence claim for nonidentically distributed cells.')
    (HERE/'empirical_verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'status':out['status'],'summary_fields_compared':checked,'aggregates':aggregates,'paired_comparisons':pairs},indent=2))

if __name__=='__main__':main()
