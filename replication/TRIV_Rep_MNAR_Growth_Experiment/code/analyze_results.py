#!/usr/bin/env python3
"""Aggregate every prespecified replication; never drop failed confidence sets."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'results/confirmatory'

def wilson(x,n):
    z=norm.ppf(.975); p=x/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return mid-half,mid+half

def mcse(x):
    x=np.asarray(x,dtype=float)
    return np.std(x,ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan

def main():
    files=sorted(RAW.glob('*.csv.gz'))
    if not files: raise RuntimeError('No replication records')
    df=pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
    protocol=json.loads((RAW/'protocol.json').read_text())
    expected={(c['cell_id'],m,r) for c in protocol['cells'] for m in protocol['methods'] for r in range(protocol['replications'])}
    actual=set(zip(df.cell_id,df.method,df.rep))
    assert len(df)==len(expected)==len(actual) and actual==expected, 'missing/duplicate replication'
    assert (df.loc[df.failed==1,'cover']==1).all()
    assert np.isinf(df.loc[df.failed==1,'diameter']).all()
    success=df[df.failed==0]
    assert success[['bias_identity_error','alternative_identity_error']].max().max()<1e-10
    assert (success.score_drift.abs() <= success.bias_bound_calibration_representer+1e-10).all()
    assert (success.score_drift.abs() <= success.bias_bound_weight_recovery+1e-10).all()
    for gap in ['weight_gap','head_gap','direction_gap']:
        assert (success[gap] <= success.numerical_tolerance*(1+1e-8)).all()
    for (_,rep),g in df.groupby(['cell_id','rep']):
        assert len(g)==2
        for k in ['labels_weight','labels_joint','labels_heads','labels_evaluation','lambda_value']:
            assert g[k].nunique()==1, 'unpaired estimator information'
    rows=[]
    metrics=['standardized_population_bias','rK','eH','rT','rW',
      'minimum_norm_weight_error','regularized_weight_error','physical_weight_error',
      'exact_representer_error','instrument_error_limit','instrument_error_regularized',
      'representer_error_limit','representer_error_regularized',
      'normalized_instrument_error_limit','normalized_instrument_error_regularized',
      'relative_instrument_error_limit','relative_instrument_error_regularized',
      'normalized_conditional_residual','normalized_recovery_residual',
      'head_coefficient_error_limit','head_coefficient_error_regularized',
      'structural_bias','observation_bias','score_drift',
      'bias_bound_weight_recovery','bias_bound_calibration_representer',
      'population_variance','estimated_variance_true','variance_ratio']
    for (cell,method),g in df.groupby(['cell_id','method'],sort=True):
        s=g[g.failed==0]; n=len(g); lo,hi=wilson(int(g.cover.sum()),n)
        row={k:g.iloc[0][k] for k in ['cell_id','method','allocation','ell','nW','nJ','nH','nE','records_total','lambda_value','numerical_tolerance']}
        row.update(replications=n,successful_fits=len(s),coverage=g.cover.mean(),coverage_mcse=mcse(g.cover),
           coverage_wilson_lower=lo,coverage_wilson_upper=hi,
           successful_fit_coverage=s.cover.mean(),failed_frequency=g.failed.mean(),
           unbounded_frequency=g.unbounded.mean(),empty_frequency=g['empty'].mean(),whole_line_frequency=g.whole_line.mean(),
           rejection_08=g.reject_08.mean(),rejection_mcse=mcse(g.reject_08),
           median_diameter_unconditional=g.diameter.median(),
           finite_set_count=int(g.finite_diameter.notna().sum()),
           median_finite_diameter=g.finite_diameter.median(),mean_finite_diameter=g.finite_diameter.mean(),
           finite_diameter_mcse=mcse(g.finite_diameter.dropna()),
           root_bias=(s.root-.4).mean(),root_rmse=np.sqrt(np.mean((s.root-.4)**2)),
           standardized_score_mean=s.standardized_score.mean(),standardized_score_sd=s.standardized_score.std(ddof=1),
           centered_score_mean=s.standardized_centered_score.mean(),centered_score_sd=s.standardized_centered_score.std(ddof=1))
        for metric in metrics:
            x=s[metric].dropna().to_numpy(float)
            rms=np.sqrt(np.mean(x*x)) if len(x) else np.nan
            row[metric+'_mean']=np.mean(x) if len(x) else np.nan
            row[metric+'_rms']=rms
            row[metric+'_mcse']=mcse(x)
            row[metric+'_rms_mcse']=mcse(x*x)/(2*rms) if rms>0 else np.nan
        for metric in ['labels_weight','labels_joint','labels_heads','labels_evaluation']:
            row[metric+'_mean']=g[metric].mean();row[metric+'_minimum']=g[metric].min();row[metric+'_maximum']=g[metric].max()
        for metric in ['weight_gap','head_gap','direction_gap','bias_identity_error','alternative_identity_error']:
            row[metric+'_maximum']=s[metric].max()
        # Gap conventions: weights use the unhalved objective, directions/heads one-half.
        row['weight_solver_coefficient_bound_maximum']=np.sqrt(s.weight_gap/g.lambda_value.iloc[0]).max()
        row['direction_solver_coefficient_bound_maximum']=np.sqrt(2*s.direction_gap/g.lambda_value.iloc[0]).max()
        rows.append(row)
    summary=pd.DataFrame(rows).sort_values(['cell_id','method'])
    summary.to_csv(ROOT/'results/summary.csv',index=False)
    paired=[]
    for cell,g in df.groupby('cell_id'):
        j=g[g.method=='joint'].set_index('rep').sort_index();s=g[g.method=='sequential'].set_index('rep').sort_index()
        finite=np.isfinite(j.finite_diameter)&np.isfinite(s.finite_diameter)
        wd=j.loc[finite,'finite_diameter']-s.loc[finite,'finite_diameter']
        paired.append(dict(cell_id=cell,replications=len(j),coverage_joint_minus_sequential=(j.cover-s.cover).mean(),
          coverage_difference_mcse=mcse(j.cover-s.cover),rejection_joint_minus_sequential=(j.reject_08-s.reject_08).mean(),
          rejection_difference_mcse=mcse(j.reject_08-s.reject_08),finite_pairs=int(finite.sum()),
          mean_diameter_joint_minus_sequential=wd.mean(),diameter_difference_mcse=mcse(wd)))
    pd.DataFrame(paired).to_csv(ROOT/'results/paired_comparisons.csv',index=False)
    df[df.failed==1].groupby(['cell_id','method','reason']).size().rename('count').reset_index().to_csv(ROOT/'results/failure_reasons.csv',index=False)
    df.sort_values(['cell_id','rep','method']).to_csv(ROOT/'results/replications.csv.gz',index=False,compression='gzip')
    checks=dict(complete=True,distinct_configurations=df.cell_id.nunique(),generated_datasets=len(df)//2,
       estimator_evaluations=len(df),replications_per_configuration=protocol['replications'],
       maximum_bias_identity_error=float(success.bias_identity_error.max()),
       maximum_alternative_identity_error=float(success.alternative_identity_error.max()),
       failures=int(df.failed.sum()),all_failed_sets_retained=True,paired_observations_verified=True,
       shared_baseline='B0 occurs once; figures may display it in both allocation panels.')
    (ROOT/'results/validation.json').write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))
    print(summary[['cell_id','method','nE','nJ','coverage','successful_fit_coverage','failed_frequency','unbounded_frequency',
      'median_diameter_unconditional','standardized_population_bias_rms','variance_ratio_mean']].to_string(index=False))

if __name__=='__main__':main()
