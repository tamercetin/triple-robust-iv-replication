"""Report every frozen diagnostic cell; no filtering by performance."""
from pathlib import Path
import json, math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
protocol=json.loads((ROOT/'protocol.json').read_text());meta=pd.DataFrame(protocol['cells'])
data=pd.read_csv(ROOT/'replications.csv.gz')
assert len(data)==len(meta)*protocol['replications']*3
assert data.groupby(['cell_id','method']).size().eq(protocol['replications']).all()
assert not data.duplicated(['cell_id','method','rep']).any()
rows=[]
def wilson(p,n):
 z=1.959963984540054;den=1+z*z/n
 center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return center-half,center+half
for (cell,method),g in data.groupby(['cell_id','method'],sort=True):
 row={'cell_id':cell,'method':method,'replications':len(g)}
 for key in ['cover','reject_false','bounded','failure']:
  p=g[key].mean();row[key]=p;row[key+'_mcse']=math.sqrt(p*(1-p)/len(g))
 lo,hi=wilson(row['cover'],len(g));row['cover_wilson_low']=lo;row['cover_wilson_high']=hi
 for key in ['bounded_length','absolute_error','training_share','label_training_share','log_training_share']:
  row['median_'+key]=g[key].median() if g[key].notna().any() else np.nan
 for key in ['nuisance_clipping','evaluation_clipping','labels_training','labels_evaluation']:
  row['mean_'+key]=g[key].mean() if g[key].notna().any() else np.nan
 for kind in ['interval','point','two_rays','all','empty','left_ray','right_ray']:
  row['geometry_'+kind]=(g.kind==kind).mean()
 rows.append(row)
summary=pd.DataFrame(rows).merge(meta,on='cell_id',validate='many_to_one')
summary.to_csv(ROOT/'summary.csv',index=False)
paired=[]
for cell,g in data.groupby('cell_id'):
 p=g.pivot(index='rep',columns='method',values='cover')
 change=p.joint_training_variance-p.evaluation_only
 # The scores/roots agree exactly; only variance propagation changes.
 roots=g[g.method!='population_nuisance_diagnostic'].pivot(index='rep',columns='method',values='root')
 assert np.allclose(roots.iloc[:,0],roots.iloc[:,1],equal_nan=True)
 paired.append({'cell_id':cell,'coverage_gain':change.mean(),'gain_mcse':change.std(ddof=1)/math.sqrt(len(change)),
                'lost_coverage':int((change<0).sum()),'gained_coverage':int((change>0).sum())})
paired=pd.DataFrame(paired).merge(meta,on='cell_id');paired.to_csv(ROOT/'paired_comparisons.csv',index=False)
assert paired.lost_coverage.eq(0).all()
protected=summary[(summary.regime!='outside')&(summary.method=='joint_training_variance')]
outside=summary[(summary.regime=='outside')&(summary.method=='joint_training_variance')]
brief={'cells':len(meta),'replications_per_cell':protocol['replications'],'method_replicates':len(data),
 'feasible_failure_count':int(data[data.method!='population_nuisance_diagnostic'].failure.sum()),
 'protected_joint_coverage_range':[float(protected.cover.min()),float(protected.cover.max())],
 'outside_joint_coverage_range':[float(outside.cover.min()),float(outside.cover.max())],
 'largest_paired_gain':paired.sort_values('coverage_gain',ascending=False).head(4).to_dict(orient='records'),
 'runtime_is_not_scalability_evidence':True}
(ROOT/'findings.json').write_text(json.dumps(brief,indent=2)+'\n')
print(json.dumps(brief,indent=2))
print(summary[summary.method=='joint_training_variance'][['cell_id','regime','labels','strength','M','cover','cover_mcse','reject_false','bounded','median_training_share']].to_string(index=False))
