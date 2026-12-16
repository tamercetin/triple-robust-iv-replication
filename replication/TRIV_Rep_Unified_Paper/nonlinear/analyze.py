"""Complete-grid summaries, with paired Monte Carlo uncertainty."""
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
pro=json.loads((ROOT/'protocol.json').read_text());raw=pd.read_csv(ROOT/'replications.csv.gz')
meta=pd.DataFrame(pro['cells']);rows=[]
for (cell,method),g in raw.groupby(['cell_id','method']):
    assert len(g)==pro['replications']
    row={'cell_id':cell,'method':method,'replications':len(g)}
    for name in ['cover','reject_false','bounded','failure']:
        p=g[name].mean();row[name]=p;row[name+'_mcse']=math.sqrt(p*(1-p)/len(g))
    p=row['cover'];n=len(g);z=1.959963984540054;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    row['cover_wilson_low']=mid-rad;row['cover_wilson_high']=mid+rad
    for name in ['alignment','leakage','training_variance_share','log_variance_share']:
        row['mean_'+name]=g[name].mean();row[name+'_mcse']=g[name].std(ddof=1)/math.sqrt(g[name].notna().sum())
    for name in ['bounded_length','absolute_error']:row['median_'+name]=g[name].median()
    for name in ['labels_q','labels_bridge','labels_evaluation','seconds_all_methods']:
        if name in g:row['mean_'+name]=g[name].mean()
    for kind in ['interval','point','two_rays','all','empty','left_ray','right_ray']:row['geometry_'+kind]=(g.kind==kind).mean()
    rows.append(row)
s = pd.DataFrame(rows).merge(meta, on='cell_id', validate='many_to_one')
s['alignment_reference'] = np.where(
    s['strength'].eq(0), 'local_alternative_direction', 'population_instrument_direction'
)
s.to_csv(ROOT/'summary.csv', index=False)
pairs=[]
for cell,g in raw.groupby('cell_id'):
    pivot=g.pivot(index='rep',columns='method',values=['cover','reject_false','alignment'])
    for other in sorted(set(g.method)-{'task_joint'}):
        row={'cell_id':cell,'comparison':'task_joint minus '+other,'other_method':other}
        for measure in ['cover','reject_false','alignment']:
            diff=pivot[measure]['task_joint']-pivot[measure][other]
            row[measure+'_difference']=diff.mean();row[measure+'_difference_mcse']=diff.std(ddof=1)/math.sqrt(diff.notna().sum())
        pairs.append(row)
pd.DataFrame(pairs).merge(meta,on='cell_id').to_csv(ROOT/'paired_comparisons.csv',index=False)
brief={'cells':len(meta),'method_replicates':len(raw),'fit_failure_method_replicates':int(raw.failure.sum()),'ranges':{}}
for method,g in s[s.design!='exclusion_failure'].groupby('method'):
    brief['ranges'][method]={'coverage_min':g.cover.min(),'coverage_max':g.cover.max(),'rejection_min':g.reject_false.min(),'rejection_max':g.reject_false.max()}
(ROOT/'findings.json').write_text(json.dumps(brief,indent=2)+'\n')
print(json.dumps(brief,indent=2))
print(s[(s.method=='task_joint')][['cell_id','design','J','labels','strength','M','cover','cover_mcse','reject_false','bounded','mean_alignment','mean_leakage']].to_string(index=False))
