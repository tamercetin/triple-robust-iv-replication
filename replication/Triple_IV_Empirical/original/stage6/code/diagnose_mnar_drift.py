"""Post-confirmatory, explicitly oracle diagnostic; no feasible estimator changes."""
from pathlib import Path
import pandas as pd,numpy as np,json,datetime
R=Path(__file__).resolve().parents[2];P=R/'stage6/results';x=pd.read_csv(P/'mnar_replications.csv.gz',low_memory=False)
x['standardized_evaluated_moment']=np.sqrt(x.n)*(x.L-.4*x.J)/np.sqrt(x.estimated_variance_true)
x['oracle_drift_removed_z']=np.sqrt(x.n)*(x.L-.4*x.J-x.score_drift)/np.sqrt(x.estimated_variance_true)
x['oracle_drift_removed_cover']=((abs(x.oracle_drift_removed_z)<=1.959963984540054)|(x.failed==1)).astype(int)
rows=[]
for (c,m),g in x.groupby(['cell_id','method']):
 z=g.standardized_population_drift;ok=g.failed==0
 rows.append(dict(cell_id=c,method=m,drift_rms=np.sqrt(np.nanmean(z*z)),drift_q05=z.quantile(.05),drift_q95=z.quantile(.95),evaluated_z_mean=g.standardized_evaluated_moment.mean(),evaluated_z_sd=g.standardized_evaluated_moment.std(ddof=1),oracle_drift_removed_coverage=g.oracle_drift_removed_cover.mean(),oracle_drift_removed_coverage_success=g.loc[ok,'oracle_drift_removed_cover'].mean(),success=int(ok.sum())))
pd.DataFrame(rows).to_csv(P/'mnar_drift_diagnostic.csv',index=False)
(R/'stage6/audit/post_result_drift_diagnostic.json').write_text(json.dumps({'status':'post-confirmatory diagnostic','purpose':'Separate conditional evaluation noise from fitted population drift.','formula':'z_oracle=sqrt(n)*(L-tau*J-exact_population_drift)/sqrt(estimated_variance_at_tau)','not_feasible':True,'no_estimator_tuning_or_new_seed_selection':True,'all_original_rows_retained':True},indent=2))
