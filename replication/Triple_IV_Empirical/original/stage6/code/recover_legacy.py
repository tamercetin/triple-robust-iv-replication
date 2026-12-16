"""Replay missing archive-tail records; never replace retained original rows."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,pandas as pd,json,sys,types,time
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'mnar/development_sources/stage4/code'))
import stage4_inference as weak
# Recovery-only adapter for unavailable original triv_sieve.py.
def quadratic_set(a,b,c):
    iv=weak.quadratic_set(a,b,c)
    if not iv:k='empty'
    elif len(iv)>1:k='two_rays'
    elif iv[0]==(-np.inf,np.inf):k='all'
    elif np.isneginf(iv[0][0]):k='left_ray'
    elif np.isposinf(iv[0][1]):k='right_ray'
    elif iv[0][0]==iv[0][1]:k='point'
    else:k='interval'
    return {'kind':k,'intervals':iv}
x=types.ModuleType('triv_sieve');x.quadratic_set=quadratic_set;sys.modules['triv_sieve']=x
sys.path.insert(0,str(R/'nonlinear'));import experiment as ex
raw=pd.read_csv(R/'stage6/audit/recovered_nonlinear_prefix.csv');pro=json.loads((R/'nonlinear/protocol.json').read_text());cells={c['cell_id']:c for c in pro['cells']}
# Check an overlapping replication before replaying missing records.
replay=ex.one_rep(cells['N30'],785,pro['seed']);old=raw[(raw.cell_id=='N30')&(raw.rep==785)].set_index('method');errs={}
for row in replay:
 if row['method'] not in old.index:continue
 for k in old.columns:
  if k in ['cell_id','rep','seconds_all_methods','failure_reason']:continue
  a,b=old.loc[row['method'],k],row[k]
  if isinstance(b,(int,float,np.number)):
   if np.isnan(a) and np.isnan(b):continue
   err=abs(float(a)-float(b));errs[k]=max(errs.get(k,0),err);assert err<1e-7*max(1,abs(float(a))),(k,a,b)
  else:assert a==b,(k,a,b)
(R/'stage6/audit/legacy_replay_overlap_check.json').write_text(json.dumps(dict(status='pass',numeric_max_errors=errs,matched_rows=len(old),excluded='unrecoverable original timing'),indent=2))
rows=[];started=time.time()
for cid,start in [('N30',785),('N31',0)]:
 for rep in range(start,1000):
  result=replay if cid=='N30' and rep==785 else ex.one_rep(cells[cid],rep,pro['seed'])
  for row in result:
   if cid=='N30' and rep==785 and row['method'] in old.index:continue
   row['replay_seconds_all_methods']=row.pop('seconds_all_methods');row['seconds_all_methods']=np.nan;rows.append(row)
  if rep%50==0:print(cid,rep,round(time.time()-started,1),flush=True)
new=pd.DataFrame(rows);new.to_csv(R/'stage6/audit/reconstructed_nonlinear_tail.csv.gz',index=False)
allrows=pd.concat([raw,new.drop(columns='replay_seconds_all_methods')],ignore_index=True);assert len(allrows)==236000 and not allrows.duplicated(['cell_id','rep','method']).any();allrows.to_csv(R/'nonlinear/replications.csv.gz',index=False)
(R/'stage6/audit/nonlinear_recovery.json').write_text(json.dumps(dict(original_rows=len(raw),reconstructed_rows=len(new),total=len(allrows),status='complete_numeric_reconstruction_original_tail_timings_unavailable',elapsed=time.time()-started),indent=2))
print('recovered',len(allrows),flush=True)
