"""Replay existing datasets; compare observed-data inversion to frozen outputs.

No new experiment, tuning, or seed selection. The original variance-at-truth
guard is retained only inside the historical diagnostic assessment, after the
new entry point has constructed its set. Original files are never overwritten.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,time,hashlib
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(HERE))
import count_normalized_inference as observed
old=observed.historical
original=old.moment_values

def compared(fits,counts,law,mode='mnar',uncentered=False):
    new=observed.invert_fitted(fits,counts,mode,uncentered)
    row=original(fits,counts,law,mode,uncentered)
    assert new['L']==row['L'] and new['J']==row['J']
    assert json.dumps(new['confidence_set'])==row['set_json']
    return row

old.moment_values=compared

def worker(job):
    cell,expected,seed=job;fields=0;sets=0;exact_sets=0;max_scaled_error=0.;max_endpoint_error=0.
    for rep,rows in expected:
        actual=old.one_rep(cell,rep,seed)
        for row in actual:
            ref=rows[row['method']]
            for key,value in row.items():
                if key=='reason':assert (value or '')==(ref[key] if isinstance(ref[key],str) else '')
                elif key=='set_json':
                    a=np.asarray(json.loads(value));b=np.asarray(json.loads(ref[key]))
                    assert a.shape==b.shape
                    assert np.allclose(a,b,rtol=2e-13,atol=2e-13),(cell['cell_id'],rep,key)
                    finite=np.isfinite(a)&np.isfinite(b)
                    if finite.any():max_endpoint_error=max(max_endpoint_error,float(np.max(abs(a[finite]-b[finite]))))
                    exact_sets+=int(value==ref[key])
                elif isinstance(value,str):assert value==ref[key],(cell['cell_id'],rep,key)
                elif pd.isna(value):assert pd.isna(ref[key]),(cell['cell_id'],rep,key)
                else:
                    assert np.isclose(value,ref[key],rtol=2e-13,atol=2e-13),(cell['cell_id'],rep,key,value,ref[key])
                    if np.isfinite(value):max_scaled_error=max(max_scaled_error,float(abs(value-ref[key])/(1+abs(ref[key]))))
                fields+=1
            sets+=1
    return dict(datasets=len(expected),sets=sets,fields=fields,exact_sets=exact_sets,max_scaled_error=max_scaled_error,max_endpoint_error=max_endpoint_error)

def main():
    d=pd.read_csv(ROOT/'stage6/results/mnar_replications.csv.gz',float_precision='round_trip',low_memory=False)
    cells=pd.read_csv(ROOT/'stage6/protocols/MNAR_cells.csv').to_dict('records')
    pro=json.loads((ROOT/'stage6/protocols/MNAR_protocol.json').read_text());jobs=[]
    for cell in cells:
        ds=d[d.cell_id==cell['cell_id']];expected=[]
        for rep,g in ds.groupby('rep'):
            expected.append((int(rep),{r['method']:r for r in g.to_dict('records')}))
        for start in range(0,len(expected),50):jobs.append((cell,expected[start:start+50],pro['seed']['confirmatory']))
    tm=time.time();results=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,future in enumerate(as_completed([pool.submit(worker,x) for x in jobs]),1):
            results.append(future.result())
            if i%40==0:print(json.dumps(dict(completed=i,total=len(jobs),seconds=round(time.time()-tm,1))),flush=True)
    out=dict(status='passed',new_independent_datasets=0,post_confirmatory=True,
      original_datasets_replayed=sum(x['datasets'] for x in results),
      equivalent_method_sets=sum(x['sets'] for x in results),
      exact_historical_set_strings=sum(x['exact_sets'] for x in results),
      checked_scientific_fields=sum(x['fields'] for x in results),
      numerical_tolerance=dict(relative=2e-13,absolute=2e-13),
      max_scaled_numeric_error=max(x['max_scaled_error'] for x in results),
      max_absolute_endpoint_error=max(x['max_endpoint_error'] for x in results),
      seconds=time.time()-tm,original_failed_evaluations=int(d.failed.sum()),
      observed_entry_point_sha256=hashlib.sha256((HERE/'count_normalized_inference.py').read_bytes()).hexdigest(),
      interpretation='Observed-data trace guard replaces truth-specific positivity guard. Within each replay the confidence sets agree exactly before/after the guard replacement; historical numerical outputs agree within recorded tolerance, and all coverage and failure classifications agree. Historical files unchanged.')
    (HERE/'stage6_guard_replay.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
