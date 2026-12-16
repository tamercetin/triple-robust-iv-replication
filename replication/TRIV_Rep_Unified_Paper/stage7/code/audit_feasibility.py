"""Full paired replay of a data-only inference guard, without fresh tuning.

The frozen implementation calculated variance at the reference effect as a
positivity diagnostic before inversion. The deployable implementation moves
that diagnostic after set construction and uses trace(cov)>0 as its gate.
Original files/records remain intact. Every confidence set and scientific
field is compared on the same 24,000 original datasets.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,hashlib,time
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor,as_completed
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'stage7/code'))
import run_stage7 as run
import repaired_mnar_feasible as feasible
run.repair=feasible

def worker(job):
    cell,rep_expected,seed=job;fields=0;sets=0
    for rep,expected in rep_expected:
        rows=run.rich_rep(cell,rep,seed)
        for row in rows:
            ref=expected[row['method']]
            for key,value in row.items():
                if key=='reason':assert (value or '')==(ref[key] if isinstance(ref[key],str) else ''),(cell['cell_id'],rep,key)
                elif isinstance(value,str):assert value==ref[key],(cell['cell_id'],rep,key)
                elif pd.isna(value):assert pd.isna(ref[key]),(cell['cell_id'],rep,key)
                else:assert value==ref[key],(cell['cell_id'],rep,key,value,ref[key])
                fields+=1
            sets+=1
    return dict(cell_id=cell['cell_id'],datasets=len(rep_expected),sets=sets,fields=fields)

def main():
    d=pd.read_csv(R/'stage7/results/rich_replications.csv.gz',float_precision='round_trip')
    cells=pd.read_csv(R/'stage6/protocols/MNAR_cells.csv').to_dict('records')
    pro=json.loads((R/'stage7/protocols/protocol.json').read_text());jobs=[]
    for cell in cells:
        ds=d[d.cell_id==cell['cell_id']];expected=[]
        for rep,g in ds.groupby('rep'):expected.append((int(rep),{r['method']:r for r in g.to_dict('records')}))
        for i in range(0,len(expected),50):jobs.append((cell,expected[i:i+50],pro['seed']['confirmatory']))
    results=[];tm=time.time()
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i,f in enumerate(as_completed([ex.submit(worker,j) for j in jobs]),1):
            results.append(f.result())
            if i%50==0:print(json.dumps(dict(completed=i,total=len(jobs))),flush=True)
    out=dict(status='pass',post_confirmatory=True,new_independent_datasets=0,original_datasets_replayed=sum(x['datasets'] for x in results),all_method_sets_identical=sum(x['sets'] for x in results),scientific_fields_identical=sum(x['fields'] for x in results),seconds=time.time()-tm,original_sha256=hashlib.sha256((R/'stage7/code/repaired_mnar.py').read_bytes()).hexdigest(),feasible_sha256=hashlib.sha256((R/'stage7/code/repaired_mnar_feasible.py').read_bytes()).hexdigest(),interpretation='Data-only guard refactor; no confidence set, failure classification, or numerical scientific result changed. Original frozen source and results retained.')
    (R/'stage7/audit/feasibility_replay.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
