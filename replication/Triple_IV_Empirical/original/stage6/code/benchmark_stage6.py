"""Fresh-process timings; separate diagnostic seed, no performance tuning."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv,subprocess,time,resource
R=Path(__file__).resolve().parents[2]
if len(sys.argv)>1:
 import mar_study as m
 cid=sys.argv[1];rep=int(sys.argv[2]);c=next(c for c in csv.DictReader((R/'next_study/cells.csv').open()) if c['cell_id']==cid)
 start=time.perf_counter();rows=m.run_rep(c,rep,20261005202856);elapsed=time.perf_counter()-start
 print(json.dumps(dict(cell_id=cid,rep=rep,seconds=elapsed,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,records=rows[0]['records_total'],labels=rows[0]['labels_total'],method_evaluations=len(rows),failed_methods=sum(r['failed'] for r in rows))))
else:
 rows=[]
 for cid in ['G04','G08']:
  for rep in [10000,10001,10002]:
   p=subprocess.run([sys.executable,__file__,cid,str(rep)],capture_output=True,text=True,check=True);rows.append(json.loads(p.stdout))
 (R/'stage6/audit/computation_benchmark.json').write_text(json.dumps(dict(runs=rows,scope='Fresh single-threaded processes; includes generating actual records, all six fits, covariance and inversion; excludes Python import/startup. Diagnostic seeds. Machine-specific measurements.'),indent=2));print(json.dumps(rows,indent=2))
