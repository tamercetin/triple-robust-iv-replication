import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,json,hashlib,csv
from dataclasses import replace
import mar_study as m
r=m.ROOT;checks=[]
def chk(name,value,tol=1e-7):
    value=float(value);checks.append({'name':name,'error':value,'tolerance':tol,'pass':value<tol});assert value<tol,(name,value)
for name,sha in json.loads((r/'next_study/protocol_hashes.json').read_text()).items():assert hashlib.sha256((r/'next_study'/name).read_bytes()).hexdigest()==sha
source=hashlib.sha256((r/'historical/growing/code/regularized_triv.py').read_bytes()).hexdigest();assert source==json.loads((r/'next_study/protocol.json').read_text())['source_sha256']
rng=np.random.default_rng(20261005202856);d=m.ref.sample(12000,'L',.25,.1,rng);K=4;ridge=.01*np.sqrt(5/1200)
th=m.fit_fast(d,.1,K,ridge);ref=m.ref.fit(d,.1,K,ridge)
chk('fast_fit_matches_archived_root',np.max(np.abs(th-ref['theta'])))
cal=m.ref.evaluate(d,th,.1,K);du=m.ref.dual_fit(cal,ridge)
dr,full=m.derivative_targets(d,th,du,.1,K)
chk('direct_derivative_matches_archive',np.max(np.abs(dr-cal['sr'])))
chk('total_derivative_matches_archive',np.max(np.abs(full-(cal['sr']-cal['gr']@du))))
eps=1e-20;dp=replace(d,q=d.q.astype(complex)+1j*eps);gc,sc=m.ref.equations(dp,th,.1,K)
chk('q_partial_by_complex_step',np.max(np.abs(sc.imag/eps-dr)))
chk('profile_partial_by_complex_step',np.max(np.abs((sc-gc@du).imag/eps-full)),1e-6)
for j in [0,1,5,8,12,17,25,34]:
 tc=th.astype(complex);tc[j]+=1j*eps;g,s=m.ref.equations(d,tc,.1,K)
 chk(f'nuisance_jacobian_col_{j}',np.max(np.abs(g.imag.mean(0)/eps-cal['A'][:,j])),1e-6)
 chk(f'score_jacobian_col_{j}',np.max(np.abs(s.imag.mean(0)/eps-cal['G'][:,j])),1e-6)
# Missing labels are actually NaN. Any accidental arithmetic before selection fails.
assert np.all(np.isnan(d.y[~d.s]));chk('unavailable_outcomes_nan',0)
# Independent polynomial membership verification on a deterministic grid.
for k in range(30):
 score=rng.normal(size=(300,2))*rng.uniform(.01,3,size=2)+rng.normal(size=2)*.1
 row=m.summarize_score(score);ss=json.loads(row['set_json']);mean=score.mean(0);cov=np.cov(score,rowvar=False,ddof=1)
 for t in np.linspace(-20,20,100):
  v=np.array([1,-t]);direct=300*(mean@v)**2<=m.Z2*(v@cov@v);member=any(lo<=t<=hi for lo,hi in ss)
  assert bool(direct)==member
chk('quadratic_membership_3000_candidates',0)
# Identical data supply; no acquisition of labels in the anchor block.
cells=list(csv.DictReader((r/'next_study/cells.csv').open()));out=m.run_rep(cells[0],0,20261005202856)
assert len(out)==6 and len({x['labels_total'] for x in out})==1 and all(x['anchor_labels_acquired']==0 for x in out)
chk('matched_total_information_budget',0)
report={'status':'pass','checks':checks,'number_of_checks':len(checks),'source_sha256':source,'stage':'implementation checks, not confirmatory results'}
(r/'stage6/audit/mar_implementation_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
