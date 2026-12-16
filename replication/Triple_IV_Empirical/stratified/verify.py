"""Analytic checks and exact paired-sample replay of one of the stored seeds."""
import hashlib
import json
from pathlib import Path
import run
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parent
rows=pd.read_csv(R/'replications.csv.gz')
again=pd.DataFrame(run.rep(37))
original=rows[rows.rep==37].reset_index(drop=True)
for k in ['root','score','slope','width','cover','failed','mW','mJ','mH','mE']:
    np.testing.assert_allclose(again[k],original[k],rtol=1e-11,atol=1e-12)
assert (again.geometry==original.geometry).all()
# Check oracle probabilities independently by summing over U and Y for each observed row.
base=run.generate(120,np.random.default_rng(741))
max_error=0
for gamma in [.1,.4]:
    e=run.observed(base,gamma)
    x,c,d,_,s,h=e
    weights=[]; yvalues=[]
    for u in [-1,1]:
        mu=.25*u+.11*(x[:,0]-x[:,1])+.35*x@((-1.)**np.arange(32))/32
        for y in [-1,1]:
            weights.append(.5*np.prod((1+x*.25*u)/2,axis=1)*(1+c*.6*u)/2*(1+d*mu)/2*(1+y*(.4*d+.2*u))/2*(.5+gamma*h*y))
            yvalues.append(y)
    prob=np.stack(weights); prob/=prob.sum(0)
    ygrid=np.array(yvalues)[:,None]; joint=prob*.1*(1+.5*ygrid+.1*d)
    propensity,q=run.mar_truth(e,gamma)
    max_error=max(max_error,np.max(np.abs(joint.sum(0)-propensity)),np.max(np.abs((joint*ygrid).sum(0)/joint.sum(0)-q)))
assert max_error<1e-12
for _,t in rows[(rows.direction=='fixed')].groupby(['rep','gamma','K','recovery']):
    assert np.ptp(t.score)<1e-12 and np.ptp(t.width)<1e-10
out={'rows':len(rows),'seeds':rows.rep.nunique(),'paired_seed_replayed':37,'exact_oracle_max_error':float(max_error),'failed':int(rows.failed.sum()),'empty':int((rows.geometry=='empty').sum()),'unbounded':int(np.isinf(rows.width).sum()),'protocol_sha256':hashlib.sha256((R/'protocol.md').read_bytes()).hexdigest()}
(R/'verification.json').write_text(json.dumps(out,indent=2))
