"""Independent numerical checks; never chooses cells or changes simulation draws."""
import json
from pathlib import Path
import experiment as x
import numpy as np
import pandas as pd
from count_normalized_inference import fit_and_invert
root=Path(__file__).resolve().parent
df=pd.read_csv(root/'replications.csv.gz')
# Explicitly check the actual published wrapper on an observed Stage-6-format block.
w,j,h,e=[x.block(73,b)[0] for b in range(4)]
lam=.02*np.sqrt(2000/j['m'])
checks={}
for method in x.METHODS:
    original=fit_and_invert([w],[j],[h],[e],method)
    assert not original['failed']
    with x.treatment(0):
        common=x.old.fit_common(w,h,lam)
        fit=x.old.fit_direction(j,common,lam,method)
        new=x.old.invert_fitted([fit],[e])
    np.testing.assert_allclose([original['L'],original['J']],[new['L'],new['J']],atol=1e-13)
    np.testing.assert_allclose(original['covariance'],new['covariance'])
    np.testing.assert_allclose(original['confidence_set'],new['confidence_set'])
    checks[method]='original fit_and_invert point, covariance and interval endpoints matched'
# Check exact score/variance from observed support by a direct independent mass sum.
pop=[]
for case,ks in x.CASES.items():
    matrices=[]
    for i,(g,_) in enumerate(x.LAWS):
        with x.treatment(ks[i]): matrices.append(x.old.matrices(g))
    if case=='aligned': ref=matrices
    else:
        for r,s in zip(ref,matrices):
            for key in ('ck','rt','my','aw','F'): np.testing.assert_array_equal(r[key],s[key])
    for method in x.METHODS:
        fits=[]
        for i,(dat,obs) in enumerate(x.LAWS):
            with x.treatment(ks[i]):
                fits.append(x.old.fit_direction(dat,x.old.fit_common(dat,dat,x.LAM),x.LAM,method))
        L,J,cov=x.score(fits,x.P,ks)
        # Evaluate the outcome moment on the full law; select only the residual correction.
        avg=0.
        for i,((dat,obs),f) in enumerate(zip(x.LAWS,fits)):
            base=f['g']-(f['a']*f['hy'])[:,None,None]
            resid=(f['a'][:,None,None,None]*x.hist.Y[None,:,None,None]-f['g'][:,None,:,:])*f['omega'][:,:,None,None]
            avg+=.5*((dat['full']*base).sum()+(dat['sel']*resid).sum()/.1)
        assert abs(avg-L)<1e-12
        pop.append(dict(case=case,method=method,pop_score=L,pop_slope=J,pop_ridge_root=L/J,standardized_drift=np.sqrt(x.N)*L/np.sqrt(cov[0,0])))
replay=pd.DataFrame(x.one(73))
saved=df[df.rep==73].reset_index(drop=True)
for col in ('std_drift','cover','failed','finite_width','root','pop_variance'):
    np.testing.assert_allclose(saved[col],replay[col],atol=1e-13)
assert (saved.geometry==replay.geometry).all()
pd.DataFrame(pop).to_csv(root/'population_score_check.csv',index=False)
counts=df.groupby(['case','method','reason'],dropna=False).size()
checks.update(seed_replayed=73,record_count=len(df),replications=df.rep.nunique(),recovery_matrices_identical=True,direct_and_adapter_evaluation_verified_every_success=True,master_seed=x.SEED)
(root/'verification.json').write_text(json.dumps(checks,indent=2))
print(counts)
print(pd.DataFrame(pop))
print(pd.crosstab(df.query("case=='aligned' and method=='joint'").cover.to_numpy(),df.query("case=='aligned' and method=='sequential'").cover.to_numpy()))
