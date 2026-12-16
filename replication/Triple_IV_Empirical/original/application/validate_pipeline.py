"""Independent numeric checks before fitting real-data models."""
import json,hashlib
import numpy as np
from pathlib import Path
from run_criteo import Features,CONT,CAT,sparse_sums,geometry,solve
from mask_inference import mask_inference
ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(83217)
x=rng.normal(size=(800,14));x[:,12:]=(rng.random((800,2))<.4)
for j in CAT:x[:,j]=rng.integers(0,20,size=len(x))
f=Features(x);raw=f.raw(x);manual=np.zeros((len(x),64))
for i,row in enumerate(x):
    for j in CAT:
        h=hashlib.sha256(('2026100552|f%d|%.17g'%(j,row[j])).encode('utf-8')).digest()
        manual[i,int.from_bytes(h[:8],'big')%64]+=(1 if h[8]%2==0 else -1)/np.sqrt(8)
hash_error=float(np.max(abs(manual-raw[:,5:69])));assert hash_error==0
restored=Features(state=f.state);assert np.array_equal(restored.raw(x),raw)
b,c=f.transform(x);B=b.T@b/len(b);C=c.T@c/len(b);G=b.T@c/len(b);t=b.T@x[:,13]/len(b)
W,H,gate=geometry(dict(B=B,C=C,G=G,t=t))
hard=solve(B,t-G@solve(H,W.T@t));lam=.005
soft=solve(B+G@solve(C,G.T)/lam,t)
constraint_error=float(np.max(abs(G.T@hard)))
soft_identity_error=float(np.max(abs(soft-hard-lam/(1+lam)*(solve(B,t)-hard))))
# Because span(c) is inside span(b), the penalty shrinks its projection exactly.
assert max(constraint_error,soft_identity_error)<1e-9
n=37;k=3;a=rng.normal(size=(n,k));q=rng.random((n,k));p=rng.uniform(.05,.9,n)
y=rng.binomial(1,.2,size=(n,k));selected=np.flatnonzero(rng.random(n)<p)
delta,v=sparse_sums(a,q,selected,y[selected],p,n);s=np.zeros(n);s[selected]=1
max_error=0
for j in range(k):
    yo=np.full(n,np.nan);yo[selected]=y[selected,j]
    direct=mask_inference(a[:,j],np.zeros(n),np.zeros(n),np.zeros(n),q[:,j],s,yo,p)
    max_error=max(max_error,abs(direct['intercept']-(a*q).mean(0)[j]-delta[j]),abs(direct['mask_variance_hat']-v[j]))
assert max_error<1e-12
result=dict(status='pass',hash_feature_max_error=hash_error,hard_constraint_error=constraint_error,
            nested_soft_hard_identity_error=soft_identity_error,sparse_vs_full_inference_max_error=max_error,
            restored_feature_identity=True,gram_gate=gate,fixture_rows=len(x),
            scope='Implementation/algebra checks on generated fixtures; not real-data method-performance selection.')
(ROOT/'pipeline_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
