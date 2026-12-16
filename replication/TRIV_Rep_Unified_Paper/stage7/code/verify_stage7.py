"""Independent derivative, identification, probability and endpoint checks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import json,sys,time
import numpy as np
from decimal import Decimal,localcontext
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage7/code'));import repaired_mnar as r
import coherent_projection as cp
sys.path.insert(0,str(R/'stage6/code'));import projection_study as pr
checks=[]
def check(name,value):
    assert value,name;checks.append(name)

def main():
    rng=np.random.default_rng(202610061831)
    law=r.old.population(.3,.4,.1,.5,0.,1.)
    blocks=[r.old.draw(80000,2,law,rng) for _ in range(4)]
    probs=[r.observed(blocks[i])[1] for i in [0,2,3]]
    alphas=[rng.normal(size=4) for _ in range(2)]
    val,grad,gates=r.moments(*probs,alphas)
    for b in range(3):
        for repeat in range(12):
            delta=rng.normal(size=probs[b].shape);delta-=delta.mean();delta/=np.linalg.norm(delta)
            pp=[p.astype(complex) for p in probs];pp[b]+=1j*1e-24*delta
            num=r.moments(*pp,alphas,derivatives=False)[0].imag/1e-24
            ana=np.einsum('ko,koj->j',delta,grad[b])
            check(f'block_{b}_derivative_{repeat}',np.allclose(num,ana,atol=2e-9,rtol=2e-9))
        check(f'block_{b}_centered',np.max(np.abs(np.einsum('ko,koj->j',probs[b],grad[b])))<1e-9)
    for kap in [0.,.08,.3]:
        for gam in [.1,.4]:
            law=r.old.population(kap,gam,.1,.5,0.,1.)
            obs=np.r_[law['missing'].sum(2).ravel(),law['selected'].sum(3).ravel()][None,:]
            for j in range(5):
                alpha=[rng.normal(size=4)];v,_,_=r.moments(obs,obs,obs,alpha)
                check(f'population_zero_{kap}_{gam}_{j}',abs(v[0]-.4*v[1])<1e-12)
    for u in [.00001,.02,.5,1.,1.2,30.]:
        a,b=cp.log_bracket(cp.F(u))
        with localcontext() as ctx:
            ctx.prec=90;exact=Decimal.from_float(u).ln()
            da=Decimal(a.numerator)/Decimal(a.denominator);db=Decimal(b.numerator)/Decimal(b.denominator)
            check('log_enclosure_'+str(u),da-Decimal('1e-85')<=exact<=db+Decimal('1e-85'))
    law=pr.population(.2,.125,.1)
    n=320000;train=rng.multinomial(n//2,law['observed']);test=rng.multinomial(n//2,law['observed']);raw=train+test
    for mode in ['CP','UL']:
        G,g,E,e,ab,t,bands=cp.construct(raw,train,mode)
        # Independent true-law mass embedding; checks coherence and all envelopes.
        x=np.zeros(len(ab));x[:32]=law['observed'];missy=(law['full']-law['sel'])
        x[32:44]=missy.sum(2).ravel();x[44:68]=missy.ravel();x[t]=.8;x[69]=0.
        pv=law['full'].sum((1,2));x[70:74]=.8*pv
        if mode=='UL':x[78:]=np.log(law['observed'][np.flatnonzero(test>0)])
        check(mode+'_population_equalities',np.max(np.abs(E@x-e))<1e-12)
        check(mode+'_population_inequalities',np.max(G@x-g)<1e-9)
        z=cp.project(raw,train,mode)
        check(mode+'_truth_contained',z['intervals'][0][0]<=.8<=z['intervals'][0][1])
        check(mode+'_two_certificates',len(z['certificates'])==2)
        check(mode+'_nonnegative_residual_penalties',all(c['residual_penalty']>=0 for c in z['certificates']))
    A=np.array([[2.,.2],[.1,3.]]);D=rng.normal(size=(12,2));gg=np.array([1.,2.])
    check('implicit_KKT_sign',np.allclose(r.implicit_training_influence(A,D,gg),[-gg@np.linalg.solve(A,d) for d in D]))
    try:r.implicit_training_influence(np.ones((2,2)),D,gg)
    except ValueError:check('singular_KKT_rejected',True)
    out=dict(check_count=len(checks),passed=True,checks=checks,scope='Numerical identities and independent embeddings, not formal proof verification.')
    (R/'stage7/audit/verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
