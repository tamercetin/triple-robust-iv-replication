"""Endpoint-directed valid log tangents; exact dual bounds at every return."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage7/code'))
import coherent_projection as cp
F=cp.F

def cut_rows(p,test,dim,ab):
    active=np.flatnonzero(test>0);rows=[];rhs=[]
    for j,i in enumerate(active):
        # Safeguard is an anchor, never an imposed probability lower bound.
        a=F(float(min(1.,max(float(p[i]),1e-10))))
        rr=np.zeros(dim);rr[78+j]=1;rr[i]=-cp.outward(1/a,1)
        b=cp.outward(cp.log_bracket(a)[1]-1,1)
        rows.append(rr);rhs.append(np.nextafter(b+2.**-40*(1+abs(b)+abs(rr)@ab),np.inf))
    return np.asarray(rows),np.asarray(rhs)

def project(raw,train,max_rounds=30,tolerance=.05):
    G,g,E,e,ab,target,bands=cp.construct(raw,train,'UL');test=np.asarray(raw)-train
    active=np.flatnonzero(test>0)
    threshold=-g[0]  # UL likelihood constraint is the first inequality.
    ends=[];certs=[];rounds=[];gaps=[];statuses=[]
    fixed=[]
    for sign in [1.,-1.]:
        c=np.zeros(len(ab));c[target]=sign
        best=None;lastgap=np.inf;status='refinement_cap'
        for it in range(max_rounds+1):
            res=linprog(c,A_ub=G,b_ub=g,A_eq=E,b_eq=e,bounds=[(None,None)]*len(ab),method='highs')
            if not res.success:
                status='solver_failure';break
            cc=cp.certified_bound(G,g,E,e,c,res,ab)
            if best is None or cc['bound']>best['bound']:best=cc
            p=res.x[:32]
            lastgap=float(threshold-test[active]@np.log(p[active])) if np.min(p[active])>0 else np.inf
            if lastgap<=tolerance:status='likelihood_tolerance';break
            if it==max_rounds:break
            rows,rhs=cut_rows(p,test,len(ab),ab);G=np.vstack([G,rows]);g=np.r_[g,rhs]
        if best is None:return dict(intervals=[cp.THETA],failed=1,reason=status,certificates=certs,rounds=rounds,gaps=gaps,statuses=statuses)
        ends.append(sign*best['bound']);certs.append(best);rounds.append(it);gaps.append(lastgap);statuses.append(status)
    lo=max(cp.THETA[0],ends[0]);hi=min(cp.THETA[1],ends[1])
    if lo>hi:return dict(intervals=[cp.THETA],failed=1,reason='endpoint conflict',certificates=certs,rounds=rounds,gaps=gaps,statuses=statuses)
    return dict(intervals=[(lo,hi)],failed=int('solver_failure' in statuses),reason=';'.join(s for s in statuses if s!='likelihood_tolerance'),certificates=certs,rounds=rounds,gaps=gaps,statuses=statuses)
