"""Observable pooled recovery, independent dictionary selection, finite bias bound.

No generator parameter enters fitting, gates, confidence sets or selection.
Gaussian inference requires an exact selected affine channel; the separate
finite-bound route allows approximation under shadow exclusion and W <= 4.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json
import numpy as np
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage7/code'))
import repaired_mnar_feasible as base
import coherent_projection as cp
P=base.P;Z=base.Z;V=base.V;Y=base.Y
VI=base.VI;HI=base.HI;SI=base.SI;YI=base.YI
THETA=(-1.5,1.5)

def dictionary(K,name):
    if name=='constant':f=np.ones((16,1))
    elif name=='interaction':f=P[:,[0,3]]
    elif name=='A':f=P
    elif name=='V':f=np.eye(16)
    elif name=='KV':return np.eye(16*K).reshape(K,16,16*K)
    else:raise ValueError(name)
    return np.broadcast_to(f,(K,)+f.shape).copy()

def ols(p,f):
    ff=f[:,VI,:];X=np.concatenate([ff,ff*YI[None,:,None]],axis=2)
    A=np.einsum('ko,koi,koj->ij',p*SI,X,X)
    c=np.einsum('ko,koi,o->i',p*SI,X,HI)
    theta=np.linalg.solve(A,c);q=X@theta;res=HI[None,:]-q
    d=f.shape[-1];b=f@theta[:d];s=f@theta[d:]
    return theta,A,X,res,b,s

def choose(j,view=0):
    counts,p=base.observed(j,view);m=counts[:,32:].sum();K=len(j)
    scores={}
    for name in ['constant','interaction','A','V']+(['KV'] if K>1 else []):
        f=dictionary(K,name)
        try:
            theta,A,X,res,b,s=ols(p,f)
            rss=np.sum(counts*SI*res**2)
            scores[name]=float(m*np.log(max(rss/max(m,1),1e-15))+len(theta)*np.log(max(m,2)))
        except np.linalg.LinAlgError:scores[name]=np.inf
    name=min(scores,key=scores.get)
    if not np.isfinite(scores[name]):raise ValueError('dictionary selection singular')
    return name,scores

def directions(j,view=0):
    counts,p=base.observed(j,view);out=[]
    for row in p:
        if row.sum()==0:raise ValueError('empty direction stratum')
        alpha=P[VI].T@(row*V[VI,3])/row.sum()
        Q=P[VI].T@(row[:,None]*Z[VI])/row.sum()
        alpha-=Q@np.linalg.solve(Q.T@Q,Q.T@alpha)
        if np.linalg.norm(alpha)<1e-12:raise ValueError('zero relevance direction')
        out.append(alpha/np.linalg.norm(alpha))
    return out

def moments(pw,ph,pe,alphas,f,derivatives=True):
    theta,A,X,res,b,s=ols(pw,f);K=len(pw);d=f.shape[-1]
    if not np.iscomplexobj(s) and np.min(np.abs(s))<1e-8:raise ValueError('pooled slope zero')
    dtype=np.result_type(pw,ph,pe)
    gw=np.zeros((K,128,2),dtype=dtype);gh=gw.copy();ge=gw.copy()
    gradtheta=np.zeros(2*d,dtype=dtype);value=np.zeros(2,dtype=dtype);avec=[];acoefs=[];Qs=[]
    for k in range(K):
        hv=np.array([ph[k,VI==v].sum() for v in range(16)]);pi=ph[k].sum()
        Q=P.T@(hv[:,None]*Z)/pi;G=Q.T@Q
        rr=np.linalg.solve(G,Q.T@alphas[k]);ac=alphas[k]-Q@rr;av=P@ac
        recover=(HI-b[k,VI])/s[k,VI]
        xx=[P[VI].T@(pe[k]*recover),P[VI].T@(pe[k]*V[VI,3])]
        value+=np.array([ac@x for x in xx])
        ge[k,:,0]=av[VI]*recover;ge[k,:,1]=av[VI]*V[VI,3]
        fac=pe[k]*av[VI]/s[k,VI]
        gradtheta[:d]-=f[k,VI].T@fac
        gradtheta[d:]-=f[k,VI].T@(fac*recover)
        for z,x in enumerate(xx):
            u=np.linalg.solve(G,Q.T@x);px=x-Q@u
            DQ=-np.outer(px,rr)-np.outer(ac,u)
            gh[k,:,z]=(np.einsum('ij,oi,oj->o',DQ,P[VI],Z[VI])-np.sum(DQ*Q))/pi
        avec.append(av);acoefs.append(ac);Qs.append(Q)
    gw[:,:,0]=(X@np.linalg.solve(A.T,gradtheta))*SI*res
    ge-=value
    for p,g in [(pw,gw),(ph,gh)]:g-=np.einsum('ko,koj->j',p,g)
    invA=np.linalg.inv(A);IF=(X@invA.T)*SI[None,:,None]*res[:,:,None]
    covtheta=np.einsum('ko,koi,koj->ij',pw,IF,IF)
    slopevar=np.einsum('kvi,ij,kvj->kv',f,covtheta[d:,d:],f)
    return value,[gw,gh,ge],dict(theta=theta,b=b,s=s,avec=np.array(avec),acoefs=acoefs,Qs=Qs,slopevar=slopevar)

def assess(cs,method,**extra):
    # All target-specific assessment occurs after construction of cs.
    bounded=bool(cs) and all(np.isfinite(l) and np.isfinite(u) for l,u in cs)
    return dict(method=method,set_json=json.dumps(cs),cover=int(base.old.weak.contains(cs,.4)),
      unbounded=int(any(not np.isfinite(l) or not np.isfinite(u) for l,u in cs)),
      finite_width=sum(u-l for l,u in cs) if bounded else np.nan,
      geometry='empty' if not cs else 'interval' if bounded else 'unbounded',failed=0,reason='',**extra)

def fit(w,j,h,e,model='A',view=0):
    name,scores=choose(j,view) if model=='selected' else (model,{})
    alpha=directions(j,view);f=dictionary(len(w),name)
    obs=[base.observed(x,view) for x in [w,h,e]];pp=[x[1] for x in obs]
    val,grad,meta=moments(*pp,alpha,f)
    if any(np.linalg.eigvalsh(Q.T@Q).min()<1e-8 for Q in meta['Qs']):raise ValueError('causal projection Gram gate')
    if min(np.linalg.norm(a) for a in meta['acoefs'])<1e-8:raise ValueError('projected direction gate')
    parts=[np.einsum('ko,koi,koj->ij',p,g,g)/c.sum() for (c,p),g in zip(obs,grad)]
    cov=sum(parts);zmin=float(np.min(np.abs(meta['s'])/np.maximum(np.sqrt(np.maximum(meta['slopevar'],0)/obs[0][0].sum()),1e-100)))
    return val,cov,meta,name,zmin

def regular(fitted,method):
    val,cov,meta,name,zmin=fitted
    if zmin<4:raise ValueError('pooled recovery strength gate')
    if not np.isfinite(cov).all() or np.trace(cov)<=0:raise ValueError('nonpositive pooled variance')
    cs=base.old.weak.invert_score(*val,cov,1,norm.ppf(.975))
    return assess(cs,method,model=name,min_recovery_z=zmin,L=val[0],J=val[1],root=val[0]/val[1] if val[1] else np.nan)

def finite_bound(fitted,j,h,e,view=0,W=4.,Hbridge=1.):
    """Numerical CP bands + conditional Hoeffding, alpha budgets sum to .05.

    Simultaneous bands permit reuse of J for dictionary/direction learning.
    Positivity is not estimated away: rho_lower=0 gives the scientific range.
    The fitted slope strength gate is unnecessary for validity of this branch.
    """
    val,cov,meta,name,zmin=fitted;K=len(j)
    cj,pj=base.observed(j,view);ch,ph=base.observed(h,view);ce,pe=base.observed(e,view)
    sel=cj[:,32:].reshape(K,16,3,2);sc=sel.sum(3)
    qlo,qhi=cp.cp(sel[:,:,:,1],sc,.01/(48*K))
    slo,shi=cp.cp(sc,cj.sum(),.005/(48*K))
    rlo,rhi=cp.cp(np.array([sc.sum()]),cj.sum(),.005)
    nu=np.array([[ch[k,VI==v].sum() for v in range(16)] for k in range(K)])
    nlo,nhi=cp.cp(nu,ch.sum(),.01/(16*K));nhat=nu/ch.sum()
    delta=np.maximum(abs(qlo-meta['b'][:,:,None]-meta['s'][:,:,None]*Y),abs(qhi-meta['b'][:,:,None]-meta['s'][:,:,None]*Y))
    if rlo[0]<=0:return assess([THETA],'selected_finite',model=name,bias_recovery=np.inf,bias_projection=np.inf,evaluation_radius=np.inf,full_space=1)
    br=float(W/rlo[0]*np.sum(shi*delta*abs(meta['avec']/meta['s'])[:,:,None]))
    bh=float(Hbridge*np.sum(np.maximum(nhi-nhat,nhat-nlo)*abs(meta['avec'])))
    # Include numerical projection residual for any bridge bounded by Hbridge.
    # Each stratum has zeta=(1,C); |h(C)|<=H implies |beta_0|,|beta_1|<=H.
    residual=sum((ch[k].sum()/ch.sum())*Hbridge*np.sum(abs(meta['acoefs'][k]@meta['Qs'][k])) for k in range(K))
    bh+=float(residual)
    recover=(HI[None,:]-meta['b'][:,VI])/meta['s'][:,VI]
    bound=float(np.max(abs(meta['avec'][:,VI])*(abs(recover)+max(abs(t) for t in THETA))))
    er=bound*np.sqrt(2*np.log(2/.02)/ce.sum());rad=br+bh+er
    if val[1]==0:cs=[THETA] if abs(val[0])<=rad else []
    else:
        lo,hi=sorted([(val[0]-rad)/val[1],(val[0]+rad)/val[1]])
        lo=max(THETA[0],lo);hi=min(THETA[1],hi);cs=[(lo,hi)] if lo<=hi else []
    return assess(cs,'selected_finite',model=name,bias_recovery=br,bias_projection=bh,evaluation_radius=er,full_space=int(cs==[THETA]))
