"""Run in the package directory: python run.py && python summarize.py."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sys, hashlib, json
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from scipy.stats import norm
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'vendor'))
from mnar_learners import fit_joint, fit_heads
from stage4_inference import invert_score, contains
SEED=26112524
RIDGE=.02
TAU=.4
CRIT=norm.ppf(.975)
def generate(n,rng):
    u=2*rng.integers(2,size=n)-1
    def sign(mu):
        return np.where(rng.random(mu.shape)<(1+mu)/2,1.,-1.)
    x=sign(np.broadcast_to(.25*u[:,None],(n,32)))
    c=sign(.6*u)
    b=.11*(x[:,0]-x[:,1])+.35*(x@((-1.)**np.arange(32)))/32
    d=sign(.25*u+b)
    y=sign(.4*d+.2*u)
    s=rng.random(n)<.1*(1+.5*y+.1*d)
    return np.column_stack([x,c,d,y,s,rng.random(n)])
def observed(raw,gamma):
    x,c,d,y,s,v=raw[:,:32],*raw[:,32:].T
    h=np.where(v<.5+gamma*y,1.,-1.)
    return x,c,d,np.where(s,y,np.nan),s.astype(bool),h
def features(d,k):
    x,c,t,y,s,h=d
    return np.column_stack([np.ones(len(t)),x[:,:k]]),np.column_stack([np.ones(len(t)),c])
def calibration(w):
    _,_,d,y,s,h=w
    critics=np.array([np.ones(len(d)),d,h,d*h]).T
    cells=((d[s]>0)*2+(y[s]>0).astype(int))
    freq=critics[s].T@np.eye(4)[cells]/s.sum()
    fit=lsq_linear(np.vstack([freq,np.sqrt(RIDGE)*np.eye(4)]),np.r_[critics.mean(0),np.sqrt(RIDGE)*np.ones(4)],bounds=(0,4))
    if not fit.success: raise ValueError('weight optimization')
    return fit.x
def weights(d,y,om):
    return om[2*(d>0)+(y>0).astype(int)]
def setup(j,k):
    phi,z=features(j,k)
    _,_,d,y,s,h=j
    mass=np.where(s,.1/s.sum(),.9/(~s).sum())
    ck=z.T@(mass[:,None]*phi)
    direction=phi.T@(mass*d)
    p=phi[s]; sy=y[s,None]; sh=h[s,None]
    crit=np.c_[p,p*sy]
    rec=crit.T@np.c_[p,p*sh]/len(p)
    target=crit.T@(p*sy)/len(p)
    return ck,direction,rec,target
def directions(mats,fixed):
    ck,d,rec,target=mats
    if fixed:
        a=np.zeros(len(d)); a[1:3]=[.5,-.5]
        g=np.linalg.solve(rec.T@rec+RIDGE*np.eye(rec.shape[1]),rec.T@target@a)
    else:
        mat=np.block([[ck,np.zeros((2,rec.shape[1]))],[-target,rec]])
        fit=fit_joint(mat,np.r_[d,np.zeros(rec.shape[1])],RIDGE)
        if fit.objective_gap_certificate>1e-6: raise ValueError('joint certificate')
        a,g=np.split(fit.coefficients,[len(d)])
    return a,g
def head_fit(block,k,om):
    p,z=features(block,k)
    _,_,d,y,s,_=block
    return fit_heads(p.T@z/len(p),p[s].T@(y[s]*weights(d[s],y[s],om))/s.sum(),p.T@d/len(d),RIDGE)
def mar_truth(e,gamma):
    x,c,d,_,_,h=e
    b=.11*(x[:,0]-x[:,1])+.35*(x@((-1.)**np.arange(32)))/32
    odds=x.sum(1)*np.log(1.25/.75)+c*np.log(1.6/.4)+np.log((1+d*(b+.25))/(1+d*(b-.25)))
    mu=.4*d+.2*np.tanh(odds/2)
    prob=(1+mu)*(1+2*gamma*h)/((1+mu)*(1+2*gamma*h)+(1-mu)*(1-2*gamma*h))
    rpos=.1*(1.5+.1*d); rneg=.1*(.5+.1*d)
    propensity=prob*rpos+(1-prob)*rneg
    return propensity,2*prob*rpos/propensity-1
def evaluate(e,k,a,g,om,heads,gamma,method,mar):
    x,c,d,y,s,h=e
    p,z=features(e,k); ins=p@a
    if method=='MAR':
        propensity,q=mar
        lhs=ins*(q-c/3)
        lhs[s]+=ins[s]*(y[s]-q[s])/propensity[s]
        slope=ins*d
    else:
        if method=='oracle':
            gh=ins*h/(2*gamma); hy=c/3; hd=0
            w=1/(1+.5*y[s]+.1*d[s])
        else:
            gh=np.c_[p,p*h[:,None]]@g; hy=z@heads[0]; hd=z@heads[1]
            w=weights(d[s],y[s],om)
        base=gh-ins*hy; corr=w*(ins[s]*y[s]-gh[s])
        lhs=base.copy()
        lhs[s]+=(corr-corr.mean())/s.mean()
        lhs+=corr.mean()
        slope=ins*(d-hd)
    L,J=lhs.mean(),slope.mean()
    cov=np.cov(lhs,slope,ddof=0)
    if not np.isfinite(cov).all() or np.trace(cov)<=0: raise ValueError('variance')
    cs=invert_score(L,J,cov,len(d),CRIT)
    width=sum(hi-lo for lo,hi in cs)
    geometry=('empty' if not cs else 'whole_line' if cs==[(-np.inf,np.inf)] else 'disconnected' if len(cs)>1 else 'unbounded' if np.isinf(width) else 'bounded')
    return dict(root=L/J if J else np.nan,score=L-TAU*J,slope=J,width=width,geometry=geometry,cover=int(contains(cs,TAU)),failed=0,reason='',intervals=str(cs))
def rep(i):
    def rng(b):return np.random.default_rng(np.random.SeedSequence([SEED,i,b]))
    raw=[generate(4000,rng(b)) for b in range(3)]
    r=rng(3); chunks=[]; pos=neg=0
    while pos<400 or neg<14400:
        batch=generate(4000,r); chunks.append(batch)
        pos+=int(batch[:,35].sum()); neg+=len(batch)-int(batch[:,35].sum())
    pool=np.vstack(chunks); selected=pool[:,35].astype(bool)
    lab=pool[selected][:400]; missing=pool[~selected][:14400]
    rows=[]
    for gamma in (.1,.4):
        w,b,e=[observed(t,gamma) for t in raw]; mar=mar_truth(e,gamma)
        for count in (3600,14400):
            j=observed(np.vstack([lab,missing[:count]]),gamma)
            for k in (2,32):
                mats=setup(j,k)
                for fixed in (False,True):
                    for method in ('fit','oracle','MAR'):
                        try:
                            a,g=directions(mats,fixed)
                            om=calibration(w) if method=='fit' else None
                            heads=head_fit(b,k,om) if method=='fit' else None
                            row=evaluate(e,k,a,g,om,heads,gamma,method,mar)
                        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as err:
                            row=dict(root=np.nan,score=np.nan,slope=np.nan,width=np.inf,geometry='whole_line',cover=1,failed=1,reason=str(err),intervals='[(-inf, inf)]')
                        rows.append(dict(rep=i,gamma=gamma,missing_J=count,K=k,direction='fixed' if fixed else 'joint',recovery=method,mW=w[4].sum(),mJ=400,mH=b[4].sum(),mE=e[4].sum(),**row))
    return rows
if __name__=='__main__':
    assert hashlib.sha256((ROOT/'protocol.md').read_bytes()).hexdigest()==(ROOT/'protocol.sha256').read_text().split()[0]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[row for group in pool.map(rep,range(160)) for row in group]
    pd.DataFrame(rows).to_csv(ROOT/'replications.csv.gz',index=False,compression={'method':'gzip','mtime':0})
