"""Regularized growing-sieve TRIV with independent evaluation.

All fitted-system corrections are in the estimated moment, not just its SE.
Five independent samples: anchor, nuisance, dual calibration, derivative,
evaluation. Correctness-regime names are used by synthetic generation only.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.stats import norm

TAU=1.5

@dataclass
class Data:
    h: np.ndarray
    v: np.ndarray
    t: np.ndarray
    z: np.ndarray
    d: np.ndarray
    s: np.ndarray
    y: np.ndarray
    q: np.ndarray

def analytic_signal(t):
    x=2*np.pi*t
    return .025*np.sqrt(2)*(.5*np.sin(x))/(1.25-np.cos(x))

def series(t,K):
    return np.sqrt(2)*np.sin(2*np.pi*t[:,None]*np.arange(1,K+1)[None,:])

def features(data,K):
    one=np.ones(len(data.h)); T=series(data.t,K)
    s=np.column_stack((one,data.z,data.h,T))
    f=np.column_stack((one,data.d,data.z,data.q,T))
    c=np.column_stack((one,data.h,T))
    b=np.column_stack((one,data.h,((data.q-.4)/.1)**2,T))
    return s,f,c,b

def blocks(K):
    sizes=[3+K,4+K,2+K,3+K,3+K]; cuts=np.r_[0,np.cumsum(sizes)]
    return [slice(cuts[j],cuts[j+1]) for j in range(5)]

def equations(data,theta,a,K):
    s,f,c,b=features(data,K); ib,ig,ip,id_,il=blocks(K)
    v=s@theta[ib];mu=f@theta[ig];pi=c@theta[ip]
    dc=b@theta[id_];lc=b@theta[il]
    yobs=np.where(data.s,data.y,0.)
    w=data.s/(a*v);res=yobs-mu; aug=mu+w*res
    g=np.column_stack((s*(data.s/a-v)[:,None],f*(w*res)[:,None],
                       c*(data.z-pi)[:,None],b*(data.d-dc)[:,None],b*(aug-lc)[:,None]))
    score=np.column_stack(((data.z-pi)*(aug-lc),(data.z-pi)*(data.d-dc)))
    return g,score

def evaluate(data,theta,a,K,mass=None):
    n=len(data.h);mass=np.full(n,1/n) if mass is None else mass
    s,f,c,b=features(data,K);ib,ig,ip,id_,il=blocks(K);dim=len(theta)
    v=s@theta[ib];mu=f@theta[ig];pi=c@theta[ip]
    dc=b@theta[id_];lc=b@theta[il]; w=data.s/(a*v)
    res=np.where(data.s,data.y,0.)-mu; aug=mu+w*res
    zr=data.z-pi;dr=data.d-dc;ar=aug-lc
    g,score=equations(data,theta,a,K)
    def cross(F,H,x):return F.T@((mass*x)[:,None]*H)
    A=np.zeros((dim,dim));G=np.zeros((2,dim))
    A[ib,ib]=-cross(s,s,np.ones(n));A[ig,ib]=-cross(f,s,w*res/v)
    A[ig,ig]=-cross(f,f,w);A[ip,ip]=-cross(c,c,np.ones(n))
    A[id_,id_]=-cross(b,b,np.ones(n));A[il,ib]=-cross(b,s,w*res/v)
    A[il,ig]=cross(b,f,1-w);A[il,il]=-cross(b,b,np.ones(n))
    G[0,ib]=-(mass*zr*w*res/v)@s;G[0,ig]=(mass*zr*(1-w))@f
    G[0,ip]=-(mass*ar)@c;G[0,il]=-(mass*zr)@b
    G[1,ip]=-(mass*dr)@c;G[1,id_]=-(mass*zr)@b
    fq=np.zeros_like(f);fq[:,3]=1
    bq=np.zeros_like(b);bq[:,2]=200*(data.q-.4)
    muq=np.full(n,theta[ig][3]);dq=bq@theta[id_];lq=bq@theta[il]
    augq=(1-w)*muq
    gr=np.column_stack((np.zeros_like(s),fq*(w*res)[:,None]-f*(w*muq)[:,None],
        np.zeros_like(c),bq*dr[:,None]-b*dq[:,None],
        bq*ar[:,None]+b*(augq-lq)[:,None]))
    sr=np.column_stack((zr*(augq-lq),-zr*dq))
    return dict(theta=theta,g=g,score=score,A=A,G=G,gr=gr,sr=sr)

def fit(data,a,K,ridge=0.,mass=None):
    n=len(data.h);mass=np.full(n,1/n) if mass is None else mass
    s,f,c,b=features(data,K)
    def ls(F,y,w):
        return np.linalg.solve(F.T@(w[:,None]*F)+ridge*np.eye(F.shape[1]),F.T@(w*y))
    beta=ls(s,data.s/a,mass)
    radius=abs(beta[2])+np.sqrt(2)*np.sum(np.abs(beta[3:]))
    lower=beta[0]+min(0,beta[1])-radius; upper=beta[0]+max(0,beta[1])+radius
    if lower<=.1 or upper>=1.2 or a*upper>1:raise ValueError('label-domain check failed')
    v=s@beta;obs=data.s.astype(bool)
    gamma=ls(f[obs],data.y[obs],mass[obs]/(a*v[obs]))
    alpha=ls(c,data.z,mass);delta=ls(b,data.d,mass)
    mu=f@gamma; aug=mu.copy();aug[obs]+=(data.y[obs]-mu[obs])/(a*v[obs])
    xi=ls(b,aug,mass)
    theta=np.r_[beta,gamma,alpha,delta,xi]
    return evaluate(data,theta,a,K,mass)

def dual_fit(calibration,gamma=0.):
    A,G=calibration['A'],calibration['G']
    # Tikhonov solve min ||A.T w-G.T||^2 + gamma ||w||^2.
    if gamma==0:return np.linalg.solve(A.T,G.T)
    return np.linalg.solve(A@A.T+gamma*np.eye(len(A)),A@G.T)

def primitives(h,v,t,z,u,e,branch,kappa,a):
    q0=.4+.1*(h if branch=='P' else v);sig=analytic_signal(t)
    dx=.2*h+.1*((q0-.4)/.1)**2+sig
    gx=dx+.5*sig+(.2*h if branch=='L' else .2*h**3 if branch=='P' else 0.)
    d=dx+kappa*(z-q0)+u;y=TAU*d+gx+u+e
    vp=.6+.1*z+.1*h+sig+(.1*v*v if branch=='Q' else 0.)
    return d,y,a*vp,q0,dx,gx

def sample(n,branch,kappa,a,rng):
    h,v=rng.uniform(-1,1,(2,n));t=rng.uniform(0,1,n)
    q0=.4+.1*(h if branch=='P' else v);z=rng.binomial(1,q0)
    u,e=rng.choice([-1.,1.],(2,n))
    d,y,p,q0,_,_=primitives(h,v,t,z,u,e,branch,kappa,a)
    s=rng.binomial(1,p).astype(bool)
    return Data(h,v,t,z,d,s,np.where(s,y,np.nan),q0)

def guard_fit(data):
    F=np.column_stack((np.ones(len(data.h)),data.h,data.v))
    return np.linalg.lstsq(F,data.z,rcond=None)[0]

def apply_guard(data,coef):
    F=np.column_stack((np.ones(len(data.h)),data.h,data.v))
    return replace(data,q=np.clip(F@coef,.25,.55))

def cell_ids(data,bins):
    x=np.column_stack(((data.h+1)/2,(data.v+1)/2,data.t))
    k=np.minimum((bins*x).astype(int),bins-1)
    return (k[:,0]*bins+k[:,1])*bins+k[:,2]

def derivative_fit(data,theta,dual,a,K,bins,clip=None):
    ev=evaluate(data,theta,a,K);target=ev['sr']-ev['gr']@dual
    ids=cell_ids(data,bins);count=np.bincount(ids,minlength=bins**3)
    if np.any(count==0):raise ValueError('empty derivative cell')
    coeff=np.column_stack([np.bincount(ids,weights=target[:,j],minlength=bins**3)/count for j in range(2)])
    bound=1e4*np.sqrt(1+K) if clip is None else clip
    return np.clip(coeff,-bound,bound)

def quadratic_set(coef):
    A,B,C=map(float,coef)
    if A==0:
        if B==0:return [(-np.inf,np.inf)] if C<=0 else []
        return [(-np.inf,-C/B)] if B>0 else [(-C/B,np.inf)]
    disc=B*B-4*A*C
    if disc<0:return [(-np.inf,np.inf)] if A<0 else []
    if disc==0:return [(-np.inf,np.inf)] if A<0 else [(-B/(2*A),-B/(2*A))]
    q=-.5*(B+np.copysign(np.sqrt(disc),B))
    lo,hi=sorted([q/A,C/q])
    return [(lo,hi)] if A>0 else [(-np.inf,lo),(hi,np.inf)]

def inference(data,theta,dual,derivative,a,K,bins,alpha=.05):
    ev=evaluate(data,theta,a,K)
    correction=derivative[cell_ids(data,bins)]*(data.z-data.q)[:,None]
    score=ev['score']-ev['g']@dual+correction
    # Nothing is refitted on the independent evaluation sample.
    mean=score.mean(0);cov=np.cov(score,rowvar=False,ddof=1)
    n=len(data.h);crit=norm.ppf(1-alpha/2)**2
    poly=[n*mean[1]**2-crit*cov[1,1],-2*n*mean[0]*mean[1]+2*crit*cov[0,1],
          n*mean[0]**2-crit*cov[0,0]]
    return dict(mean=mean,cov=cov,confidence_set=quadratic_set(poly),polynomial=poly,
        raw_mean=(ev['score']+correction).mean(0),
        ratio=mean[0]/mean[1] if mean[1]!=0 else None)

def run_once(branch,kappa,K,seed=1,encoder_n=24000,split_n=8000,a=.2,bins=4):
    rng=np.random.default_rng(seed)
    guard=guard_fit(sample(encoder_n,branch,kappa,a,rng))
    data=[apply_guard(sample(split_n,branch,kappa,a,rng),guard) for _ in range(4)]
    ridge=.01*np.sqrt((1+K)/(split_n*a));gamma=ridge
    try:
        nuisance=fit(data[0],a,K,ridge)
        calibration=evaluate(data[1],nuisance['theta'],a,K)
        dual=dual_fit(calibration,gamma)
        derivative=derivative_fit(data[2],nuisance['theta'],dual,a,K,bins)
        result=inference(data[3],nuisance['theta'],dual,derivative,a,K,bins)
        residual=np.max(np.abs(nuisance['g'].mean(0)-ridge*nuisance['theta']))
        result.update(failed=False,penalized_equation_residual=float(residual))
    except (ValueError,np.linalg.LinAlgError) as exc:
        result=dict(failed=True,reason=str(exc),confidence_set=[(-np.inf,np.inf)])
    result.update(branch=branch,kappa=kappa,K=K,dimension=15+5*K,
                  ridge=ridge,dual_penalty=gamma,guard=guard)
    return result
