"""Joint observed-probability / missing-mass outer projection.

Two confidence regions: simultaneous CP probabilities; independent split
likelihood with rigorous outer log tangents. Both share channel bands, physical
selection bounds, bridge equations, and McCormick product envelopes.
LP objective certificates use exact dyadic arithmetic and residual repair.
CP special-function quantiles are numerical, widened by 1e-12; endpoint
certification does not certify the statistical library's quantile routine.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.stats import beta
from scipy.optimize import linprog
from fractions import Fraction as F
from decimal import Decimal,localcontext
from functools import lru_cache
import math
THETA=(-1.5,1.5);Y=np.array([-1.,0.,1.])
V=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])

def cp(k,n,alpha):
    k=np.asarray(k);n=np.broadcast_to(n,k.shape)
    lo=np.zeros(k.shape);hi=np.ones(k.shape)
    good=(n>0)&(k>0);lo[good]=beta.ppf(alpha/2,k[good],n[good]-k[good]+1)
    good=(n>0)&(k<n);hi[good]=beta.ppf(1-alpha/2,k[good]+1,n[good]-k[good])
    return np.maximum(0,lo-1e-12),np.minimum(1,hi+1e-12)

def outward(x,sign):
    y=float(x)
    if (sign>0 and F(y)<x) or (sign<0 and F(y)>x):y=np.nextafter(y,np.inf if sign>0 else -np.inf)
    return float(y)

@lru_cache(maxsize=30000)
def log_bracket(q):
    """Rational log enclosure via atanh series after binary range reduction."""
    q=F(q);assert q>0
    k=q.numerator.bit_length()-q.denominator.bit_length()
    m=q/(F(2)**k)
    if m<1:k-=1;m*=2
    def base(x):
        z=(x-1)/(x+1);z2=z*z;power=z;ss=F(0)
        for j in range(24):ss+=power/(2*j+1);power*=z2
        tail=2*abs(power)/(49*(1-z2))
        return 2*ss,2*ss+tail
    a,b=base(m);c,d=base(F(2))
    return (a+k*c,b+k*d) if k>=0 else (a+k*d,b+k*c)

def data_bands(raw):
    raw=np.asarray(raw,int);n=raw.sum();miss=raw[:8].reshape(4,2);sel=raw[8:].reshape(4,3,2)
    pcount=miss.sum(1)+sel.sum((1,2))
    lo,hi=cp(raw,n,.025/32)
    vl,vu=cp(pcount,n,.005/5)
    rl,ru=cp(np.array([sel.sum()]),n,.005/5)
    ql,qu=cp(sel[:,:,1],sel.sum(2),.02/12)
    return dict(lo=lo,hi=hi,vl=vl,vu=vu,rhol=rl[0],rhou=ru[0],ql=ql,qu=qu)

def construct(raw,train=None,mode='CP',W=2.,H=1.):
    """raw is the complete observed count vector; train is a subset split.

    All inference uses raw; universal likelihood alone uses disjoint counts
    train and raw-train. Other marginal confidence events need not be independent.
    """
    raw=np.asarray(raw,int);bands=data_bands(raw)
    # p32, missing outcome mass12, missing joint24, target1, bridge1,
    # target*P(V)4, bridge*P(V)4, then likelihood log variables.
    T=68;HH=69;UT=70;UH=74;BASE=78
    test=raw-train if mode=='UL' else None
    active=np.flatnonzero(test>0) if mode=='UL' else []
    dim=BASE+len(active);G=[];g=[];E=[];e=[]
    bounds=[(0.,1.)]*68+[THETA,(-H,H)]+[THETA]*4+[(-H,H)]*4
    bounds+= [(-1e8,0.)]*len(active)
    def row():return np.zeros(dim)
    def le(r,b):G.append(r);g.append(float(b))
    def eq(r,b):E.append(r);e.append(float(b))
    def pv(v):
        r=row();r[2*v:2*v+2]=1;r[8+6*v:8+6*v+6]=1;return r
    rr=row();rr[:32]=1;eq(rr,1.)
    if mode=='CP':
        for i in range(32):bounds[i]=(bands['lo'][i],bands['hi'][i])
    elif mode=='UL':
        assert train is not None and (test>=0).all() and test.sum()>0
        # Numerator uses Jeffreys-smoothed counts solely from the other split.
        predictor=[F(int(2*c+1),int(2*sum(train)+32)) for c in train]
        lower=F(0)
        for c,p in zip(test,predictor):
            if c:lower+=int(c)*log_bracket(p)[0]
        # log likelihood threshold = sum c log predictor + log(alpha).
        lower+=log_bracket(F(1,40))[0]
        threshold=outward(lower,-1)
        rr=row()
        for j,i in enumerate(active):rr[BASE+j]=-int(test[i])
        le(rr,-threshold)
        for j,i in enumerate(active):
            # Include tangent at one; together with threshold gives finite logs.
            center=F(int(2*test[i]+1),int(2*sum(test)+32))
            anchors=sorted(set([F(1)]+[min(F(1),center*s) for s in [F(1,4),F(1,2),F(3,4),F(1),F(3,2),F(2),F(4)]]))
            for a in anchors:
                # log p <= log a - 1 + p/a. Round both terms upwards.
                intercept=outward(log_bracket(a)[1]-1,1);slope=outward(1/a,1)
                rr=row();rr[BASE+j]=1;rr[i]=-slope;le(rr,intercept)
            bounds[BASE+j]=(outward(F(threshold)/int(test[i]),-1),0.)
    else:raise ValueError(mode)
    rr=row();rr[8:32]=1;le(rr,bands['rhou']);le(-rr,-bands['rhol'])
    for v in range(4):
        vp=pv(v);le(vp,bands['vu'][v]);le(-vp,-bands['vl'][v])
        for hh in range(2):
            rr=row();rr[2*v+hh]=-1
            for y in range(3):rr[44+6*v+2*y+hh]=1
            eq(rr,0.)
        for y in range(3):
            x=32+3*v+y;z=44+6*v+2*y;ss=8+6*v+2*y
            rr=row();rr[x]=-1;rr[z:z+2]=1;eq(rr,0.)
            # Common channel bands apply to both missing and selected masses.
            rr=row();rr[z+1]=1;rr[x]=-bands['qu'][v,y];le(rr,0.)
            rr=row();rr[z+1]=-1;rr[x]=bands['ql'][v,y];le(rr,0.)
            rr=row();rr[ss+1]=1;rr[ss:ss+2]-=bands['qu'][v,y];le(rr,0.)
            rr=row();rr[ss+1]=-1;rr[ss:ss+2]+=bands['ql'][v,y];le(rr,0.)
            # rho_lower*(missing+selected) <= W*selected is an outer
            # consequence of omega=rho/selection_probability <= W.
            rr=row();rr[x]=bands['rhol'];rr[ss:ss+2]=bands['rhol']-W;le(rr,0.)
        for product,x_index,xlo,xhi in [(UT+v,T,*THETA),(UH+v,HH,-H,H)]:
            lo=bands['vl'][v];hi=bands['vu'][v]
            # McCormick envelopes for u=x*P(V=v).
            rr=xlo*vp;rr[x_index]+=lo;rr[product]-=1;le(rr,xlo*lo)
            rr=xhi*vp;rr[x_index]+=hi;rr[product]-=1;le(rr,xhi*hi)
            rr=-xhi*vp;rr[x_index]-=lo;rr[product]+=1;le(rr,-xhi*lo)
            rr=-xlo*vp;rr[x_index]-=hi;rr[product]+=1;le(rr,-xlo*hi)
    for aa in [-1,1]:
        rr=row()
        for v in np.flatnonzero(V[:,0]==aa):
            for y in range(3):rr[32+3*v+y]=Y[y];rr[8+6*v+2*y:8+6*v+2*y+2]=Y[y]
            rr[UT+v]=-V[v,1];rr[UH+v]=-1
        eq(rr,0.)
    # Include every finite bound explicitly for dual certificates.
    absbounds=[]
    for i,(lo,hi) in enumerate(bounds):
        rr=row();rr[i]=1;le(rr,hi);le(-rr,-lo);absbounds.append(max(abs(lo),abs(hi)))
    G=np.asarray(G);g=np.asarray(g);ab=np.asarray(absbounds)
    # Outward cushion for elementary row assembly (at most 64 rounded scalar
    # operations per coefficient); does not certify CP special functions.
    cushion=2.**-40*(1+np.abs(g)+np.abs(G)@ab)
    g=np.nextafter(g+cushion,np.inf)
    return G,g,np.asarray(E),np.asarray(e),ab,T,bands

def certified_bound(G,g,E,e,c,result,absbounds):
    """Exact weak duality with bounded-coordinate residual correction."""
    lam=np.maximum(0,-result.ineqlin.marginals);mu=-result.eqlin.marginals
    residual=[F(float(x)) for x in c];value=F(0)
    for mat,rhs,mult in [(G,g,lam),(E,e,mu)]:
        for row,b,v in zip(mat,rhs,mult):
            if v==0:continue
            vv=F(float(v));value-=F(float(b))*vv
            for j in np.flatnonzero(row):residual[j]+=F(float(row[j]))*vv
    penalty=sum((F(float(b))*abs(r) for b,r in zip(absbounds,residual)),F(0));value-=penalty
    return dict(bound=outward(value,-1),exact_bound=str(value),residual_penalty=float(penalty))

def project(raw,train=None,mode='CP'):
    G,g,E,e,ab,target,bands=construct(raw,train,mode)
    ends=[];certificates=[]
    for sign in [1.,-1.]:
        c=np.zeros(len(ab));c[target]=sign
        res=linprog(c,A_ub=G,b_ub=g,A_eq=E,b_eq=e,bounds=[(None,None)]*len(ab),method='highs')
        if not res.success:
            # Failure is deliberately conservative; no unchecked empty set.
            return dict(intervals=[THETA],failed=1,reason=res.message,certificates=certificates)
        cc=certified_bound(G,g,E,e,c,res,ab);ends.append(cc['bound']*sign);certificates.append(cc)
    lo=max(THETA[0],ends[0]);hi=min(THETA[1],ends[1])
    if lo>hi:return dict(intervals=[THETA],failed=1,reason='endpoint conflict',certificates=certificates)
    return dict(intervals=[(lo,hi)],failed=0,reason='',certificates=certificates)
