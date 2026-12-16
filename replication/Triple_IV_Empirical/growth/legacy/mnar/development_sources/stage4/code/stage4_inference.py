"""Weak-identification inference for the normalized TRIV MNAR moment.

Analytic interval-union inversion; finite-dimensional confidence projection;
outward LP dual certificates, exact for the supplied floating coefficient arrays.
Scientific model, range, approximation, and drift bounds must be supplied.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as F
import math
import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta


def normalize(intervals):
    result = []
    for left, right in sorted(intervals):
        if left > right:
            continue
        if result and left <= result[-1][1]:
            result[-1] = (result[-1][0], max(right, result[-1][1]))
        else:
            result.append((float(left), float(right)))
    return result


def intersection(first, second):
    return normalize([(max(a,c), min(b,d)) for a,b in first for c,d in second
                      if max(a,c) <= min(b,d)])


def contains(intervals, value):
    return any(a <= value <= b for a,b in intervals)


def fraction_float(value, direction):
    """Round a finite rational outward, direction=-1 for lower, +1 for upper."""
    value = F(value)
    try:
        result = float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf
    if not math.isfinite(result):
        return result
    if (direction < 0 and F(result) > value) or (direction > 0 and F(result) < value):
        result = float(np.nextafter(result, -math.inf if direction < 0 else math.inf))
    return result


def quadratic_set(a, b, c):
    """All real t with a*t**2+b*t+c <= 0, outward-rounded endpoints.

    Coefficient/discriminant signs are exact for supplied floats. No tolerance
    reclassifies a nearly linear quadratic as a linear inequality.
    """
    a, b, c = map(lambda x: F(float(x)), (a,b,c))
    if a == 0:
        if b == 0:
            return [(-math.inf, math.inf)] if c <= 0 else []
        root = -c/b
        return [(-math.inf, fraction_float(root, 1))] if b > 0 else [(fraction_float(root,-1),math.inf)]
    disc = b*b-4*a*c
    if disc < 0:
        return [(-math.inf,math.inf)] if a < 0 else []
    if disc == 0:
        if a < 0:
            return [(-math.inf,math.inf)]
        root = -b/(2*a)
        return [(fraction_float(root,-1), fraction_float(root,1))]
    with localcontext() as ctx:
        ctx.prec = 90
        def dec(x): return Decimal(x.numerator)/Decimal(x.denominator)
        sd = dec(disc).sqrt()
        roots = sorted([float((-dec(b)-sd)/(2*dec(a))), float((-dec(b)+sd)/(2*dec(a)))])
    lo, hi = roots
    vertex = -b/(2*a)
    def value(x): return a*F(x)**2+b*F(x)+c
    if a > 0:
        lo = float(np.nextafter(lo, -math.inf)); hi = float(np.nextafter(hi, math.inf))
        for _ in range(16):
            if F(lo) <= vertex and value(lo) >= 0: break
            lo = float(np.nextafter(lo,-math.inf))
        else: return [(-math.inf,math.inf)]
        for _ in range(16):
            if F(hi) >= vertex and value(hi) >= 0: break
            hi = float(np.nextafter(hi,math.inf))
        else: return [(-math.inf,math.inf)]
        return [(lo,hi)]
    # Exterior set: enlarge the left ray to the right and the right ray to the left.
    lo = float(np.nextafter(lo,math.inf)); hi = float(np.nextafter(hi,-math.inf))
    for _ in range(16):
        if value(lo) >= 0: break
        lo = float(np.nextafter(lo,math.inf))
    else: return [(-math.inf,math.inf)]
    for _ in range(16):
        if value(hi) >= 0: break
        hi = float(np.nextafter(hi,-math.inf))
    else: return [(-math.inf,math.inf)]
    return normalize([(-math.inf,lo),(hi,math.inf)])


def score_summary(f0, v, u, selected):
    """Normalized score sufficient statistics, with u unused when S=0."""
    f0,v,u = [np.asarray(x,float) for x in (f0,v,u)]
    raw = np.asarray(selected)
    if not np.isin(raw,[0,1]).all(): raise ValueError('S must be binary')
    ss = raw.astype(bool); n = len(ss); m = int(ss.sum())
    if n == 0 or any(x.shape != (n,) for x in (f0,v,u)): raise ValueError('invalid row arrays')
    if not np.isfinite(f0).all() or not np.isfinite(v).all() or not np.isfinite(u[ss]).all():
        raise ValueError('nonfinite observed inputs')
    if m == 0: return {'N':n,'M':0,'available':False}
    rho=m/n; c=float(u[ss].mean())
    q=f0-f0.mean(); q[ss]+=(u[ss]-c)/rho
    rr=v-v.mean()
    covariance=np.array([[q@q,q@rr],[q@rr,rr@rr]])/n
    return {'N':n,'M':m,'available':True,'L':float(f0.mean()+c),
            'J':float(v.mean()),'rho':rho,'c':c,'V':covariance,'q':q,'r':rr}


def invert_score(l, j, covariance, n, critical, bias0=0., bias1=0., theta=(-math.inf,math.inf)):
    """Invert |L-tJ| <= b0+b1|t| + critical*sqrt(V(t)/n)."""
    v=np.asarray(covariance,float)
    if v.shape != (2,2) or not np.allclose(v,v.T): raise ValueError('need symmetric 2x2 covariance')
    if np.linalg.eigvalsh(v).min() < -1e-12*max(1.,np.linalg.norm(v)):
        raise ValueError('covariance is not positive semidefinite')
    if n <= 0 or critical < 0 or min(bias0,bias1) < 0: raise ValueError('invalid n, critical value, or allowance')
    k=critical**2/n
    if bias0 == 0 and bias1 == 0:
        result=quadratic_set(j*j-k*v[1,1], -2*l*j+2*k*v[0,1], l*l-k*v[0,0])
        return intersection(result,[theta])
    accepted=[]
    for s in [-1,1]:
        sign_t=[(-math.inf,0.)] if s < 0 else [(0.,math.inf)]
        for e in [-1,1]:
            # e*(L-Jt)>=0.
            sign_m=quadratic_set(0.,e*j,-e*l)
            region=intersection(sign_t,sign_m)
            d0=e*l-bias0; d1=-e*j-bias1*s
            accepted+=intersection(region,quadratic_set(0.,d1,d0))
            positive=intersection(region,quadratic_set(0.,-d1,-d0))
            qset=quadratic_set(d1*d1-k*v[1,1],2*d0*d1+2*k*v[0,1],d0*d0-k*v[0,0])
            accepted+=intersection(positive,qset)
    return intersection(normalize(accepted),[theta])


def finite_score_band(l,j,n,m,ranges,alpha=.05,directions=1,bias0=0.,bias1=0.,theta=(-math.inf,math.inf)):
    if m == 0: return [theta]
    if min(n,m) <= 0 or not 0 < alpha < 1 or directions < 1: raise ValueError('invalid count or level')
    rf,rv,ru=map(float,ranges)
    if min(rf,rv,ru) < 0: raise ValueError('range lengths must be nonnegative')
    an=math.sqrt(math.log(6*directions/alpha)/(2*n)); am=math.sqrt(math.log(6*directions/alpha)/(2*m))
    return invert_score(l,j,np.zeros((2,2)),1,0.,bias0+rf*an+ru*am,bias1+rv*an,theta)


def matrix_radii(n,m,p,mweights,r,q,alpha=.05):
    if m == 0: return None
    if min(n,m) <= 0 or not 0 < alpha < 1: raise ValueError('invalid count or level')
    count=p*mweights+p+r*mweights+r+r*q+1
    return (math.sqrt(math.log(2*count/alpha)/(2*n)),
            math.sqrt(math.log(2*count/alpha)/(2*m)))


def projection_branch(A,b,B,d,Q,rho_lower,W,H,eN,eM,ystar,dstar,deltaB,deltaC,sign,theta,error_bounds=None):
    A,b,B,d,Q=[np.asarray(x,float) for x in (A,b,B,d,Q)]
    p,m=A.shape; r,q=Q.shape; nv=m+2*q+1; target=nv-1
    deltaB=np.broadcast_to(deltaB,(p,)); deltaC=np.broadcast_to(deltaC,(r,))
    if B.shape != (r,m) or b.shape != (p,) or d.shape != (r,): raise ValueError('incompatible matrices')
    if sign not in [-1,1] or min(W-1,H,eN,eM,ystar,dstar,rho_lower) < 0: raise ValueError('invalid bounds')
    if np.any(deltaB < 0) or np.any(deltaC < 0): raise ValueError('negative sensitivity budget')
    if error_bounds is None:
        EA=np.full_like(A,eM); EB=np.full_like(B,2*ystar*eM)
        eb=np.full(p,eN);ed=np.full(r,2*dstar*eN);eq=np.full(r,eN)
    else:
        EA=np.asarray(error_bounds['A']);EB=np.asarray(error_bounds['B'])
        eb=np.asarray(error_bounds['b']);ed=np.asarray(error_bounds['d'])
        eq=np.asarray(error_bounds['Q']).max(axis=1)
        if EA.shape!=A.shape or EB.shape!=B.shape or eb.shape!=b.shape or ed.shape!=d.shape:
            raise ValueError('invalid coefficient band dimensions')
        if any(np.any(z<0) for z in (EA,EB,eb,ed,eq)):raise ValueError('negative coefficient radius')
    grows=[]; rhs=[]
    for s in [-1.,1.]:
        z=np.zeros((p,nv)); z[:,:m]=s*A-EA
        grows.extend(z); rhs.extend(s*b+deltaB+eb)
        z=np.zeros((r,nv)); z[:,:m]=s*B-EB
        z[:,m:m+q]=-s*Q; z[:,m+q:m+2*q]=s*Q
        z[:,-1]=-s*d-ed*sign
        grows.extend(z); rhs.extend(deltaC+eq*H)
    for j in range(m):
        z=np.zeros(nv); z[j]=1; grows.append(z); rhs.append(W)
        grows.append(-z); rhs.append(-rho_lower)
    for j in range(m,m+2*q):
        z=np.zeros(nv); z[j]=-1; grows.append(z); rhs.append(0.)
    z=np.zeros(nv);z[m:m+2*q]=1;grows.append(z);rhs.append(H)
    z=np.zeros(nv);z[-1]=-sign;grows.append(z);rhs.append(0.)
    if math.isfinite(theta[1]):
        z=np.zeros(nv);z[-1]=1;grows.append(z);rhs.append(theta[1])
    if math.isfinite(theta[0]):
        z=np.zeros(nv);z[-1]=-1;grows.append(z);rhs.append(-theta[0])
    bounds=np.r_[np.full(m,W),np.full(2*q,H),
                 max(abs(theta[0]),abs(theta[1])) if all(map(math.isfinite,theta)) else math.inf]
    return np.array(grows),np.array(rhs),bounds,target


def exact_dual_certificate(G,g,c,lam,coordinate_bounds,target):
    """Weak-duality bound using exact dyadic inputs and rational residual repair."""
    gg=[[F(float(z)) for z in row] for row in np.asarray(G)]
    bb=[F(float(z)) for z in g]; cc=[F(float(z)) for z in c]
    ll=[F(float(max(z,0.))) for z in lam]
    unbounded=[j for j,b in enumerate(coordinate_bounds) if not math.isfinite(b)]
    if unbounded:
        if unbounded != [target]: return None
        total=sum((row[target]*l for row,l in zip(gg,ll)),F(0))
        required=-cc[target]
        if total == 0 or total*required <= 0: return None
        factor=required/total;ll=[v*factor for v in ll]
    residual=[cc[j]+sum((row[j]*l for row,l in zip(gg,ll)),F(0)) for j in range(len(cc))]
    if any(residual[j] != 0 for j in unbounded): return None
    penalty=sum((F(float(b))*abs(rr) for b,rr in zip(coordinate_bounds,residual) if math.isfinite(b)),F(0))
    value=-sum((b*l for b,l in zip(bb,ll)),F(0))-penalty
    return {'bound':fraction_float(value,-1),'exact_bound':str(value),
            'residual_penalty':float(penalty),'target_residual':str(residual[target])}


def exact_farkas_certificate(G,g,lam,coordinate_bounds,target):
    gg=[[F(float(z)) for z in row] for row in np.asarray(G)]
    bb=[F(float(z)) for z in g];ll=[F(float(max(z,0.))) for z in lam]
    unbounded=[j for j,b in enumerate(coordinate_bounds) if not math.isfinite(b)]
    if unbounded and unbounded != [target]: return None
    if unbounded:
        total=sum((row[target]*l for row,l in zip(gg,ll)),F(0))
        if total != 0:
            candidates=[i for i,row in enumerate(gg) if row[target]*total < 0]
            if not candidates: return None
            i=max(candidates,key=lambda k:abs(gg[k][target]));ll[i]+=-total/gg[i][target]
    residual=[sum((row[j]*l for row,l in zip(gg,ll)),F(0)) for j in range(len(coordinate_bounds))]
    if any(residual[j] != 0 for j in unbounded): return None
    penalty=sum((F(float(b))*abs(rr) for b,rr in zip(coordinate_bounds,residual) if math.isfinite(b)),F(0))
    value=sum((b*l for b,l in zip(bb,ll)),F(0))+penalty
    return {'certified_empty':value < 0,'exact_margin':str(value),'margin':float(value)}


def solve_projection_branch(G,g,coordinate_bounds,target,sign,theta):
    fallback=intersection([theta],[(-math.inf,0.)] if sign < 0 else [(0.,math.inf)])
    if not fallback: return {'intervals':[],'certificates':[],'status':'empty scientific sign branch'}
    bounds=[(None,None)]*G.shape[1]; endpoints=[]; certs=[]
    for csign in [1.,-1.]:
        c=np.zeros(G.shape[1]);c[target]=csign
        result=linprog(c,A_ub=G,b_ub=g,bounds=bounds,method='highs')
        if result.status == 2:
            feq=np.vstack([G.T,np.ones((1,len(g)))])
            frhs=np.r_[np.zeros(G.shape[1]),1.]
            dual=linprog(g,A_eq=feq,b_eq=frhs,bounds=[(0,None)]*len(g),method='highs')
            empty=exact_farkas_certificate(G,g,dual.x,coordinate_bounds,target) if dual.success else None
            if empty and empty['certified_empty']:
                return {'intervals':[],'certificates':[empty],'status':'certified empty'}
            return {'intervals':fallback,'certificates':[],'status':'infeasibility not certified; outer fallback'}
        if result.success:
            cert=exact_dual_certificate(G,g,c,-result.ineqlin.marginals,coordinate_bounds,target)
            certs.append(cert)
            endpoints.append(cert['bound'] if cert else -math.inf)
        else:
            certs.append({'solver_status':int(result.status),'outward_fallback':True})
            endpoints.append(-math.inf)
    lo,hi=endpoints[0],-endpoints[1]
    if lo > hi:
        return {'intervals':fallback,'certificates':certs,'status':'endpoint conflict; outer fallback'}
    return {'intervals':intersection([(lo,hi)],fallback),'certificates':certs,'status':'outer certified bounds'}


def confidence_projection(A,b,B,d,Q,n,mselected,rhohat,W,H,ystar,dstar,
                          alpha=.05,deltaB=0.,deltaC=0.,theta=(-math.inf,math.inf),
                          radii=None,error_bounds=None,rho_lower_override=None):
    """Two sign-branch LP projection, simultaneous coverage under the manuscript model."""
    if mselected == 0:
        return {'intervals':[theta],'branches':[],'status':'zero labels; full scientific space'}
    p,mw=np.shape(A);r,q=np.shape(Q)
    eN,eM=matrix_radii(n,mselected,p,mw,r,q,alpha) if radii is None else radii
    rho_lower=max(0.,rhohat-eN) if rho_lower_override is None else rho_lower_override
    branches=[]
    for sign in [-1,1]:
        arrays=projection_branch(A,b,B,d,Q,rho_lower,W,H,eN,eM,ystar,dstar,deltaB,deltaC,sign,theta,error_bounds)
        branches.append(solve_projection_branch(*arrays,sign,theta))
    return {'intervals':normalize([iv for branch in branches for iv in branch['intervals']]),
            'branches':branches,'eN':eN,'eM':eM,'rho_lower':rho_lower,
            'status':'completed'}


def binomial_interval(count,total,alpha):
    count=int(count);total=int(total)
    if total <= 0 or not 0 <= count <= total or not 0 < alpha < 1:
        raise ValueError('invalid binomial interval input')
    lo=0. if count==0 else float(beta.ppf(alpha/2,count,total-count+1))
    hi=1. if count==total else float(beta.ppf(1-alpha/2,count+1,total-count))
    return max(0.,float(np.nextafter(lo,-math.inf))),min(1.,float(np.nextafter(hi,math.inf)))


def categorical_confidence_inputs(full_counts,selected_counts,y_values,a_index,c_index,d_values,alpha=.05):
    """Exact-binomial primitive bands propagated to the finite-support matrices.

    full_counts[v,b] includes all rows; selected_counts[v,y,b] is its labeled
    subset. Alphabets and scientific views must be specified in advance.
    """
    full=np.asarray(full_counts);sel=np.asarray(selected_counts)
    if np.any(full<0) or np.any(sel<0) or np.any(full!=np.floor(full)) or np.any(sel!=np.floor(sel)):
        raise ValueError('counts must be nonnegative integers')
    nv,nb=full.shape
    if sel.ndim!=3 or sel.shape[0]!=nv or sel.shape[2]!=nb or np.any(sel.sum(axis=1)>full):
        raise ValueError('selected counts must be a subset of full counts')
    n=int(full.sum());m=int(sel.sum());ny=sel.shape[1]
    if m==0:return {'N':n,'M':0,'available':False}
    y=np.asarray(y_values,float);dval=np.asarray(d_values,float)
    ai=np.asarray(a_index,int);ci=np.asarray(c_index,int)
    if y.shape!=(ny,) or any(z.shape!=(nv,) for z in (dval,ai,ci)):
        raise ValueError('invalid finite support maps')
    if min(ai.min(),ci.min())<0:raise ValueError('category indices must be nonnegative')
    r=int(ai.max()+1);q=int(ci.max()+1);p=nv*nb+nv;mw=nv*ny
    level=alpha/(full.size+sel.size+1)
    flo=np.zeros_like(full,dtype=float);fhi=flo.copy();slo=np.zeros_like(sel,dtype=float);shi=slo.copy()
    for idx in np.ndindex(full.shape):flo[idx],fhi[idx]=binomial_interval(full[idx],n,level)
    for idx in np.ndindex(sel.shape):slo[idx],shi[idx]=binomial_interval(sel[idx],m,level)
    rlo,rhi=binomial_interval(m,n,level)
    def mapped(fp,sp):
        A=np.zeros((p,mw));B=np.zeros((r,mw));b=np.r_[fp.ravel(),fp.sum(axis=1)]
        d=np.zeros(r);Q=np.zeros((r,q))
        for v in range(nv):
            for j in range(ny):
                col=v*ny+j
                A[v*nb:(v+1)*nb,col]=sp[v,j]
                A[nv*nb+v,col]=sp[v,j].sum()
                B[ai[v],col]=y[j]*sp[v,j].sum()
            d[ai[v]]+=dval[v]*fp[v].sum();Q[ai[v],ci[v]]+=fp[v].sum()
        return {'A':A,'b':b,'B':B,'d':d,'Q':Q}
    point=mapped(full/n,sel/m)
    lo=mapped(flo,slo);hi=mapped(fhi,shi)
    # Correct sign propagation for known negative Y and D coefficients.
    for v in range(nv):
        for j in range(ny):
            if y[j]<0:
                col=v*ny+j
                lo['B'][ai[v],col]=y[j]*shi[v,j].sum()
                hi['B'][ai[v],col]=y[j]*slo[v,j].sum()
    lo['d']=np.zeros(r);hi['d']=np.zeros(r)
    for v in range(nv):
        lo['d'][ai[v]]+=dval[v]*(flo[v].sum() if dval[v]>=0 else fhi[v].sum())
        hi['d'][ai[v]]+=dval[v]*(fhi[v].sum() if dval[v]>=0 else flo[v].sum())
    errors={key:np.maximum(point[key]-lo[key],hi[key]-point[key]) for key in point}
    return {'available':True,'N':n,'M':m,'rhohat':m/n,'rho_lower':rlo,'rho_upper':rhi,
            'matrices':point,'errors':errors,'primitive_bands':{'full_lower':flo,'full_upper':fhi,
            'selected_lower':slo,'selected_upper':shi},'method':'simultaneous Clopper-Pearson primitive bands'}
