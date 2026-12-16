"""Data-only inference guard for the finite affine-shadow repair.

Post-confirmatory refactor: original frozen source is repaired_mnar.py.
The truth-specific diagnostic guard was replaced by a data-only trace guard;
a complete paired replay checks that every reported confidence set is unchanged.

The direction block is independent. Recovery, causal projection and evaluation
use the original W,H,E blocks. Analytic derivatives include their full random
counts. No physical selection weight or generator parameter enters a fit.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage6/code'))
import mnar_study as old
P=old.PHI;Z=old.ZETA;Y=old.Y;V=old.V
RY=np.column_stack([np.ones(3),Y])
# H-only observed alphabet: 32 missing and 96 selected cells.
VI=np.r_[np.repeat(np.arange(16),2),np.repeat(np.arange(16),6)]
HI=np.r_[np.tile(np.arange(2),16),np.tile(np.arange(2),48)]
SI=np.r_[np.zeros(32),np.ones(96)]
YI=np.r_[np.zeros(32),np.tile(np.repeat(Y,2),16)]

def observed(block,view=0):
    raw=[]
    for d in block:
        f,s=old.channel_counts(d,view)
        raw.append(np.r_[(f-s.sum(1)).ravel(),s.ravel()])
    raw=np.asarray(raw,float)
    return raw,raw/raw.sum()

def moments(pw,ph,pe,alphas,derivatives=True):
    """Smooth extension to positive observed laws; shapes (strata,128).

    Outputs L,J and three centered probability derivatives, each (K,128,2).
    No inverse of the causal slope is used.
    """
    K=len(pw);dtype=np.result_type(pw,ph,pe)
    gw=np.zeros((K,128,2),dtype=dtype);gh=gw.copy();ge=gw.copy()
    L=0.;J=0.;gates=[]
    for k in range(K):
        sw=pw[k,32:].reshape(16,3,2)
        A=np.einsum('vyh,yi,yj->vij',sw,RY,RY)
        b=np.einsum('vyh,yi,h->vi',sw,RY,np.arange(2))
        theta=np.linalg.solve(A,b[...,None])[...,0];bv=theta[:,0];sv=theta[:,1]
        if not np.iscomplexobj(sv) and np.min(np.abs(sv))<1e-8:raise ValueError("affine recovery strength gate")
        hv=np.bincount(VI,weights=ph[k].real,minlength=16) if not np.iscomplexobj(ph) else np.array([ph[k,VI==v].sum() for v in range(16)])
        pi_h=ph[k].sum();Q=P.T@(hv[:,None]*Z)/pi_h
        G=Q.T@Q;alpha=alphas[k];r=np.linalg.solve(G,Q.T@alpha)
        acoef=alpha-Q@r;av=P@acoef
        recover=(HI-bv[VI])/sv[VI]
        xL=P[VI].T@(pe[k]*recover);xJ=P[VI].T@(pe[k]*V[VI,3])
        L+=acoef@xL;J+=acoef@xJ
        ge[k,:,0]=av[VI]*recover;ge[k,:,1]=av[VI]*V[VI,3]
        if derivatives:
            ev=np.array([pe[k,VI==v].sum() for v in range(16)])
            evy=np.array([(pe[k]*recover)[VI==v].sum() for v in range(16)])
            # Derivative of the selected OLS normal equations, including counts.
            gradient_theta=-av[:,None]/sv[:,None]*np.column_stack([ev,evy])
            invA=np.linalg.inv(A)
            dl=np.einsum('vi,vij,yj->vy',gradient_theta,invA,RY)
            residual=np.arange(2)[None,None,:]-bv[:,None,None]-sv[:,None,None]*Y[None,:,None]
            gw[k,32:,0]=(dl[:,:,None]*residual).ravel()
            for z,x in enumerate([xL,xJ]):
                u=np.linalg.solve(G,Q.T@x);px=x-Q@u
                DQ=-np.outer(px,r)-np.outer(acoef,u)
                dval=np.einsum('ij,oi,oj->o',DQ,P[VI],Z[VI])
                gh[k,:,z]=(dval-np.sum(DQ*Q))/pi_h
        # OLS sandwich for the channel slope, used only by the declared gate.
        meat=np.einsum('vyh,vyh,yi,yj->vij',sw,residual**2 if derivatives else (np.arange(2)[None,None,:]-bv[:,None,None]-sv[:,None,None]*Y[None,:,None])**2,RY,RY)
        invA=np.linalg.inv(A);slope_var=np.einsum('vij,vjk,vkl->vil',invA,meat,invA)[:,1,1]
        gates.append(dict(slopes=sv,slope_var=slope_var,Q=Q,a=acoef,theta=theta))
    ge-=np.array([L,J])[None,None,:]
    # Numerically center derivatives on each block's complete observable law.
    if derivatives:
        gw-=np.einsum('ko,koj->j',pw,gw)[None,None,:]
        gh-=np.einsum('ko,koj->j',ph,gh)[None,None,:]
    return np.array([L,J]),[gw,gh,ge],gates

def infer(w,j,h,e,view=0,gate_z=4.):
    """Return full and omitted-training covariance variants on matched data."""
    alphas=[]
    for dat in j:
        if dat['m']==0:raise ValueError('empty direction labels')
        alpha,_,_=old.direction_fit(dat,view,.02*np.sqrt(2000/dat['m']),'joint')
        norm_alpha=np.linalg.norm(alpha)
        if norm_alpha<1e-12:raise ValueError('zero learned direction')
        alphas.append(alpha/norm_alpha)
    cw,pw=observed(w,view);ch,ph=observed(h,view);ce,pe=observed(e,view)
    if min(cw.sum(),ch.sum(),ce.sum())==0:raise ValueError('empty block')
    val,grad,gates=moments(pw,ph,pe,alphas)
    if not np.isfinite(val).all():raise ValueError('nonfinite recovered moment')
    min_z=np.inf
    for g in gates:
        if np.linalg.eigvalsh(g['Q'].T@g['Q']).min()<1e-8:raise ValueError('causal projection Gram gate')
        se=np.sqrt(np.maximum(g['slope_var']/cw.sum(),0))
        zz=np.min(np.abs(g['slopes'])/np.maximum(se,1e-100));min_z=min(min_z,zz)
        if np.min(np.abs(g['slopes']))<1e-8 or zz<gate_z:raise ValueError('affine recovery strength gate')
        if np.linalg.norm(g['a'])<1e-8:raise ValueError('projected direction gate')
    pieces=[np.einsum('ko,koi,koj->ij',p,d,d)/n for p,d,n in zip([pw,ph,pe],grad,[cw.sum(),ch.sum(),ce.sum()])]
    results=[]
    for method,cov in [('repaired_full',sum(pieces)),('repaired_omit_training',pieces[2])]:
        # The confidence set and every fitting gate use observed data only.
        if not np.isfinite(cov).all() or np.trace(cov)<=0:raise ValueError('nonpositive repaired variance')
        cs=old.weak.invert_score(*val,cov,1,norm.ppf(.975))
        # Simulation assessment starts here; TAU never enters a fit or gate.
        vt=float(np.array([1,-old.TAU])@cov@np.array([1,-old.TAU]))
        bounded=bool(cs) and all(np.isfinite(lo) and np.isfinite(hi) for lo,hi in cs)
        geom='empty' if not cs else 'disconnected' if len(cs)>1 else 'whole_line' if cs[0]==(-np.inf,np.inf) else 'half_line' if not bounded else 'interval'
        row=dict(method=method,cover=int(old.weak.contains(cs,old.TAU)),reject_08=int(not old.weak.contains(cs,.8)),geometry=geom,
          unbounded=int(any(not np.isfinite(lo) or not np.isfinite(hi) for lo,hi in cs)),finite_width=sum(hi-lo for lo,hi in cs) if bounded else np.nan,
          root=val[0]/val[1] if val[1]!=0 else np.nan,L=val[0],J=val[1],failed=0,reason='',
          moment_variance=vt,recovery_variance=float(np.array([1,-old.TAU])@pieces[0]@np.array([1,-old.TAU])),
          projection_variance=float(np.array([1,-old.TAU])@pieces[1]@np.array([1,-old.TAU])),evaluation_variance=float(np.array([1,-old.TAU])@pieces[2]@np.array([1,-old.TAU])),
          min_recovery_z=min_z,set_json=__import__('json').dumps(cs))
        results.append(row)
    return results

def implicit_training_influence(jacobian,equation_if,score_gradient):
    """Fixed-rank, fixed-active-set KKT derivative; no pseudoinverse shortcut."""
    if np.linalg.matrix_rank(jacobian)<len(jacobian):raise ValueError('singular estimating system')
    return -np.asarray(equation_if)@np.linalg.solve(np.asarray(jacobian).T,np.asarray(score_gradient))
