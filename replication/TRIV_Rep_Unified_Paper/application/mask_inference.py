"""Conditional finite-release masking inference; not population causal inference.

All fitted directions/heads must be fixed before drawing evaluation masks.
Full outcomes belong only in the separate reference evaluator, never this API.
"""
import sys
from pathlib import Path
from statistics import NormalDist
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from triv_sieve import score_coefficients, quadratic_set

def affine_set(intercept,slope,radius):
    if not np.isfinite(radius) or radius<0: raise ValueError('Invalid radius')
    return quadratic_set(slope*slope,-2*intercept*slope,intercept*intercept-radius*radius)

def mask_inference(a,d,hy,hd,q,s,y_observed,p,alpha=.05,bounds=(0.,1.)):
    """Return exact Bernstein guarantee and secondary asymptotic Gaussian set.

    Missing Y entries are ignored even if NaN. Outcome bounds are scientific
    design inputs. The Bernstein variance bound does not inspect hidden Y.
    """
    a,d,hy,hd,q,s,y_observed,p=[np.asarray(x,dtype=float) for x in
                              [a,d,hy,hd,q,s,y_observed,p]]
    if len(a)==0 or not 0<alpha<1: raise ValueError('Invalid n or alpha')
    lo,hi=map(float,bounds)
    if not np.isfinite([lo,hi]).all() or lo>=hi: raise ValueError('Invalid outcome bounds')
    if np.any((q<lo)|(q>hi)): raise ValueError('q must be clipped to declared bounds')
    u,v=score_coefficients(a,d,s,y_observed,q,p,hy,hd)
    selected=s==1
    if np.any((y_observed[selected]<lo)|(y_observed[selected]>hi)):
        raise ValueError('Observed Y violates declared bounds')
    n=len(a); intercept=float(u.mean()); slope=float(v.mean())
    e_selected=a[selected]*(y_observed[selected]-q[selected])
    variance_hat=float(np.sum((1-p[selected])/p[selected]**2*e_selected**2)/n**2)
    c=np.abs(a)*np.maximum(np.abs(hi-q),np.abs(lo-q))
    variance_upper=float(np.sum((1-p)/p*c*c)/n**2)
    # At p=1 there is no random contribution; assigning bound zero is exact.
    row_bounds=np.where(p<1,c*np.maximum(1.,(1-p)/p)/n,0.)
    bound=float(np.max(row_bounds)); x=float(np.log(2/alpha))
    radius=bound*x/3+np.sqrt((bound*x/3)**2+2*variance_upper*x)
    bernstein=affine_set(intercept,slope,float(radius))
    if variance_hat>0:
        z=NormalDist().inv_cdf(1-alpha/2)
        gaussian=affine_set(intercept,slope,float(z*np.sqrt(variance_hat)))
        fallback=False
    else:
        gaussian={'kind':'all','intervals':[[None,None]],'reason':'Nonpositive mask variance'}
        fallback=True
    return {'intercept':intercept,'slope':slope,'mask_variance_hat':variance_hat,
            'variance_upper':variance_upper,'summand_bound':bound,
            'bernstein_radius':float(radius),'bernstein_set':bernstein,
            'gaussian_set':gaussian,'gaussian_variance_fallback':fallback,
            'labels':int(selected.sum()),'alpha':alpha,
            'scope':'Conditional on fixed released records and training fits; uncertainty is evaluation masking only.'}

def reference_moment(a,d,hy,hd,y_full):
    """Auditor-only, after fit freezing. This is not a causal ground-truth API."""
    a,d,hy,hd,y_full=[np.asarray(x,dtype=float) for x in [a,d,hy,hd,y_full]]
    if any(x.shape!=a.shape for x in [d,hy,hd,y_full]) or a.ndim!=1:
        raise ValueError('Reference array mismatch')
    if any(not np.isfinite(x).all() for x in [a,d,hy,hd,y_full]):
        raise ValueError('Reference requires fully observed finite inputs')
    intercept=float(np.mean(a*(y_full-hy)));slope=float(np.mean(a*(d-hd)))
    return {'intercept':intercept,'slope':slope,
            'root':None if slope==0 else intercept/slope,
            'zero_moment_set':'all' if slope==0 and intercept==0 else
                              ('empty' if slope==0 else 'point')}
