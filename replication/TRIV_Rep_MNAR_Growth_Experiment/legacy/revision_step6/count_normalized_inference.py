"""Observed-data entry point for the retained Stage 6 estimator.

Use only observed training/evaluation counts. Historical simulator code and
records remain immutable. Population truth enters neither gates nor inversion.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys
import numpy as np
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'stage6/code'))
import mnar_study as historical

def invert_fitted(fits, counts, mode='mnar', uncentered=False):
    n=sum(d['n'] for d in counts);m=sum(d['m'] for d in counts)
    if n<=0 or m==0:raise ValueError('zero evaluation labels')
    fr=[];vr=[];ur=[];sr=[];cr=[]
    for fit,dat in zip(fits,counts):
        f,v,u,s=historical.arrays(fit,mode)
        fr.append(f);vr.append(v);ur.append(u);sr.append(s)
        cr.append(np.r_[dat['missing'].ravel(),dat['sel'].ravel()])
    f,v,u,s,cnt=map(np.concatenate,(fr,vr,ur,sr,cr))
    pw=cnt/n;rh=m/n
    if mode=='mar':
        lhs=f+u;L=pw@lhs;J=pw@v;q=lhs-L;r=v-J
    else:
        cc=(cnt@u)/m;L=pw@f+cc;J=pw@v
        q=f-pw@f+s/rh*(u-cc) if not uncentered else f+s/rh*u-L
        r=v-J
    cov=np.array([[pw@(q*q),pw@(q*r)],[pw@(q*r),pw@(r*r)]])
    if not np.isfinite(cov).all() or np.trace(cov)<=0:
        raise ValueError('zero/nonfinite variance')
    confidence_set=historical.weak.invert_score(L,J,cov,n,norm.ppf(.975))
    return dict(L=L,J=J,covariance=cov,n=n,confidence_set=confidence_set)

def fit_and_invert(w,j,h,e,method='joint',view=0):
    """Same declared dictionaries/tuning; full-line fallback; no oracle branch.

    w,j,h,e are observed count blocks in the frozen Stage 6 format. The MNAR
    dictionaries, recoverability and inference conditions must still hold.
    'MAR_diagnostic' and 'uncentered_variance' retain their diagnostic roles.
    """
    if method not in ('joint','sequential','MAR_diagnostic','uncentered_variance'):
        raise ValueError('unsupported method')
    try:
        if method=='MAR_diagnostic':
            fits=historical.fit_mar(w,j,h);mode='mar'
        else:
            fits=historical.fit_mnar(w,j,h,view,'sequential' if method=='sequential' else 'joint')
            mode='mnar'
        return {**invert_fitted(fits,e,mode,method=='uncentered_variance'),'failed':False}
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
        return dict(confidence_set=[(-np.inf,np.inf)],failed=True,reason=str(exc))
