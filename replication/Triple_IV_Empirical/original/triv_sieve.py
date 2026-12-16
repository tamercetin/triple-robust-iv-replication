"""Archive-recovery compatibility interface (edition 2.1).
The original triv_sieve.py was in the truncated ZIP tail. This file restores only
quadratic_set, the API used by retained mc/ and nonlinear/ pipelines. It does not
claim to reconstruct the unavailable original full sieve implementation.
"""
from mnar.development_sources.stage4.code.stage4_inference import quadratic_set as _q
import math

def quadratic_set(a,b,c):
    iv=_q(a,b,c)
    if not iv:k='empty'
    elif len(iv)>1:k='two_rays'
    elif iv[0]==(-math.inf,math.inf):k='all'
    elif iv[0][0]==-math.inf:k='left_ray'
    elif iv[0][1]==math.inf:k='right_ray'
    elif iv[0][0]==iv[0][1]:k='point'
    else:k='interval'
    return {'kind':k,'intervals':iv}
