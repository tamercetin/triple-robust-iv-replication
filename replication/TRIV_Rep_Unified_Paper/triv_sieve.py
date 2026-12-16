"""Archive-recovery compatibility interface (edition 2.1).
The original triv_sieve.py was in the truncated ZIP tail. This file restores
quadratic_set for the retained mc/ and nonlinear/ pipelines and score_coefficients
for the original advertising mask-inference check. It does not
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


def score_coefficients(a, d, s, y_obs, q, p, hy, hd):
    """Row-level intercept and treatment slope for the augmented IV moment."""
    intercept = a * (q - hy)
    observed = s == 1
    intercept[observed] += a[observed] * (y_obs[observed] - q[observed]) / p[observed]
    return intercept, a * (d - hd)
