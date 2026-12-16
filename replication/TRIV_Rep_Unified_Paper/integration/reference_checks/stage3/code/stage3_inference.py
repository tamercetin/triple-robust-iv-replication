"""Stage 3 inference and finite-dimensional canonical-gradient calculations.

No simulation-performance claims. All population matrices must be supplied or
estimated under the model and rate conditions in the accompanying manuscript.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import null_space
from scipy.stats import norm


@dataclass
class InferenceResult:
    estimate: float
    slope: float
    score_variance: float
    standard_error: float
    interval: tuple
    rho: float
    count_correction: float
    influence_numerator: np.ndarray


def evaluate(a, g, omega, h_y, h_d, d, s, y, alpha=0.05):
    """Actual normalized Stage 2 ratio, corrected variance, pointwise Wald CI.

    y and omega may be NaN on unselected rows: they are never read there.
    Does not certify identification, weak-IV coverage, or nuisance-rate gates.
    """
    a, g, omega, h_y, h_d, d, y = [np.asarray(x, float) for x in
                                  (a, g, omega, h_y, h_d, d, y)]
    raw_s = np.asarray(s)
    if not np.isin(raw_s, [0, 1]).all():
        raise ValueError('selection indicators must be 0 or 1')
    s = raw_s.astype(bool)
    n = len(s)
    if n == 0 or not s.any():
        raise ValueError('evaluation requires at least one selected outcome')
    if not all(x.shape == (n,) for x in (a, g, omega, h_y, h_d, d, y)):
        raise ValueError('all inputs must be row vectors of the same size')
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    if not all(np.isfinite(x).all() for x in (a, g, h_y, h_d, d)):
        raise ValueError('fully observed score inputs must be finite')
    if not np.isfinite(y[s]).all() or not np.isfinite(omega[s]).all():
        raise ValueError('selected outcome and weight inputs must be finite')
    rho = float(s.mean())
    slope = float(np.mean(a*(d-h_d)))
    if slope == 0:
        raise ValueError('zero sample score slope; ratio is undefined')
    u_selected = omega[s]*(a[s]*y[s]-g[s])
    c = float(u_selected.mean())
    estimate = float((np.mean(g-a*h_y)+c)/slope)
    f = g-a*(h_y+estimate*(d-h_d))
    chi = f-f.mean()
    chi[s] += (u_selected-c)/rho
    variance = float(np.mean(chi**2))
    se = float(np.sqrt(variance/n)/abs(slope))
    z = norm.ppf(1-alpha/2)
    return InferenceResult(estimate, slope, variance, se,
                           (estimate-z*se, estimate+z*se), rho, c, chi)


def spectral_kernel(f, threshold):
    """Right singular subspace below a declared statistical rank threshold."""
    f = np.asarray(f, float)
    if threshold < 0:
        raise ValueError('threshold must be nonnegative')
    _, values, vt = np.linalg.svd(f, full_matrices=True)
    padded = np.r_[values, np.zeros(f.shape[1]-len(values))]
    return vt[padded <= threshold].T


def optimal_direction(f, ell, h, threshold=1e-10):
    """Constrained variance minimum: minimize x'Hx over the selected kernel, ell'x=1.

    With estimated F, threshold is a statistical tuning parameter: it must
    dominate its estimation error and separate the nonzero population spectrum.
    """
    f, ell, h = np.asarray(f, float), np.asarray(ell, float), np.asarray(h, float)
    z = spectral_kernel(f, threshold)
    if z.shape[1] == 0:
        raise ValueError('no direction in the selected kernel')
    hz = z.T@h@z
    hz = (hz+hz.T)/2
    if np.linalg.eigvalsh(hz).min() <= 0:
        raise ValueError('variance metric is not positive on the selected kernel')
    dz = z.T@ell
    solution = np.linalg.solve(hz, dz)
    information = float(dz@solution)
    if information <= 1e-14:
        raise ValueError('no normalized identifying direction in this subspace')
    x = z@solution/information
    return {'coefficients': x, 'bound': 1/information, 'basis': z,
            'constraint_residual': float(np.linalg.norm(f@x)),
            'normalization': float(ell@x)}


def canonical_gradient(probabilities, probability_jacobian, target_derivative,
                       constraint_jacobian=None, rtol=1e-10):
    """Canonical gradient for an explicit smooth observed-cell model.

    Inputs before constraint projection refer to common parameter coordinates.
    Rank, positivity, normalization and derivative compatibility are checked.
    Constant-rank local image and model correctness are mathematical assumptions,
    not certified by these pointwise numerical checks.
    """
    p = np.asarray(probabilities, float)
    j = np.asarray(probability_jacobian, float)
    c = np.asarray(target_derivative, float)
    if not (np.all(p > 0) and np.isclose(p.sum(), 1)):
        raise ValueError('strictly positive normalized cell probabilities required')
    if j.shape != (len(p), len(c)):
        raise ValueError('Jacobian and target derivative dimensions disagree')
    if np.linalg.norm(j.sum(axis=0)) > 1e-7:
        raise ValueError('probability derivatives must sum to zero')
    if constraint_jacobian is not None:
        n = null_space(np.asarray(constraint_jacobian, float), rcond=rtol)
        j, c = j@n, n.T@c
    else:
        n = np.eye(len(c))
    information = j.T@(j/p[:, None])
    information = (information+information.T)/2
    eig, vec = np.linalg.eigh(information)
    active = eig > rtol*max(float(eig.max()), 1e-30)
    null_component = vec[:, ~active].T@c
    if np.linalg.norm(null_component) > 1e-7*max(1., np.linalg.norm(c)):
        raise ValueError('target derivative is not identified on the tangent kernel')
    pinv = (vec[:, active]/eig[active])@vec[:, active].T
    gradient = (j@pinv@c)/p
    projection = (j/p[:, None])@pinv@j.T
    return {'gradient': gradient, 'bound': float(c@pinv@c),
            'information': information, 'information_pinv': pinv,
            'probability_jacobian': j, 'target_derivative': c,
            'tangent_basis': n, 'projection': projection,
            'rank': int(active.sum()),
            'derivative_residual': float(np.linalg.norm(j.T@gradient-c))}
