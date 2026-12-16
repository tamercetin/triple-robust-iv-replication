"""Finite-dictionary learners for TRIV-Rep MNAR Stage 2.

All arrays passed to a selected-row argument must contain observed outcomes only.
This module implements fitting and affine moment evaluation, not confidence sets.
Global positivity of a weight function additionally requires a compatible basis
(e.g. the scaled nonnegative partition basis used in verify_stage2.py).
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import lsq_linear


class GramGateError(ValueError):
    pass


def inverse_sqrt(gram, floor=1e-8):
    gram = (np.asarray(gram) + np.asarray(gram).T) / 2
    values, vectors = np.linalg.eigh(gram)
    if not np.all(np.isfinite(values)) or values.min() < floor:
        raise GramGateError(f"minimum Gram eigenvalue {values.min():.4g} < {floor}")
    return (vectors * values**(-.5)) @ vectors.T


def mean_outer(x, z):
    x, z = np.asarray(x), np.asarray(z)
    if len(x) == 0 or len(x) != len(z):
        raise ValueError("Nonempty aligned rows required")
    return x.T @ z / len(x)


def weight_matrices(u_full, u_selected, xi_selected, gram_floor=1e-8):
    whiten = inverse_sqrt(mean_outer(u_full, u_full), gram_floor)
    return whiten @ mean_outer(u_selected, xi_selected), whiten @ np.mean(u_full, axis=0)


@dataclass
class WeightFit:
    coefficients: np.ndarray
    objective: float
    objective_gap_certificate: float
    projected_residual: float
    success: bool


def fit_weights(matrix, target, ridge, lower, upper):
    """Solve a globally specified coefficient-box QP and certify its gap."""
    matrix, target = np.asarray(matrix), np.asarray(target)
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    p = matrix.shape[1]
    lower = np.broadcast_to(lower, (p,)).astype(float)
    upper = np.broadcast_to(upper, (p,)).astype(float)
    result = lsq_linear(np.vstack([matrix, np.sqrt(ridge)*np.eye(p)]),
                       np.r_[target, np.zeros(p)], bounds=(lower, upper),
                       tol=1e-12, max_iter=300, lsmr_tol=1e-12)
    w = result.x
    residual = matrix @ w - target
    gradient = 2*(matrix.T @ residual + ridge*w)
    linear_minimizer = np.where(gradient >= 0, lower, upper)
    gap = max(0., float(gradient @ (w-linear_minimizer)))
    return WeightFit(w, float(residual @ residual + ridge*(w @ w)), gap,
                     float(np.linalg.norm(residual)), bool(result.success))


def joint_matrices(phi_full, zeta_full, d_full, chi_selected,
                   phi_selected, eta_selected, y_selected, gram_floor=1e-8):
    wc = inverse_sqrt(mean_outer(zeta_full, zeta_full), gram_floor)
    wr = inverse_sqrt(mean_outer(chi_selected, chi_selected), gram_floor)
    ck = wc @ mean_outer(zeta_full, phi_full)
    rt = wr @ mean_outer(chi_selected, eta_selected)
    my = wr @ mean_outer(chi_selected, phi_selected*np.asarray(y_selected)[:, None])
    f = np.block([[ck, np.zeros((ck.shape[0], rt.shape[1]))], [-my, rt]])
    ell = np.r_[np.mean(phi_full*np.asarray(d_full)[:, None], axis=0),
                np.zeros(rt.shape[1])]
    return f, ell


@dataclass
class JointFit:
    coefficients: np.ndarray
    objective: float
    objective_gap_certificate: float
    normal_equation_residual: float


def fit_joint(matrix, relevance, ridge):
    """SVD least squares for the regularized projection; no explicit inverse."""
    matrix, relevance = np.asarray(matrix), np.asarray(relevance)
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    p = matrix.shape[1]
    theta = lstsq(np.vstack([matrix, np.sqrt(ridge)*np.eye(p)]),
                  np.r_[np.zeros(matrix.shape[0]), np.sqrt(ridge)*relevance],
                  lapack_driver='gelsd')[0]
    gradient = matrix.T @ (matrix @ theta) + ridge*(theta-relevance)
    objective = .5*np.linalg.norm(matrix @ theta)**2 + .5*ridge*(theta @ theta) - ridge*(relevance @ theta)
    # Strong convexity gives a computable upper bound on objective excess.
    gap = float((gradient @ gradient)/(2*ridge))
    return JointFit(theta, float(objective), gap, float(np.linalg.norm(gradient)))


def fit_heads(q, outcome_moment, treatment_moment, ridge):
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    q = np.asarray(q)
    augmented = np.vstack([q, np.sqrt(ridge)*np.eye(q.shape[1])])
    targets = np.column_stack([outcome_moment, treatment_moment])
    targets = np.vstack([targets, np.zeros((q.shape[1], 2))])
    coefficients = lstsq(augmented, targets, lapack_driver='gelsd')[0]
    return coefficients[:, 0], coefficients[:, 1]


def evaluate_affine(a, g, hy, hd, treatment, selected, y_selected, w_selected):
    """Return numerator/slope of the selected-mean evaluation moment.

    No Wald interval is returned. A missing/zero slope is an explicit status.
    """
    a, g, hy, hd, treatment = map(np.asarray, [a, g, hy, hd, treatment])
    selected = np.asarray(selected, dtype=bool)
    if not selected.any():
        return {'status': 'no_observed_outcomes', 'estimate': None}
    y_selected, w_selected = map(np.asarray, [y_selected, w_selected])
    if len(y_selected) != selected.sum() or len(w_selected) != selected.sum():
        raise ValueError("Outcome and weight arrays must contain selected rows only")
    numerator = float(np.mean(g-a*hy)+np.mean(w_selected*(a[selected]*y_selected-g[selected])))
    slope = float(np.mean(a*(treatment-hd)))
    return {'status': 'zero_slope' if slope == 0 else 'computed_not_inference',
            'numerator': numerator, 'slope': slope,
            'estimate': None if slope == 0 else numerator/slope,
            'full_rows': len(a), 'selected_rows': int(selected.sum()),
            'label_fraction': float(selected.mean())}
