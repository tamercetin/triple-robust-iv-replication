#!/usr/bin/env python3
"""Deterministic preflight checks. No Monte Carlo samples or pilot outcomes."""
import json
import numpy as np
import run_experiment as study


def deterministic_counts():
    law = study.law()
    raw = np.zeros(256, dtype=np.int64)
    active = np.flatnonzero(law['observed'] > 0)
    raw[active] = 1+(7*np.arange(len(active))) % 19
    missing = raw[:64].reshape(16, 2, 2)
    selected = raw[64:].reshape(16, 3, 2, 2)
    return dict(full=missing+selected.sum(axis=1), sel=selected, missing=missing,
                n=int(raw.sum()), m=int(selected.sum()))


def direct_rows(data):
    full_v, full_h, selected_v, selected_h, selected_y = [], [], [], [], []
    for v, h, b in np.ndindex(data['full'].shape):
        full_v.extend([v]*int(data['full'][v, h, b]))
        full_h.extend([h]*int(data['full'][v, h, b]))
    for v, y, h, b in np.ndindex(data['sel'].shape):
        nn = int(data['sel'][v, y, h, b])
        selected_v.extend([v]*nn); selected_h.extend([h]*nn); selected_y.extend([y]*nn)
    fv, fh, sv, sh, sy = map(np.asarray, (full_v, full_h, selected_v, selected_h, selected_y))
    return fv, fh, sv, sh, sy


def run_preflight():
    p = study.law(); pop = study.population_limits(); mat = pop['mat']
    assert abs(p['full'].sum()-1) < 1e-12
    assert abs(p['selected'].sum()-.1) < 1e-12
    assert all(p['full'][v, y, h, 1-h] == 0 for v, y, h in np.ndindex(16, 3, 2))
    # The structural bridge conditions on A=(Z,Q), not on all V=(Z,Q,C,D).
    residual = study.Y[None, :, None, None]-.4*study.V[:, 3, None, None, None]-(study.V[:, 2]/3)[:, None, None, None]
    bridge_residuals = []
    for z in (-1, 1):
        for q in (-1, 1):
            mask = (study.V[:, 0] == z)&(study.V[:, 1] == q)
            bridge_residuals.append(float(np.sum(p['full'][mask]*residual[mask])/np.sum(p['full'][mask])))
    assert max(abs(x) for x in bridge_residuals) < 1e-12
    assert np.linalg.norm(mat['aw']@(pop['omega'].ravel()/np.sqrt(48))-mat['bw']) < 1e-10
    for method in study.METHODS:
        target = pop[method]
        assert np.linalg.norm(mat['ck']@target['alpha']) < 1e-10
        assert np.linalg.norm(mat['rt']@target['beta']-mat['my']@target['alpha']) < 1e-10
        assert mat['d']@target['alpha'] > 0
    # Count sufficient statistics versus explicit deterministic rows.
    counts = deterministic_counts(); fv, fh, sv, sh, sy = direct_rows(counts)
    ufull = np.sqrt(32)*np.eye(32)[2*fv+fh]
    usel = np.sqrt(32)*np.eye(32)[2*sv+sh]
    xis = np.sqrt(48)*np.eye(48)[3*sv+sy]
    aw, bw = study.historical.learn.weight_matrices(ufull, usel, xis)
    measured = study.matrices(counts)
    assert np.allclose(aw, measured['aw'], atol=1e-12)
    assert np.allclose(bw, measured['bw'], atol=1e-12)
    eta_sel = np.concatenate([study.PHI[sv], study.PHI[sv]*sh[:, None]], axis=1)
    direct_F, direct_ell = study.historical.learn.joint_matrices(
        study.PHI[fv], study.ZETA[fv], study.V[fv, 3], xis,
        study.PHI[sv], eta_sel, study.Y[sy])
    assert np.allclose(direct_F, measured['F'], atol=1e-12)
    assert np.allclose(direct_ell, measured['ell'], atol=1e-12)
    # All penalties/certificates and exact bias identities checked on population
    # moments, never on pilot Monte Carlo draws.
    max_identity = max_alt = max_gap_ratio = 0.
    for cell in study.cells():
        lam = study.regularization(cell)
        common = study.fit_common(study.population_data(), study.population_data(), lam)
        for method in study.METHODS:
            fitted = study.fit_direction(study.population_data(), common, lam, method)
            result = study.invert_fitted([fitted], [counts])
            diag = study.exact_diagnostics(fitted, result, cell, lam, method)
            max_identity = max(max_identity, diag['bias_identity_error'])
            max_alt = max(max_alt, diag['alternative_identity_error'])
            max_gap_ratio = max(max_gap_ratio, fitted['weight_gap']/study.numerical_tolerance(lam),
                                 fitted['head_gap']/study.numerical_tolerance(lam),
                                 fitted['direction_gap']/study.numerical_tolerance(lam))
            assert abs(diag['score_drift']) <= diag['bias_bound_weight_recovery']+1e-12
            assert abs(diag['score_drift']) <= diag['bias_bound_calibration_representer']+1e-12
    return dict(status='PASS', stochastic_draws=0, checks=[
        'population probability normalization and structural support',
        'conditional structural bridge given instrument variables',
        'attainable calibration within the declared box',
        'method-specific limiting conditional centering and exact recovery',
        'count-based matrices equal explicitly expanded deterministic-row matrices',
        'numerical certificates at every declared regularization value',
        'two exact signed bias decompositions and Cauchy-Schwarz bounds'],
        structural_bridge_residual_max=max(abs(x) for x in bridge_residuals),
        bias_identity_error_max=max_identity, alternative_identity_error_max=max_alt,
        certificate_to_tolerance_max=max_gap_ratio,
        distinct_cells=len(study.cells()), deterministic_sanity_counts=counts['n'])


if __name__ == '__main__':
    print(json.dumps(run_preflight(), indent=2))
