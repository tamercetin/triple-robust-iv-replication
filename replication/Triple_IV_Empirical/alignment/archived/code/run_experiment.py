#!/usr/bin/env python3
"""Prespecified fixed-DGP MNAR growth study; matched observable-data estimators.

All fits, numerical checks, and confidence-set inversion use observed counts only.
Population quantities are used exclusively for simulation generation and diagnostics
computed after the feasible confidence set has been determined. No historical
``moment_values`` call is made: its true-parameter variance gate is not feasible.
"""
from __future__ import annotations
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import numpy as np
from scipy.linalg import null_space

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'legacy/stage6/code'))
sys.path.insert(0, str(ROOT / 'legacy/revision_step6'))
import mnar_study as historical
from count_normalized_inference import invert_fitted

SEED = 20261018062325
REPLICATIONS = 1000
DGP = dict(kappa=.3, gamma=.4, rho=.1, selection=.5, violation=0., compression=1.)
METHODS = ('joint', 'sequential')
PHI, ZETA, ETA = historical.PHI, historical.ZETA, historical.ETA[0]
V, Y = historical.V, historical.Y
TAU = historical.TAU


def cells():
    result = [dict(cell_id='B0', cell_index=0, allocation='shared_baseline',
                   ell=0, nW=20000, nJ=20000, nH=20000, nE=20000,
                   shared_baseline=True)]
    for allocation in ('balanced', 'training_rich'):
        for ell in range(1, 6):
            nE = 20000 * 4**ell
            nT = nE if allocation == 'balanced' else int(round(20000*(nE/20000)**1.25))
            result.append(dict(cell_id=('B' if allocation == 'balanced' else 'R')+str(ell),
                               cell_index=len(result), allocation=allocation, ell=ell,
                               nW=nT, nJ=nT, nH=nT, nE=nE, shared_baseline=False))
    return result


def regularization(cell):
    """Deterministic design-only tuning; no realized counts or population fit error."""
    nT = min(cell['nW'], cell['nJ'], cell['nH'])
    return .02 * np.sqrt(20000/nT * np.log(cell['nE'])/np.log(20000))


def numerical_tolerance(lam):
    return min(1e-6, .01*lam**2)


@lru_cache(None)
def law():
    return historical.population(**DGP)


def matrices(data, calibration_check=True):
    pf, ps, pV, pVY, ck, d = historical.components(data, 0)
    aw = bw = None
    if calibration_check:
        gu = 32*pf.ravel()
        if gu.min() < 1e-8:
            raise ValueError('calibration critic Gram gate')
        aw = np.zeros((32, 48))
        for v in range(16):
            for h in range(2):
                aw[2*v+h, 3*v:3*v+3] = np.sqrt(32*48)*ps[v, :, h]/np.sqrt(gu[2*v+h])
        bw = np.sqrt(32)*pf.ravel()/np.sqrt(gu)
    gr = 48*pVY.ravel()
    if gr.min() < 1e-8:
        raise ValueError('recovery critic Gram gate')
    en = np.concatenate([np.repeat(PHI[:, None, :], 2, axis=1),
                         PHI[:, None, :]*np.arange(2)[None, :, None]], axis=2)
    rt = np.einsum('vyh,vhk->vyk', ps, en).reshape(48, 8)*np.sqrt(48)/np.sqrt(gr)[:, None]
    my = (pVY[:, :, None]*Y[None, :, None]*PHI[:, None, :]).reshape(48, 4)*np.sqrt(48)/np.sqrt(gr)[:, None]
    F = np.block([[ck, np.zeros((2, 8))], [-my, rt]])
    return dict(pf=pf, ps=ps, pV=pV, pVY=pVY, ck=ck, d=d,
                aw=aw, bw=bw, rt=rt, my=my, F=F, ell=np.r_[d, np.zeros(8)])


def head_matrices(data, omega):
    pV = data['full'].sum(axis=(1, 2))/data['n']
    ps = data['sel'].sum(axis=(2, 3))/data['m']
    Q = PHI.T@(pV[:, None]*ZETA)
    yy = PHI.T@np.sum(ps*omega*Y[None, :], axis=1)
    dd = PHI.T@(pV*V[:, 3])
    return Q, np.column_stack([yy, dd])


def objective_certificate(A, x, b, lam, relevance=None):
    grad = A.T@(A@x-b) + lam*x
    if relevance is not None:
        grad = grad-lam*relevance
    return float(np.sum(grad**2)/(2*lam))


def fit_common(w, h, lam):
    """Identical weight and bridge-head fits shared by the two estimators."""
    if min(w['m'], h['m']) == 0:
        raise ValueError('empty required training-label block')
    omega, weight_gap = historical.weight_fit(w, 0, lam)
    hy, hd = historical.heads(h, omega, lam)
    Q, targets = head_matrices(h, omega)
    head_gap = objective_certificate(Q, np.column_stack([hy, hd]), targets, lam)
    tol = numerical_tolerance(lam)
    if weight_gap > tol:
        raise ValueError('prespecified weight objective certificate')
    if head_gap > tol:
        raise ValueError('prespecified head objective certificate')
    return dict(omega=omega, hy=ZETA@hy, hd=ZETA@hd,
                hy_coeff=hy, hd_coeff=hd, weight_gap=float(weight_gap), head_gap=head_gap)


def fit_direction(j, common, lam, method):
    if j['m'] == 0:
        raise ValueError('empty direction-training labels')
    alpha, beta, diag = historical.direction_fit(j, 0, lam, method)
    mat = matrices(j, calibration_check=False)
    if method == 'joint':
        theta = np.r_[alpha, beta]
        gap = objective_certificate(mat['F'], theta, np.zeros(mat['F'].shape[0]),
                                    lam, mat['ell'])
    else:
        agap = objective_certificate(mat['ck'], alpha, np.zeros(mat['ck'].shape[0]),
                                     lam, mat['d'])
        bgap = objective_certificate(mat['rt'], beta, mat['my']@alpha, lam)
        gap = agap+bgap
    if gap > numerical_tolerance(lam):
        raise ValueError('prespecified direction objective certificate')
    return dict(common, a=PHI@alpha, g=ETA@beta, alpha=alpha, beta=beta,
                direction_gap=gap, **diag)


def weighted_norm(x, weights):
    return float(np.sqrt(np.sum(weights*np.asarray(x)**2)))


def population_data():
    p = law()
    return dict(full=p['full'].sum(axis=1), sel=p['selected'], missing=p['missing'],
                n=1., m=p['rho'])


def projection_null(A, b):
    basis = null_space(A)
    return basis@(basis.T@b)


@lru_cache(None)
def population_limits():
    """Population limits for diagnostics only, not feasible fitting or tuning."""
    p = law()
    mat = matrices(population_data())
    wcoeff = np.linalg.pinv(mat['aw'])@mat['bw']
    omega = np.sqrt(48)*wcoeff.reshape(16, 3)
    if omega.min() < -1e-10 or omega.max() > 4+1e-10:
        raise AssertionError('population minimum-norm calibrator outside declared coefficient box')
    if np.linalg.norm(mat['aw']@wcoeff-mat['bw']) > 1e-10:
        raise AssertionError('population calibration not exactly attainable')
    joint = projection_null(mat['F'], mat['ell'])
    alpha = projection_null(mat['ck'], mat['d'])
    beta = np.linalg.pinv(mat['rt'])@mat['my']@alpha
    Q, heads = head_matrices(population_data(), omega)
    hc = np.linalg.pinv(Q)@heads
    return dict(mat=mat, omega=omega, physical_omega=p['omega'],
                joint=dict(alpha=joint[:4], beta=joint[4:]),
                sequential=dict(alpha=alpha, beta=beta),
                heads=hc)


@lru_cache(None)
def population_ridge(lam):
    """Exact same fixed-lambda criteria evaluated at the population moments."""
    mat = population_limits()['mat']
    omega, gap = historical.weight_fit(population_data(), 0, lam)
    Q, targets = head_matrices(population_data(), omega)
    hc = np.linalg.solve(Q.T@Q+lam*np.eye(2), Q.T@targets)
    joint = np.linalg.solve(mat['F'].T@mat['F']+lam*np.eye(12), lam*mat['ell'])
    alpha = np.linalg.solve(mat['ck'].T@mat['ck']+lam*np.eye(4), lam*mat['d'])
    beta = np.linalg.solve(mat['rt'].T@mat['rt']+lam*np.eye(8), mat['rt'].T@mat['my']@alpha)
    return dict(omega=omega, weight_gap=gap, heads=hc,
                joint=dict(alpha=joint[:4], beta=joint[4:]),
                sequential=dict(alpha=alpha, beta=beta))


def exact_diagnostics(fit, result, cell, lam, method):
    """Truth-based diagnostics called only after feasible inversion has completed."""
    p = law(); pV = p['full'].sum(axis=(1, 2, 3)); p1 = p['selected']/p['rho']
    p1VY = p1.sum(axis=(2, 3)); nu = p['full'].sum(axis=1)
    a, g, omega = fit['a'], fit['g'], fit['omega']
    h = fit['hy']-TAU*fit['hd']; h0 = (.2/.6)*V[:, 2]
    TG = np.sum(p1*g[:, None, :, :], axis=(2, 3))/p1VY
    residual = a[:, None]*Y[None, :]-TG
    cal = np.sum(p1*omega[:, :, None, None], axis=1)/np.where(nu > 0, nu, 1.)-1
    # With compression=1 some (H,B) pairs are structurally impossible.
    cal = np.where(nu > 0, cal, 0.)
    cond = np.zeros(16)
    for c in (-1, 1):
        mask = V[:, 2] == c
        cond[mask] = pV[mask]@a[mask]/pV[mask].sum()
    hchannel = np.arange(2)[None, :, None]
    exact_g = (hchannel-.5)*a[:, None, None]/(DGP['gamma']*(1+.2*V[:, 0]*V[:, 1]))[:, None, None]
    exact_g = np.broadcast_to(exact_g, (16, 2, 2))
    f, v, u, s = historical.arrays(fit)
    prob = p['observed']; pc = prob@u/p['rho']
    popL = prob@f+pc; popJ = prob@v
    drift = popL-TAU*popJ
    chi = f-TAU*v-prob@(f-TAU*v)+s/p['rho']*(u-pc)
    variance = float(prob@(chi*chi))
    structural = float(pV@(a*(h0-h)))
    observation = float(np.sum(p1VY*(omega-p['omega'])*residual))
    alternative = float(np.sum(nu*cal*(exact_g-g)))
    scale = max(1., abs(drift), abs(structural), abs(observation), abs(alternative))
    if max(abs(drift-structural-observation), abs(observation-alternative)) > 1e-10*scale:
        raise AssertionError('exact population bias identity failed')
    vhat = float(np.array([1., -TAU])@result['covariance']@np.array([1., -TAU]))
    rK = weighted_norm(cond, pV); eH = weighted_norm(h-h0, pV)
    rT = weighted_norm(residual, p1VY); rW = weighted_norm(cal, nu)
    wg = weighted_norm(omega-p['omega'], p1VY)
    gn = weighted_norm(exact_g-g, nu); anorm = weighted_norm(a, pV)
    limit = population_limits(); ridge = population_ridge(float(lam))
    out = dict(population_L=float(popL), population_J=float(popJ),
               score_drift=float(drift), population_variance=variance,
               estimated_variance_true=vhat,
               variance_ratio=vhat/variance if variance > 0 else np.nan,
               standardized_population_bias=np.sqrt(cell['nE'])*drift/np.sqrt(variance) if variance > 0 else np.nan,
               standardized_score=np.sqrt(cell['nE'])*(result['L']-TAU*result['J'])/np.sqrt(vhat) if vhat > 0 else np.nan,
               standardized_centered_score=np.sqrt(cell['nE'])*(result['L']-TAU*result['J']-drift)/np.sqrt(variance) if variance > 0 else np.nan,
               rK=rK, eH=eH, rT=rT, rW=rW,
               physical_weight_error=wg,
               minimum_norm_weight_error=weighted_norm(omega-limit['omega'], p1VY),
               minimum_norm_weight_coefficient_error=float(np.linalg.norm(omega-limit['omega'])/np.sqrt(48)),
               regularized_weight_error=weighted_norm(omega-ridge['omega'], p1VY),
               exact_representer_error=gn, instrument_norm=anorm,
               structural_bias=structural, observation_bias=observation,
               alternative_observation_bias=alternative,
               bias_identity_error=abs(drift-structural-observation),
               alternative_identity_error=abs(observation-alternative),
               bias_bound_weight_recovery=rK*eH+wg*rT,
               bias_bound_calibration_representer=rK*eH+rW*gn,
               normalized_conditional_residual=rK/anorm if anorm > 0 else np.nan,
               normalized_recovery_residual=rT/anorm if anorm > 0 else np.nan)
    for target_name, obj in [('limit', limit[method]), ('regularized', ridge[method])]:
        ta = PHI@obj['alpha']; tg = ETA@obj['beta']
        out['instrument_error_'+target_name] = weighted_norm(a-ta, pV)
        out['representer_error_'+target_name] = weighted_norm(g-tg, nu)
        tn = weighted_norm(ta, pV)
        out['relative_instrument_error_'+target_name] = weighted_norm(a-ta, pV)/tn if tn > 0 else np.nan
        out['normalized_instrument_error_'+target_name] = weighted_norm(a/anorm-ta/tn, pV) if min(anorm, tn) > 0 else np.nan
    out['head_coefficient_error_limit'] = float(np.linalg.norm(np.column_stack([fit['hy_coeff'], fit['hd_coeff']])-limit['heads']))
    out['head_coefficient_error_regularized'] = float(np.linalg.norm(np.column_stack([fit['hy_coeff'], fit['hd_coeff']])-ridge['heads']))
    return out


def set_diagnostics(intervals):
    if not intervals:
        geometry, diameter, width = 'empty', 0., 0.
    elif len(intervals) > 1:
        geometry = 'disconnected'
        diameter = intervals[-1][1]-intervals[0][0]
        width = sum(b-a for a, b in intervals)
    elif intervals[0] == (-np.inf, np.inf):
        geometry, diameter, width = 'whole_line', np.inf, np.inf
    elif not np.all(np.isfinite(intervals[0])):
        geometry, diameter, width = 'half_line', np.inf, np.inf
    elif intervals[0][0] == intervals[0][1]:
        geometry, diameter, width = 'singleton', 0., 0.
    else:
        geometry = 'interval'; diameter = width = intervals[0][1]-intervals[0][0]
    unbounded = any(not np.isfinite(a) or not np.isfinite(b) for a, b in intervals)
    return dict(cover=int(historical.weak.contains(intervals, TAU)),
                reject_08=int(not historical.weak.contains(intervals, .8)),
                geometry=geometry, empty=int(not intervals), unbounded=int(unbounded),
                whole_line=int(geometry == 'whole_line'), diameter=float(diameter),
                set_length=float(width), finite_width=float(width) if intervals and not unbounded else np.nan,
                finite_diameter=float(diameter) if intervals and not unbounded else np.nan,
                set_json=json.dumps(intervals))


def one_rep(cell, rep, entropy=SEED):
    data = [historical.draw(cell[name], 1, law(),
                np.random.default_rng(np.random.SeedSequence([entropy, cell['cell_index'], rep, b])))[0]
            for b, name in enumerate(('nW', 'nJ', 'nH', 'nE'))]
    w, j, h, e = data; lam = regularization(cell)
    commonrow = dict(cell, rep=rep, seed=entropy, lambda_value=lam,
                     numerical_tolerance=numerical_tolerance(lam),
                     records_total=sum(cell[k] for k in ('nW', 'nJ', 'nH', 'nE')),
                     labels_weight=w['m'], labels_joint=j['m'], labels_heads=h['m'], labels_evaluation=e['m'],
                     labels_total=sum(x['m'] for x in data))
    commonfit, common_error = None, None
    try:
        commonfit = fit_common(w, h, lam)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
        common_error = str(exc)
    rows = []
    for method in METHODS:
        row = dict(commonrow, method=method)
        try:
            if common_error is not None:
                raise ValueError(common_error)
            fit = fit_direction(j, commonfit, lam, method)
            # Observable-only decision is final before any truth-based diagnostic.
            result = invert_fitted([fit], [e])
            row.update(set_diagnostics(result['confidence_set']))
            row.update(failed=0, reason='', L=result['L'], J=result['J'],
                       root=result['L']/result['J'] if result['J'] != 0 else np.nan,
                       weight_gap=fit['weight_gap'], head_gap=fit['head_gap'], direction_gap=fit['direction_gap'],
                       covariance_trace=float(np.trace(result['covariance'])),
                       covariance_min_eigenvalue=float(np.linalg.eigvalsh(result['covariance']).min()),
                       empirical_conditional_residual=fit['causal_emp_residual'],
                       empirical_recovery_residual=fit['recovery_emp_residual'])
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            row.update(set_diagnostics([(-np.inf, np.inf)]))
            row.update(failed=1, reason=str(exc))
        else:
            # Failure of a diagnostic assertion is a programming/model error,
            # never converted to a statistical fallback or silently omitted.
            row.update(exact_diagnostics(fit, result, cell, lam, method))
        rows.append(row)
    return rows


def jsonable(value):
    if isinstance(value, dict): return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    return value


def population_report():
    lim = population_limits(); mat = lim['mat']; p = law()
    out = dict(dgp=DGP, tau=TAU, method_targets={},
               calibration_rank=int(np.linalg.matrix_rank(mat['aw'])),
               joint_rank=int(np.linalg.matrix_rank(mat['F'])),
               recovery_rank=int(np.linalg.matrix_rank(mat['rt'])),
               omega_minimum_norm=lim['omega'], omega_physical=p['omega'],
               minimum_norm_weight_range=[float(lim['omega'].min()), float(lim['omega'].max())],
               calibration_residual=float(np.linalg.norm(mat['aw']@(lim['omega'].ravel()/np.sqrt(48))-mat['bw'])),
               head_coefficients=lim['heads'],
               interpretation='Population arrays are diagnostics only; estimators and gates use observed counts.')
    for method in METHODS:
        target = lim[method]; a = PHI@target['alpha']
        out['method_targets'][method] = dict(target,
            conditional_residual=float(np.linalg.norm(mat['ck']@target['alpha'])),
            recovery_residual=float(np.linalg.norm(mat['rt']@target['beta']-mat['my']@target['alpha'])),
            raw_relevance=float(mat['d']@target['alpha']),
            instrument_norm=weighted_norm(a, mat['pV']))
    out['cells'] = [{**c, 'lambda':float(regularization(c)),
                     'certificate_tolerance':float(numerical_tolerance(regularization(c))),
                     'population_ridge_targets':jsonable(population_ridge(float(regularization(c))))}
                    for c in cells()]
    return jsonable(out)


def worker(job):
    cell, start, stop, entropy, directory = job
    started = time.time(); rows = []
    for rep in range(start, stop): rows.extend(one_rep(cell, rep, entropy))
    fields = sorted(set().union(*(row.keys() for row in rows)))
    destination = Path(directory)/f"{cell['cell_id']}_{start:04d}_{stop:04d}.csv.gz"
    temp = destination.with_suffix('.tmp')
    with gzip.open(temp, 'wt', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    temp.replace(destination)
    return dict(cell=cell['cell_id'], start=start, stop=stop, rows=len(rows), seconds=time.time()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Execute the frozen Monte Carlo design.')
    parser.add_argument('--preflight', action='store_true', help='Run deterministic identity/matrix checks only; no random sampling.')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=20)
    parser.add_argument('--reps', type=int, default=REPLICATIONS)
    parser.add_argument('--cells', default='')
    parser.add_argument('--out', type=Path, default=ROOT/'results/confirmatory')
    parser.add_argument('--diagnostic', action='store_true', help='Separately named nonconfirmatory run; never overwrite confirmatory records.')
    args = parser.parse_args()
    if args.preflight:
        from preflight import run_preflight
        print(json.dumps(run_preflight(), indent=2))
        if not args.run: return
    if not args.run: parser.error('Use --preflight for deterministic checks or --run for Monte Carlo execution')
    if args.workers < 1 or args.batch_size < 1 or args.reps < 1: parser.error('positive workers, batch size, and replications required')
    if not args.diagnostic and args.reps != REPLICATIONS: parser.error('confirmatory design requires exactly 1000 replications per selected cell')
    if args.diagnostic and args.out == ROOT/'results/confirmatory': args.out = ROOT/'results/diagnostic'
    chosen = cells()
    if args.cells:
        names = args.cells.split(',')
        if set(names)-{c['cell_id'] for c in chosen}: parser.error('unknown cell')
        chosen = [c for c in chosen if c['cell_id'] in names]
    args.out.mkdir(parents=True, exist_ok=True)
    codehash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    protocol = dict(seed=SEED, replications=args.reps, cells=chosen, dgp=DGP, tau=TAU,
                    methods=METHODS, diagnostic=args.diagnostic, code_sha256=codehash,
                    baseline='B0 is shared by balanced and training_rich; do not count it twice.',
                    tuning='.02*sqrt(20000/min(nW,nJ,nH)*log(nE)/log(20000))',
                    numerical_tolerance='min(1e-6,.01*lambda**2)')
    manifest = args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != jsonable(protocol):
        raise RuntimeError('Existing output has a different protocol/code hash; use a fresh directory')
    manifest.write_text(json.dumps(protocol, indent=2))
    (args.out/'population_diagnostics.json').write_text(json.dumps(population_report(), indent=2))
    jobs = [(c, start, min(start+args.batch_size, args.reps), SEED, str(args.out))
            for c in chosen for start in range(0, args.reps, args.batch_size)
            if not (args.out/f"{c['cell_id']}_{start:04d}_{min(start+args.batch_size,args.reps):04d}.csv.gz").exists()]
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for completed, future in enumerate(as_completed([executor.submit(worker, job) for job in jobs]), 1):
            print(json.dumps({**future.result(), 'batches_done':completed, 'batches_total':len(jobs),
                              'elapsed':time.time()-started}), flush=True)
    (args.out/'execution.json').write_text(json.dumps(dict(complete=True, elapsed=time.time()-started,
        workers=args.workers, code_sha256=codehash, replications=args.reps, cell_ids=[c['cell_id'] for c in chosen]), indent=2))


if __name__ == '__main__':
    main()
