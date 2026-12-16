"""Independent finite-law, regularized-score and Monte Carlo checks.

Derive the population roots analytically. Re-solve the penalty by eliminating
the instrument coefficients. Recover the training contribution by perturbing
case weights, without implementing the replication code's adjoint formula.
"""
import csv
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1] / 'empirical_archive/heterogeneity'
read = lambda name: list(csv.DictReader((root / name).open()))
reps = read('replications.csv')
summaries = read('summary.csv')
targets = read('population_targets.csv')
M, n = 160000, 40000

# Condition on U and integrate out the treatment, independent outcome error
# and known observation probability. The two sufficient normalized weights.
j = [F(91, 500), F(9559, 200000)]
j_uc = [F(3, 5) * F(1, 35), F(3, 5) * F(637, 5000)]
labels = ['linear', 'interaction']
for row in targets:
    i = labels.index(row['dictionary'])
    eta = F(row['eta'])
    expected = F(2, 5) + eta * j_uc[i] / j[i]
    assert abs(float(expected) - float(row['root'])) < 2e-15
    for sign, col in [(-1, 'weight_minus'), (1, 'weight_plus')]:
        assert abs(float((1 + sign * j_uc[i] / j[i]) / 2) - float(row[col])) < 2e-15

cells = list(product([-1., 1.], [-1., 1.], [-1., 1.], [-1., 1.], [-1., 1.], [-1., 1.], [0., 1.]))
ut, zt, qt, ct, dt, et, st = np.array(cells).T
p_record = .25 * (1 + .3 * ct)
md = .3 * ut + .4 * zt + .1 * (zt * qt - .21)
p = (1 + .3 * zt * ut) * (1 + .7 * qt * ut) * (1 + .6 * ct * ut) * (1 + dt * md) / 64
p *= np.where(st == 1, p_record, 1 - p_record)
assert abs(p.sum() - 1) < 1e-14
t = (dt + 1) / 2
trainpts = np.asarray(list(product([-1., 1.], [-1., 1.], [-1., 1.], [0., 1.])))
z, q, c, t_train = trainpts.T
p_train = np.array([p[(zt == zs) & (qt == qs) & (ct == cs) & (t == ts)].sum() for zs, qs, cs, ts in trainpts])
test_dict = np.array([np.ones(16), c]).T
Y = .2 * (ut + et)[:, None] + t[:, None] * (.4 + ct[:, None] * np.array([0, .1, .2]))
ipw = Y * (st / p_record)[:, None]

def solve(weights, b):
    # Partial the first KKT equation into the centering equation.
    gram = b.T @ np.diag(weights) @ b
    G = b.T @ np.diag(weights) @ test_dict
    gram_test = test_dict.T @ np.diag(weights) @ test_dict
    v = np.linalg.solve(gram, b.T @ (weights * t_train))
    D = np.linalg.solve(gram, G)
    gamma = np.linalg.solve(G.T @ D + gram_test / M, G.T @ v)
    return v - D @ gamma

ran = np.random.Generator(np.random.PCG64(2026112107))
est_error = 0.
checked = 0
for rep in range(1, 2001):
    train_weights, eval_weights = ran.multinomial(M, p_train) / M, ran.multinomial(n, p) / n
    if rep not in {1, 11, 100, 517, 1577, 2000}: continue
    for i, label in enumerate(labels):
        b = np.array([np.ones(16), q, z if i == 0 else z*q]).T
        b_e = np.array([np.ones_like(zt), qt, zt if i == 0 else zt*qt]).T
        theta = solve(train_weights, b)
        fitted_a = b_e @ theta
        denom = eval_weights @ (t * fitted_a)
        est = (eval_weights * fitted_a) @ ipw / denom
        finite_a = b_e @ solve(p_train, b)
        penroot = (p * finite_a) @ ipw / (p @ (t * finite_a))
        saved_penroot = [float(row['finite_penalty_root']) for row in targets if row['dictionary'] == label]
        assert np.max(abs(penroot - saved_penroot)) < 1e-12
        dtheta = []
        for point in np.eye(16):
            pert = .00001 * (point - train_weights)
            dtheta.append((solve(train_weights + pert, b) - solve(train_weights - pert, b)) / .00002)
        dtheta = np.array(dtheta)
        for k, eta in enumerate([0., .1, .2]):
            saved = next(r for r in reps if int(r['rep']) == rep and r['dictionary'] == label and float(r['eta']) == eta)
            est_error = max(est_error, abs(est[k] - float(saved['estimate'])))
            assert abs(est[k] - float(saved['estimate'])) < 1e-10
            for cand, flag in [(.4 + float(j_uc[i] / j[i]) * eta, 'contains_root'), (.4, 'contains_ate')]:
                residual = ipw[:, k] - cand*t
                psi = fitted_a * residual
                m = eval_weights @ psi
                train_if = dtheta @ (b_e.T @ (eval_weights * residual))
                sd = np.sqrt(train_weights @ ((train_if - train_weights @ train_if)**2) / (M - 1)
                             + eval_weights @ ((psi - m)**2) / (n - 1))
                assert int(abs(m) <= 1.95996398454 * sd) == int(saved[flag])
                checked += 1

for row in summaries:
    selected = [r for r in reps if (r['dictionary'], r['eta']) == (row['dictionary'], row['eta'])]
    assert len(selected) == 2000 and len(set(r['rep'] for r in selected)) == 2000
    vals = np.array([float(r['estimate']) for r in selected])
    assert max(abs(np.quantile(vals, [.25,.5,.75]) - np.array([float(row[c]) for c in ('q25','median','q75')]))) < 1e-13
    indicators = {}
    for col, target, mcse in [('contains_root','root_coverage','root_mcse'), ('contains_ate','ate_inclusion','ate_mcse')]:
        v = np.array([int(r[col]) for r in selected]); indicators[col] = v
        assert abs(v.mean() - float(row[target])) < 1e-13
        assert abs(v.std()/np.sqrt(2000) - float(row[mcse])) < 1e-13
    assert abs((indicators['contains_root']-indicators['contains_ate']).std(ddof=1)/np.sqrt(2000) - float(row['root_minus_ate_mcse'])) < 1e-13
    for col in ('fit_failure','zero_slope','root_check_failure','ate_check_failure'):
        assert all(int(r[col]) == 0 for r in selected)
print('Exact roots and signed weights agree in all six cells. Finite-penalty roots agree.')
print('All six numerical summaries and binomial/paired MCSEs agree across 12,000 records.')
print(f'Six independently reconstructed seed draws, 36 fitted ratios, {checked} candidate-inclusion flags; maximum ratio discrepancy {est_error:.3g}.')
