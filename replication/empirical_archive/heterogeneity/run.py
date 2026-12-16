"""Matched finite-support treatment heterogeneity sensitivity experiment."""
import csv
import itertools
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

OUT = Path(__file__).resolve().parent
M, N, R = 160000, 40000, 2000
ETAS = (0.0, 0.1, 0.2)
SEED = 2026112107
Z95 = NormalDist().inv_cdf(.975)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def population():
    # Hidden U and independent outcome noise are used exclusively to generate
    # the joint law and the synthetic outcomes. The fitting functions never see them.
    u, z, q, c, d, e, s = np.array(list(itertools.product(
        (-1., 1.), (-1., 1.), (-1., 1.), (-1., 1.), (-1., 1.),
        (-1., 1.), (0., 1.)))).T
    treatment = .5 * (1 + d)
    dmean = .3*u + .5*(.8*z + .2*(z*q - .21))
    p = .25*(1 + .3*c)
    prob = (.25 * (1+.3*z*u)/2 * (1+.7*q*u)/2 * (1+.6*c*u)/2
            * (1+d*dmean)/2 * np.where(s==1, p, 1-p))
    assert abs(prob.sum() - 1.) < 1e-12 and np.min(prob) > 0
    train_values, inv = np.unique(
        np.stack((z, q, c, treatment), axis=1), axis=0, return_inverse=True)
    train_prob = np.bincount(inv, weights=prob)
    outcomes = np.stack([.2*u+.2*e+(.4+eta*c)*treatment for eta in ETAS], axis=1)
    observed_ipw = np.where(s[:, None]==1, outcomes / p[:, None], 0.)
    return prob, train_prob, train_values, np.column_stack((z,q,c,treatment)), observed_ipw


def features(values, label):
    z, q, c, t = values.T
    instrument = z if label == "linear" else z*q
    return (np.column_stack((np.ones(len(z)), q, instrument)),
            np.column_stack((np.ones(len(z)), c)), t)


def training_system(p, features, penalty):
    b, c, t = features
    bgram = b.T @ (p[:, None] * b)
    cross = b.T @ (p[:, None] * c)
    cgram = c.T @ (p[:, None] * c)
    matrix = np.block([[bgram, cross], [cross.T, -penalty*cgram]])
    sol = np.linalg.solve(matrix, np.r_[b.T @ (p*t), np.zeros(c.shape[1])])
    theta, critic = sol[:b.shape[1]], sol[b.shape[1]:]
    scores = np.column_stack((b*(t-b@theta-c@critic)[:, None],
                              c*(penalty*(c@critic)-b@theta)[:, None]))
    return theta, matrix, scores


def target_rows(label, prob, train_prob, train, eval_values, ipw):
    b, _, t = features(eval_values, label)
    z,q,c,_ = eval_values.T
    a = z - (3./7.)*q if label == "linear" else z*q-.21
    j = np.sum(prob*a*t)
    assert abs(np.sum(prob*a)) < 1e-12 and abs(np.sum(prob*a*c)) < 1e-12
    weights = {g: np.sum(prob*a*t*(c==g))/j for g in [-1.,1.]}
    theta0, _, _ = training_system(train_prob, train, 0.)
    a0 = b @ theta0
    theta_m, _, _ = training_system(train_prob, train, 1./M)
    am = b @ theta_m
    assert np.max(np.abs(a0 - a*np.sum(prob*a*a0)/np.sum(prob*a*a))) < 1e-12
    targets = []
    for k, eta in enumerate(ETAS):
        root = np.sum(prob*a*ipw[:, k])/j
        assert abs(root-(.4 + eta*(weights[1.]-weights[-1.]))) < 1e-12
        targets.append(dict(dictionary=label, eta=eta, ate=.4, effect_minus=.4-eta,
                            effect_plus=.4+eta, slope_normalization=j,
                            score_projection_slope=np.sum(prob*a0*t),
                            weight_minus=weights[-1.], weight_plus=weights[1.],
                            root=root, finite_penalty_root=np.sum(prob*am*ipw[:,k])/np.sum(prob*am*t)))
    return targets


def sample_variance(cell_prob, columns, size):
    centered = columns - np.sum(cell_prob[:, None]*columns, axis=0)
    return np.sum(cell_prob[:, None]*centered**2, axis=0)*size/(size-1)


def fit_pair(ptrain, peval, train, eval_features, ipw, targets):
    b, _, t = eval_features
    theta, system, scores = training_system(ptrain, train, 1./M)
    a = b @ theta
    # Evaluate each simulated law twice, at its fixed IV root and at its ATE.
    candidate = np.r_[targets, np.full(len(ETAS), .4)]
    residual = np.tile(ipw, (1, 2)) - t[:, None]*candidate
    values = a[:, None]*residual
    gradient = b.T @ (peval[:, None]*residual)
    full_gradient = np.vstack((gradient, np.zeros((system.shape[0]-b.shape[1], len(candidate)))))
    influence = scores @ np.linalg.solve(system.T, full_gradient)
    var = (sample_variance(ptrain, influence, M)/M
           + sample_variance(peval, values, N)/N)
    moment = peval @ values
    valid = (var > 0) & np.isfinite(var) & np.isfinite(moment)
    accepted = np.ones(len(candidate), dtype=bool)
    accepted[valid] = np.abs(moment[valid]) <= Z95*np.sqrt(var[valid])
    slope = peval @ (a*t)
    roots = ((peval*a) @ ipw)/slope if slope != 0 else np.full(len(ETAS), np.nan)
    return roots, slope, accepted, valid


def main():
    prob, train_prob, train_values, eval_values, ipw = population()
    labels = ["linear", "interaction"]
    train = {lab: features(train_values, lab) for lab in labels}
    eval_features = {lab: features(eval_values, lab) for lab in labels}
    all_targets = {lab: target_rows(lab, prob, train_prob, train[lab], eval_values, ipw) for lab in labels}
    write_csv("population_targets.csv", [row for lab in labels for row in all_targets[lab]])
    rng = np.random.Generator(np.random.PCG64(SEED))
    rep_rows = []
    for rep in range(1, R+1):
        ptrain = rng.multinomial(M, train_prob)/M
        peval = rng.multinomial(N, prob)/N
        for lab in labels:
            ts = np.array([r["root"] for r in all_targets[lab]])
            try:
                roots, slope, accepted, valid = fit_pair(ptrain, peval, train[lab], eval_features[lab], ipw, ts)
                fit_failure = False
            except np.linalg.LinAlgError:
                roots = np.full(len(ETAS), np.nan)
                slope = np.nan
                valid = np.zeros(2*len(ETAS), bool)
                accepted = ~valid
                fit_failure = True
            for k, eta in enumerate(ETAS):
                rep_rows.append(dict(rep=rep, dictionary=lab, eta=eta, estimate=roots[k],
                    slope=slope, fit_failure=int(fit_failure), zero_slope=int(slope==0.),
                    root_check_failure=int(not valid[k]), ate_check_failure=int(not valid[len(ETAS)+k]),
                    contains_root=int(accepted[k]), contains_ate=int(accepted[len(ETAS)+k])))
    write_csv("replications.csv", rep_rows)
    summary = []
    for label in labels:
        for k, eta in enumerate(ETAS):
            rows = [r for r in rep_rows if r["dictionary"]==label and r["eta"]==eta]
            estimates = np.array([r["estimate"] for r in rows])
            finite = np.isfinite(estimates)
            cr = np.array([r["contains_root"] for r in rows])
            ca = np.array([r["contains_ate"] for r in rows])
            q1,median,q3 = np.quantile(estimates[finite], [.25,.5,.75])
            summary.append(dict(dictionary=label, eta=eta, root=all_targets[label][k]["root"],
                repetitions=R, reported_roots=int(finite.sum()), q25=q1, median=median, q75=q3,
                root_coverage=cr.mean(), root_mcse=cr.std()/math.sqrt(R),
                ate_inclusion=ca.mean(), ate_mcse=ca.std()/math.sqrt(R),
                root_minus_ate_mcse=(cr-ca).std(ddof=1)/math.sqrt(R),
                fit_failures=sum(r["fit_failure"] for r in rows), zero_slopes=sum(r["zero_slope"] for r in rows),
                root_check_failures=sum(r["root_check_failure"] for r in rows),
                ate_check_failures=sum(r["ate_check_failure"] for r in rows)))
    write_csv("summary.csv", summary)
    print("Created population targets, 12,000 method-law-replication rows, and summaries.")

if __name__ == "__main__":
    main()
