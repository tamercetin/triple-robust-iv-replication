"""Compare gated fits with the underlying score implementation and exercise failures."""
from dataclasses import replace
import json

import numpy as np

from fit import fit, historical


def blocks(branch, kappa, seed):
    rng = np.random.default_rng(seed)
    return [historical.sample(n, branch, kappa, .4, rng)
            for n in [20000] + [6000] * 4]


def successful_case(rows):
    observed = fit(*rows, .4)
    assert not observed["failed"], observed
    K, k = observed["K"], observed["k"]
    bins, penalty = observed["bins"], observed["penalty"]
    pilot = historical.guard_fit(rows[0])
    nuc, cal, der, ev = [historical.apply_guard(block, pilot) for block in rows[1:]]
    theta = historical.fit(nuc, .4, K, penalty)["theta"]
    dual = historical.dual_fit(historical.evaluate(cal, theta, .4, K), penalty)
    slope = historical.derivative_fit(der, theta, dual, .4, K, bins, clip=k)
    evaluation = historical.evaluate(ev, theta, .4, K)
    adjusted = evaluation["score"] - evaluation["g"] @ dual
    adjusted += slope[historical.cell_ids(ev, bins)] * (ev.z - ev.q)[:, None]
    delta = float(np.max(np.abs(observed["mean"] - adjusted.mean(0))))
    assert np.allclose(observed["mean"], adjusted.mean(0), atol=1e-11, rtol=1e-10)
    assert np.allclose(observed["cov"], np.cov(adjusted.T), atol=1e-9, rtol=1e-9)
    for candidate in [-5, 0, 1, 1.5, 2, 5]:
        score = adjusted[:, 0] - candidate * adjusted[:, 1]
        # Numerical constant is the 0.975 Gaussian quantile for a two-sided 95% test.
        accept = np.sqrt(len(score)) * abs(score.mean()) <= 1.959963984540054 * score.std(ddof=1)
        in_set = any(lo <= candidate <= hi for lo, hi in observed["confidence_set"])
        assert accept == in_set
    return delta


def verify():
    success = {}
    for j, branch in enumerate("QLP"):
        for kappa in (0, .4):
            name = f"{branch}, kappa={kappa}"
            success[name] = successful_case(blocks(branch, kappa, 891 + j))
    base = blocks("Q", .4, 891)
    cases = [
        ("pilot", 0, replace(base[0], v=base[0].h), "pilot Gram"),
        ("response", 1, replace(base[1], s=np.zeros_like(base[1].s)), "all-support"),
        ("outcome", 1, replace(base[1], d=np.ones_like(base[1].d)), "outcome Gram"),
        ("calibration", 2, replace(base[2], z=np.zeros_like(base[2].z)), "calibration Jacobian"),
        ("histogram", 3, replace(base[3], t=np.zeros_like(base[3].t)), "histogram Gram"),
    ]
    failures = {}
    for name, index, block, reason in cases:
        rows = base.copy()
        rows[index] = block
        result = fit(*rows, .4)
        assert result["failed"] and reason in result["reason"], result
        assert result["confidence_set"] == [(-np.inf, np.inf)]
        failures[name] = result["reason"]
    return dict(maximum_score_mean_discrepancy=success, full_line_on_failure=failures,
                candidate_tests_per_successful_fit=6)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
