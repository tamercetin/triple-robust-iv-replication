"""Five-block estimator and finite acceptance checks for the profile construction."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


def _load_archived_estimator():
    archive = Path(__file__).resolve().parents[1] / "original_replication.zip"
    member = "TRIV_Rep_Unified_Paper/historical/growing/code/regularized_triv.py"
    with ZipFile(archive) as bundle, TemporaryDirectory() as scratch:
        source = Path(scratch) / "regularized_triv.py"
        source.write_bytes(bundle.read(member))
        spec = spec_from_file_location("_triv_profile_archived", source)
        module = module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


historical = _load_archived_estimator()


class RejectedFit(ValueError):
    """A prespecified acceptance check failed."""


def _finite(values, label):
    if not np.all(np.isfinite(values)):
        raise RejectedFit(f"{label} contains nonfinite values")


def _solve(dictionary, response, weight, ridge, cutoff, label, diagnostics):
    n = len(response)
    gram = dictionary.T @ (weight[:, None] * dictionary) / n
    _finite(gram, label)
    minimum = float(np.linalg.eigvalsh(gram)[0])
    diagnostics[label] = minimum
    if minimum <= cutoff:
        raise RejectedFit(f"{label} Gram below cutoff")
    rhs = dictionary.T @ (weight * response) / n
    coefficient = np.linalg.solve(gram + ridge * np.eye(gram.shape[0]), rhs)
    _finite(coefficient, label)
    return coefficient


def _probability_bounds(beta):
    radius = abs(beta[2]) + np.sqrt(2) * np.abs(beta[3:]).sum()
    return (float(beta[0] + min(0, beta[1]) - radius),
            float(beta[0] + max(0, beta[1]) + radius))


def _fit_coefficients(data, rho, K, ridge, cutoff, diagnostics):
    s, f, c, b = historical.features(data, K)
    unit = np.ones(len(data.h))
    beta = _solve(s, data.s / rho, unit, ridge, cutoff, "response", diagnostics)
    lower, upper = _probability_bounds(beta)
    diagnostics.update(relative_lower=lower, relative_upper=upper)
    if not (.1 < lower and upper < 1.2 and rho * upper <= 1):
        raise RejectedFit("all-support relative-probability certificate failed")

    observed_outcome = np.where(data.s, data.y, 0.)
    weight = data.s / (rho * (s @ beta))
    gamma = _solve(f, observed_outcome, weight, ridge, cutoff, "outcome", diagnostics)
    alpha = _solve(c, data.z, unit, ridge, cutoff, "instrument", diagnostics)
    delta = _solve(b, data.d, unit, ridge, cutoff, "treatment", diagnostics)
    prediction = f @ gamma
    augmented = prediction + weight * (observed_outcome - prediction)
    xi = _solve(b, augmented, unit, ridge, cutoff, "outcome_center", diagnostics)
    return np.concatenate((beta, gamma, alpha, delta, xi))


def fit(anchor, nuisance, calibration, derivative, evaluation, rho, level=.95):
    """Use five disjoint blocks with historical field names; the anchor needs h,v,z only.

    rho is the design's known observation scale. Rows have h,v in [-1,1],
    t in [0,1], binary z and response indicator s. Unobserved y may be NaN.
    Return the full real line on a failed fit. The result includes check values.
    """
    if not 0 < rho <= .6 or not 0 < level < 1:
        raise ValueError("rho must be in (0,.6] and level in (0,1)")
    if min(len(block.h) for block in (anchor, nuisance, calibration, derivative, evaluation)) < 2:
        raise ValueError("each block must have at least two rows")
    m = len(evaluation.h) * rho
    if m <= 1:
        raise ValueError("the allocation requires n*rho > 1")
    K = int(np.ceil(np.log2(m)))
    k = 15 + 5 * K
    bins = max(1, round((.005 * k**1.2 * m**.6)**(1/3)))
    cutoff = (1 + m)**-2
    penalty = .01 * np.sqrt((1 + K) / m)
    checks = {}
    try:
        x = np.column_stack((np.ones(len(anchor.h)), anchor.h, anchor.v))
        pilot = _solve(x, anchor.z, np.ones(len(anchor.h)), 0., cutoff, "pilot", checks)
        blocks = (nuisance, calibration, derivative, evaluation)
        nuc, cal, der, ev = (historical.apply_guard(block, pilot) for block in blocks)
        theta = _fit_coefficients(nuc, rho, K, penalty, cutoff, checks)

        calibration_fit = historical.evaluate(cal, theta, rho, K)
        _finite(calibration_fit["A"], "calibration Jacobian")
        minimum = float(np.linalg.svd(calibration_fit["A"], compute_uv=False)[-1])
        checks["calibration"] = minimum
        if minimum <= cutoff:
            raise RejectedFit("calibration Jacobian below cutoff")
        dual = historical.dual_fit(calibration_fit, penalty)
        _finite(dual, "calibration duals")

        ids = historical.cell_ids(der, bins)
        counts = np.bincount(ids, minlength=bins**3)
        minimum = float(bins**3 * counts.min() / len(ids))
        checks["histogram"] = minimum
        if minimum <= cutoff:
            raise RejectedFit("normalized histogram Gram below cutoff")
        lambda_fit = historical.derivative_fit(der, theta, dual, rho, K, bins, clip=k)
        _finite(lambda_fit, "derivative regression")
        result = historical.inference(ev, theta, dual, lambda_fit, rho, K, bins, 1-level)
        _finite(result["polynomial"], "evaluation moments")
        result["failed"] = False
    except (RejectedFit, np.linalg.LinAlgError, FloatingPointError) as error:
        result = dict(failed=True, reason=str(error), confidence_set=[(-np.inf, np.inf)])
    result.update(checks=checks, cutoff=cutoff, K=K, k=k, bins=bins, penalty=penalty)
    return result
