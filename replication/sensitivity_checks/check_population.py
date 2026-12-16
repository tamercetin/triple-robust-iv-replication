"""Reconstruct the population direction and vary recovery units in the published mixed design.

Usage: python check_population.py /path/to/Triple_IV_JoE_Empirical_Replication.zip OUTPUT_DIR
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys


def run(alignment, destination):
    sys.path.insert(0, str(alignment))
    import experiment
    import numpy as np
    import pandas as pd

    rows = []
    roots = []
    loadings = experiment.CASES["mixed"]
    for penalty in (.02, .005, .001):
        for method in experiment.METHODS:
            fits = []
            for loading, (law, _) in zip(loadings, experiment.LAWS):
                with experiment.treatment(loading):
                    common = experiment.old.fit_common(law, law, penalty)
                    fits.append(experiment.old.fit_direction(law, common, penalty, method))
            value, slope, covariance = experiment.score(fits, experiment.P, loadings)
            roots.append(dict(penalty=penalty, method=method, root=value/slope,
                              standardized_bias=np.sqrt(experiment.N)*value/np.sqrt(covariance[0, 0])))
    baseline = pd.read_csv(alignment / 'population_directions.csv')
    baseline = baseline.query("case == 'mixed' and method == 'joint'")
    penalty = .02
    for multiplier in (.5, 1., 2.):
        alpha = []
        for loading, (law, _) in zip(loadings, experiment.LAWS):
            with experiment.treatment(loading):
                matrices = experiment.old.matrices(law)
            center = matrices['ck']
            recovery = matrices['rt'].copy()
            recovery[:, 4:] *= multiplier
            target = matrices['my']
            solve_recovery = np.linalg.solve(recovery.T @ recovery + penalty*np.eye(8),
                                             recovery.T @ target)
            profiled_penalty = target.T @ (target - recovery @ solve_recovery)
            gram = center.T @ center + penalty*np.eye(4) + profiled_penalty
            alpha.append(np.linalg.solve(gram, penalty*matrices['d']))
        if multiplier == 1:
            np.testing.assert_allclose(alpha, baseline[['intercept','z','q','zq']].to_numpy(), atol=1e-12)
        energy = np.sum(np.square(alpha), axis=1)
        rows.append(dict(H_feature_multiplier=multiplier, weak_share=energy[1]/energy.sum()))
    pd.DataFrame(roots).to_csv(destination / 'population_roots.csv', index=False)
    pd.DataFrame(rows).to_csv(destination / 'basis_scaling.csv', index=False)


if __name__ == '__main__':
    archive, target = map(Path, sys.argv[1:])
    target.mkdir(parents=True, exist_ok=True)
    prefix = 'Triple_IV_Empirical/alignment/'
    with TemporaryDirectory() as work, ZipFile(archive) as source:
        for name in source.namelist():
            if name.startswith(prefix):
                source.extract(name, work)
        run(Path(work)/prefix, target)
