"""Reproduce the referee's mixed-design sensitivity from the author's empirical addendum.

Use python check_penalty.py /path/to/Triple_IV_JoE_Empirical_Replication.zip /path/to/output.
Requires the numerical Python dependencies of the supplied alignment experiment.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import sys


def replay(setup, rep):
    import experiment
    experiment.CASES = {"mixed": experiment.CASES["mixed"]}
    experiment.LAM = setup
    return experiment.one(rep)


def main():
    archive, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as work, ZipFile(archive) as source:
        prefix = "Triple_IV_Empirical/alignment/"
        for name in source.namelist():
            if name.startswith(prefix):
                source.extract(name, work)
        sys.path.insert(0, str(Path(work) / prefix))
        import experiment
        import numpy as np
        import pandas as pd

        with ProcessPoolExecutor(max_workers=3) as pool:
            def run(penalty):
                rows = pool.map(partial(replay, penalty), range(1000), chunksize=8)
                return pd.DataFrame(row for pair in rows for row in pair)
            baseline = run(.02).sort_values(["rep", "method"]).reset_index(drop=True)
            lower = run(.001).sort_values(["rep", "method"]).reset_index(drop=True)
        saved = pd.read_csv(Path(work) / prefix / "replications.csv.gz")
        saved = saved.query("case == 'mixed'").sort_values(["rep", "method"]).reset_index(drop=True)
        numeric = ["rep", "cover", "failed", "finite_width", "std_drift", "pop_variance", "root"]
        for col in numeric:
            np.testing.assert_allclose(saved[col], baseline[col], rtol=1e-10, atol=1e-12, equal_nan=True)
        for col in ("geometry", "method"):
            assert (saved[col] == baseline[col]).all()
        print("Verified every one of 2,000 original mixed-design rows; maximum finite absolute differences:")
        for col in numeric:
            print(col, np.nanmax(np.abs(saved[col] - baseline[col])))
        lower.to_csv(out / "sensitivity_draws.csv.gz", index=False)
        rows = []
        contrasts = []
        for lam, table in ((.02, baseline), (.001, lower)):
            for method, group in table.groupby("method"):
                ok = group.loc[group["failed"] == 0]
                rows.append(dict(penalty=lam, method=method, draws=len(group),
                                 covered=int(group.cover.sum()), successful=len(ok),
                                 successful_covered=int(ok.cover.sum()), finite_width=ok.finite_width.mean(),
                                 mean_standardized_bias=ok.std_drift.mean(),
                                 rms_standardized_bias=np.sqrt(np.mean(ok.std_drift**2))))
            wide = table.pivot(index="rep", columns="method", values="cover")
            gap = wide.joint - wide.sequential
            contrasts.append(dict(penalty=lam, diff=gap.mean(), paired_mcse=gap.sem(), draws=len(gap)))
        sums = pd.DataFrame(rows); sums.to_csv(out / "sensitivity_summary.csv", index=False)
        pair = pd.DataFrame(contrasts); pair.to_csv(out / "sensitivity_paired.csv", index=False)
        print(sums.to_string(index=False));print(pair.to_string(index=False))
        print(lower.groupby(["method", "reason"], dropna=False).size())


if __name__ == "__main__":
    main()
