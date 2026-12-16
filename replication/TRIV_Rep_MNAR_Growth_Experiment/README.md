# MNAR increasing-information experiment

This self-contained follow-up extends the original TRIV--Rep finite-support joint-versus-sequential MNAR comparison. Read `PROTOCOL.md` for the frozen design, `theory_conditions.md` for sufficient assumptions and allocations, and the generated report for the numerical findings. The new results supplement the earlier unfavorable experiments; they do not replace them.

## Reproduce

From this directory, install the versions in `requirements.txt`, then run:

```sh
python code/run_experiment.py --preflight
python code/run_experiment.py --run --workers 4
python code/analyze_results.py
python code/make_report.py
```

The runner uses 1,000 replications for each of eleven distinct configurations, with two paired estimators. Its batch files are restartable; existing matching batches are reused. Delete or move `results/confirmatory` to execute every replication again. The master seed, sample-size grid and fixed tuning are encoded in the runner and recorded in its protocol. `protocol_freeze.json` hashes the protocol, simulation code, and original estimator source before execution. `results/validation.json` checks completeness, matching, failure handling, numerical tolerances and exact population bias identities.

The first configuration is shared by the balanced and additional-training allocations. It is plotted in both panels but occurs only once in the raw records and total simulation counts. Matched comparisons are paired within each configuration; different sample-size configurations use independent simulations. No pilot results were used to select the data-generating process or tuning.

## Outputs and interpretation

`results/summary.csv` contains every estimator/configuration summary. `results/paired_comparisons.csv` contains paired differences and Monte Carlo uncertainty. `results/replications.csv.gz` contains all estimator evaluations, including failures and unbounded confidence sets. Individual batch files are retained under `results/confirmatory`. The realized observed-outcome counts in all four blocks are included in the raw records and summaries.

Coverage and set geometry use all replications. Failure returns are the whole real line and remain in unconditional diameters. Finite-width summaries exclude unbounded and empty sets and report their denominator. Successful-fit coverage and population diagnostics are explicitly conditional on successful fitting. Pointwise Wilson intervals and Monte Carlo standard errors describe simulation uncertainty, not uncertainty about a real-world causal effect.

The diagnostic column `normalized_instrument_error_*` is the distance between unit-norm instrument directions. The separate `relative_instrument_error_*` is the unnormalized L2 estimation error divided by the target's L2 norm. Limiting targets are method specific. The primary weight-target diagnostic uses the solution minimizing Euclidean coefficient norm, measured in the selected-data L2 norm; the distance from physical inverse-response weights need not vanish because the calibration equation is nonunique.

The variance ratio compares the feasible count-centered covariance at the true parameter with the exact conditional evaluation variance. It does not assert that nuisance-training variation is absent at finite sample sizes. Its effects appear in the distribution of the fitted population bias and the unconditional coverage. The simulation does not use oracle bias correction or an additional fitted-system correction.

## Provenance and computational scope

The four original Python files in `legacy/` are unchanged copies from `TRIV_Rep_Original_Replication_Archive.zip`, recovered from the empirical companion supplied with the manuscript. The wrapper uses the current observable-only inference entry point. The historical function that checks variance at the true parameter is not used for feasible inference.

Relative to the archived experiment, this follow-up changes the planned sample allocations, replaces the historical realized-count tuning with the stated deterministic logarithm-adjusted rule, and adds shrinking numerical certificate thresholds. It retains the same estimating criteria, feature dictionaries, physical data-generating process, common observed data, and matched sequential comparison.

Sampling exact multinomial sufficient counts is distributionally equivalent to generating and tabulating independent finite-alphabet records. The elapsed time therefore does not measure row-level processing of millions of records. All population quantities are confined to generation and post-estimation diagnostics. No inference outcomes, true causal parameter, or oracle calibration weights enter estimation, admissibility checks, or confidence-set inversion.

The report and manuscript insertion use a black-and-gray presentation. `theory_conditions.tex` and `manuscript_addition.tex` are editable integration material. No existing manuscript or archived empirical result is overwritten.
