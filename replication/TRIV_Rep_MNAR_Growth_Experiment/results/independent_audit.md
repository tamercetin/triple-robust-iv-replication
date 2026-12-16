# Independent numerical and reproduction audit

Audit completed on 2026-10-18 UTC by a separate review agent. The review read the frozen implementation and results and independently recomputed the checks below. It did not change the fitting code, protocol, or Monte Carlo records.

## Scope and implementation

Reviewed `code/run_experiment.py`, `code/preflight.py`, `code/analyze_results.py`, the imported original fitting and inference modules, `PROTOCOL.md`, and the theoretical conditions. Fitting, numerical checks, and confidence-set inversion use observed counts. The true parameter and exact population moments enter simulation generation and post-estimation diagnostics only. The joint and sequential population targets are correctly distinguished; their different coefficient penalties imply different instrument normalizations.

The calibration reference is the exact calibrator of minimum Euclidean coefficient norm. Distance to the physical inverse-response weight is separately reported and is not treated as a consistency requirement. The exact structural and calibration/recovery bias decompositions, the conditional-centering residual, the adjoint recovery residual, and the method-specific target errors are implemented consistently. Confidence-set inversion uses the covariance centered for the realized response count and retains the full union of accepted intervals.

The deterministic preflight passed with zero stochastic draws. The checked structural-bridge identity conditions on `A=(Z,Q)`, not all of `V`. Count matrices agree with explicit expansion of deterministic individual records. Both population bias decompositions and their Cauchy--Schwarz bounds passed; the maximum preflight identity discrepancy was approximately 2.53e-17.

The objective-gap tolerance of order lambda squared supports the generic coefficient order square-root(lambda), residual order lambda, and population-bias order lambda to the power 3/2 stated in the theoretical conditions. It does not by itself establish a sharper coefficient order lambda. No such sharper numerical-error claim is needed in the report.

## Completeness and frozen-source integrity

- Read all 550 compressed batch files in `results/confirmatory/`.
- Verified 22,000 estimator rows from 11,000 datasets across eleven distinct configurations and two methods.
- Verified exactly 1,000 replications for every configuration-method pair.
- Verified the complete prespecified set of `(cell_id, method, rep)` identifiers with no missing or duplicated entries.
- Verified that all 550 compressed batch files have distinct SHA-256 hashes.
- Recomputed every source hash listed in `protocol_freeze.json`; all matched.
- Verified the two estimators' shared observed-outcome counts and tuning within each replication.

There are thirteen failed baseline datasets, affecting both methods: 26 failed estimator evaluations. Every failure is a recovery-critic Gram check. Both procedures return the full real line for those datasets. No failure occurs in another configuration. Failed sets remain included in unconditional coverage and diameter summaries.

## Independent aggregation

Independently recomputed the following from the batch records and compared them with `results/summary.csv` and `results/paired_comparisons.csv`:

- Unconditional and successful-fit coverage; failed-fit, unbounded, empty, and full-line frequencies.
- Coverage Monte Carlo standard errors and pointwise 95% Wilson intervals.
- Unconditional median diameters; medians, means, and Monte Carlo standard errors of finite diameters, with the finite-set denominators retained.
- RMS standardized population bias and its delta-method Monte Carlo standard error.
- Mean estimated-to-exact conditional evaluation variance ratios and their Monte Carlo standard errors.
- Paired joint-minus-sequential coverage and rejection differences with their Monte Carlo standard errors.
- Mean paired finite-diameter differences and their Monte Carlo standard errors, using only pairs for which both sets are nonempty and bounded and reporting the pair count.

No discrepancy was found. Comparisons allowed relative tolerance 1e-10 and absolute tolerance 1e-12 to accommodate CSV serialization.

The RMS Monte Carlo standard error is a delta-method approximation based on the sample variability of squared replication values; it is not an exact finite-sample standard error. Coverage intervals are Monte Carlo uncertainty intervals, not confidence intervals for the structural effect.

## Seeded replay

Re-executed the frozen generator, fits, checks, inversion, and diagnostics for these seven prespecified existing datasets without changing the archived results:

| Configuration | Replication identifiers |
| --- | --- |
| B0 | 0, 3, 999 |
| B2 | 321 |
| B5 | 999 |
| R2 | 567 |
| R5 | 999 |

The replays reproduced all fourteen estimator rows and 1,038 stored fields, including numerical outputs, response counts, confidence-set endpoints, and the shared failed-fit outcome for B0 replication 3. Empty success-reason strings were compared with the corresponding CSV missing-string representation.

The recorded 9.4629-second elapsed execution is consistent with the implementation and logs. All 550 execution-log batches are present; their worker times sum to 37.6165 seconds across four workers, with individual batch times between 0.0585 and 0.1091 seconds. The independent seven-dataset replay took approximately 0.075 seconds. Exact multinomial sufficient-count sampling and fixed, small matrix dimensions explain the short runtime; it is not a benchmark of processing hundreds of millions of separately materialized observations. No indication of reused Monte Carlo datasets or omitted configurations was found.

## Interpretation limits

The variance ratio concerns the **conditional evaluation variance of the fitted score, given the training samples**. It does not estimate the total unconditional variance over repeated training and evaluation samples, establish that training variation is negligible at small samples, or validate an omitted first-order training-influence correction. Standardized conditional population-moment bias is a separate diagnostic; its RMS captures both systematic and training-dependent variation in that bias.

The results support informative joint inference at the largest declared information allocations. They also retain substantial smaller-sample joint undercoverage, better early coverage and smaller standardized bias for the sequential procedure, and demanding training information requirements. Modest differences in large-sample finite widths do not establish general efficiency dominance. No claim of uniform validity or finite-grid verification of an asymptotic rate follows from this audit.

This is an audit of the new experiment, its numerical records, and its implementation. It is **not** a fresh certification of every theorem, proof, reference, empirical component, or submission requirement in the full paper.
