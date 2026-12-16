# Definitions of archived measures

Every raw record identifies one configuration, one replication and one method.
Both methods in a replication use exactly the same W, J, H and E samples.
`nW,nJ,nH,nE` are record counts. `labels_*` are realized selected-outcome counts.
`B0` is shared by both allocation curves and occurs only once in the archive.

## Confidence sets and inference

- `cover`: inclusion of tau0=0.4 in the complete confidence set; failures count.
- `reject_08`: exclusion of the prespecified false candidate 0.8.
- `failed,reason`: observed-data fitting or inference check failure. The output is the entire real line.
- `set_json`: all interval components, with infinity retained.
- `diameter`: supremum minus infimum of the complete set; empty sets have diameter zero by the declared convention.
- `set_length`: sum of component lengths.
- `finite_diameter,finite_width`: defined only for nonempty bounded sets; never substitute these for unconditional diameter.
- `L,J,root`: estimated moment intercept, negative derivative, and L/J.

## Population diagnostics (successful fits only)

These quantities are computed after observed-data fitting, checks and inversion.
They never select tuning or alter the reported confidence set. Let P1 be the
selected-data law and nu the full-data law of always-observed (V,H).

- `score_drift`: b, the population analogue of the fitted moment at tau0.
- `population_variance`: V, exact count-centered conditional evaluation variance, given the fitted functions.
- `estimated_variance_true`: feasible count-centered evaluation covariance evaluated at tau0 for diagnostics.
- `variance_ratio`: estimated_variance_true / V. This does not compare to unconditional repeated-training variance.
- `standardized_population_bias`: sqrt(nE) b / sqrt(V).
- `standardized_score`: sqrt(nE) estimated_moment(tau0) / sqrt(estimated_variance_true).
- `standardized_centered_score`: sqrt(nE) [estimated_moment(tau0)-b] / sqrt(V). This oracle-centered quantity is a diagnostic, not an estimator used for coverage.
- `rK`: L2 norm of E[a(A)|C].
- `rT`: L2(P1) norm of a(A)Y - T* g.
- `rW`: L2(nu) norm of T omega - 1.
- `eH`: L2 norm of hY(C)-tau0 hD(C)-h0(C).
- `normalized_conditional_residual`, `normalized_recovery_residual`: rK and rT divided by the fitted instrument L2 norm.
- `instrument_error_limit`, `representer_error_limit`: L2 distances to the method-specific limiting population targets.
- `*_regularized`: distances to the exact population minimizers at that configuration's finite penalty.
- `normalized_instrument_error_*`: distance between the unit-norm fitted and target instruments, with their fitted signs retained.
- `relative_instrument_error_*`: instrument L2 error divided by target L2 norm.
- `minimum_norm_weight_error`: L2(P1) error relative to the exact calibrated weight minimizing Euclidean coefficient norm in the declared normalized dictionary.
- `minimum_norm_weight_coefficient_error`: Euclidean coefficient error relative to the same target.
- `physical_weight_error`: L2(P1) error relative to rho/P(S=1|Y,V); it need not vanish because calibration does not identify this weight uniquely.
- `exact_representer_error`: L2(nu) distance from g to the explicit representer g_a=(H-.5)a/[.4(1+.2ZQ)] for the fitted instrument.
- `head_coefficient_error_*`: Frobenius norm of the two fitted bridge coefficient vectors minus their specified population targets.
- `structural_bias`: E[a(h0-hY+tau0 hD)].
- `observation_bias`: E1[(omega-omega0)(aY-T*g)].
- `alternative_observation_bias`: inner product of T omega-1 and g_a-g in L2(nu).
- `bias_bound_weight_recovery`: rK eH + physical_weight_error rT.
- `bias_bound_calibration_representer`: rK eH + rW exact_representer_error.
- `*_gap`: certified optimization objective gaps; `numerical_tolerance` is the prespecified acceptance bound.

## Aggregation and Monte Carlo uncertainty

`*_mean` and `*_rms` are arithmetic mean and root mean square across successful
fits for diagnostic quantities. Coverage and geometric frequencies use all
1,000 replications. `*_mcse` is the empirical sample standard deviation divided
by the square root of its number of contributing replications. RMS MCSE uses
the first-order delta method applied to the mean square. Coverage intervals
are pointwise 95% Wilson intervals; they are not simultaneous intervals across
configurations. Finite-width summaries give their denominator explicitly.

`paired_comparisons.csv` computes joint minus sequential within each replication.
Its MCSE uses paired differences, not the sum of independent method variances.
Width differences use only the disclosed common finite pairs. Differences
between sample-size configurations are not paired. Source scripts define every
calculation; the full record archive permits alternate summaries without
rerunning the estimators.
