# Independent interpretation and theory review

Reviewed `results/summary.csv`, `results/paired_comparisons.csv`, `results/failure_reasons.csv`, `results/validation.json`, and the theory protocol. No change to the frozen runner was made.

## Defensible findings

1. **The new sequence addresses the previously missing MNAR learning-to-inference check.** It holds one correctly specified finite-support law fixed while increasing selected outcomes in calibration, instrument/recovery estimation, bridge estimation, and evaluation. At the common baseline, joint coverage is 75.8%, RMS standardized population bias is 1.354, and the mean estimated-to-actual conditional variance ratio is 0.9952. At the largest balanced allocation these are 94.7%, 0.1405, and 1.00006; at the largest additional-training allocation they are 96.0%, 0.02448, and 1.00003. Thus the reported coverage recovery accompanies diminishing standardized bias rather than a variance inflation or fallback mechanism.

2. **Coverage and informativeness occur together in the large-budget cells.** The largest balanced and additional-training joint intervals have median finite diameters 0.01587 and 0.01628. All fits beyond the baseline succeeded, with no unbounded or empty sets. The baseline has 13 failed datasets, shared by the two estimators, because of the recovery-critic Gram gate; all 26 failed method evaluations are retained as full-line returns. High coverage at the final allocations therefore does not depend on full-line fallback.

3. **Additional training improves the learning-error contribution at the same evaluation size.** For example, at 320,000 evaluation records the joint RMS standardized bias is 0.7457 with balanced training and 0.4039 with 640,000 records in each training block; coverage is 89.0% and 94.1%. At 20.48 million evaluation records, RMS standardized bias is 0.1405 with balanced training and 0.02448 with the additional-training allocation. These comparisons combine more training observations with the prespecified smaller penalties. They do not isolate training sample size while holding regularization fixed.

4. **The matched sequential estimator remains competitive and often better at smaller budgets.** Sequential coverage is 91.1% versus 75.8% at baseline, and 93.3% versus 81.7% at the next balanced allocation. Its RMS standardized bias is smaller in every configuration. At the largest balanced allocation both cover at 94.7%; at the largest additional-training allocation coverage is 96.2% and 96.0%. The joint estimator has somewhat shorter sets in the large-budget cells, but the evidence does not establish overall superiority or uniform efficiency gains. Raw moment variances and raw recovery errors are also affected by the distinct instrument scales and targets; use normalized errors, standardized bias, and actual interval widths for performance comparisons.

5. **Nonunique calibration is behaving as intended.** The weight error relative to the specified minimum-Euclidean-coefficient-norm calibrated reference decreases markedly, whereas error relative to the physical inverse-response weight remains near 0.197 at the largest additional-training allocation. This is compatible with recovery of the target moment without identifying the selection law, not evidence of calibration inconsistency.

## Relation to the theory

The deterministic penalties have the declared order `sqrt(log(n_E)/M_tr)` at fixed response fraction and dimension. Both allocations satisfy the generic sufficient condition `M_tr/[n_E^(2/3) log(n_E)] -> infinity`. The fixed law has exact critic, bridge, and recovery spans, a bounded exact solution operator, and positive population matrix and variance bounds. The source conditions are therefore attainable in this specialization.

The numerical acceptance thresholds decrease as prescribed. Achieved calibration gap bounds are at most approximately `6.87e-12` across the reported cells and are below every prescribed threshold; direct joint and bridge normal-equation errors are much smaller. These computations support numerical adequacy on this finite grid. They do not show that a fixed-precision algorithm satisfies a vanishing-gap condition along an arbitrarily long asymptotic sequence.

Theorem 14 gives sufficient learning and drift bounds. Theorem 18 additionally requires its standardized-score, variance, response-count, and failure conditions. The new diagnostics evaluate those mechanisms in this fixed law; they do not prove uniform validity over the full theorem class. Nominal coverage is 95%; observed 94.7%, 96.0%, or 96.2% should be described as close to nominal within Monte Carlo uncertainty, not as exact coverage or necessarily superior inference. Coverage need not move monotonically over six finite sample sizes.

## Claims to avoid

- Do not say the experiment verifies asymptotic rates, establishes uniform coverage, or proves semiparametric efficiency.
- Do not say it validates the joint MNAR estimator under misspecification, weak or deteriorating shadow information, increasing dimension, vanishing response fractions, or arbitrary representation learning. None of these regimes varies here.
- Do not say that extra unlabeled observations alone restore coverage: response fraction is fixed at 0.1, so labeled and unlabeled information increase together.
- Do not say the additional-training allocation is more sample-efficient: it uses more total observations at the same evaluation size.
- Do not replace or conceal the original primary grid's undercoverage. The original and new studies answer different questions, and the baseline still shows material finite-sample failure.
- Do not present the huge nominal record counts as a large-scale data-processing benchmark: exact multinomial sampling exploits a fixed finite table of sufficient statistics.

## Suggested manuscript conclusion

Under a fixed correctly specified MNAR design, increasing observed-outcome information in all four independent blocks reduces the fitted moment's standardized bias and yields confidence sets with near-nominal coverage and decreasing diameter. The estimated conditional variance is already accurate at smaller budgets, so the improvement is associated chiefly with diminished learning bias. The matched sequential estimator remains competitive and has smaller standardized bias on this grid. These findings establish an informative favorable case for the proposed joint estimator while preserving the documented limitations at smaller budgets and outside the maintained model.
