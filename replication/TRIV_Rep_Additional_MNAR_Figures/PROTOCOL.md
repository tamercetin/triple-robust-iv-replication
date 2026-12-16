# Joint and sequential MNAR estimation with increasing information

This follow-up experiment was specified after inspection of the paper's previous empirical results. It is a new diagnostic study, not an externally preregistered experiment and not a reclassification of the earlier simulations. Its configuration and executable source are frozen before its Monte Carlo replications.

## Question

Under a fixed, correctly specified finite-support MNAR model, does increasing observed-outcome information in every training and evaluation block reduce standardized population-moment bias and yield accurate, informative inference for the joint estimator? How does the matched sequential estimator behave on exactly the same observations?

## Fixed data-generating process

Retain the original study's latent-proxy model and dictionaries. Set the structural coefficient to 0.4, treatment-relevance coefficient to 0.3, shadow-regression coefficient to 0.4, response fraction to 0.1, outcome-selection coefficient to 0.5, shadow-exclusion-violation coefficient to zero, channel reliability to one, and number of strata to one. The latent variables and unobserved outcomes never enter feasible estimation. Full population probabilities are used only for generating samples and for post-estimation diagnostics.

The structural bridge is h0(C)=C/3. Instrument features are (1,Z,Q,ZQ); bridge features are (1,C); recovery features are (phi,H phi). Weight and conditional-moment critics use the same normalized cell indicators as the original implementation. All approximation spaces remain fixed. Selection weights remain restricted to [0,4].

## Sample sizes and pairing

Use six evaluation record counts: 20,000; 80,000; 320,000; 1,280,000; 5,120,000; and 20,480,000. In the balanced allocation all three training blocks equal the evaluation block. In the training-rich allocation each training block has round[20,000*(nE/20,000)^(5/4)] records. The first allocation point is shared, yielding eleven distinct configurations. Each block's expected observed-outcome count is 0.1 times its record count. All four blocks are independent; both estimators receive the identical four blocks within each replication.

Use 1,000 replications per distinct configuration. The master seed is 20261018062325. Independent random-number streams are indexed by configuration, replication and block. Samples at different sample-size points are independent; comparisons between estimators at a fixed point are paired. The shared baseline is not counted twice as independent evidence.

Sampling uses exact multinomial counts on the observable finite alphabet, which are sufficient for all empirical matrices and moment evaluations. This is probabilistically equivalent to drawing individual records and tabulating them; runtime is not a benchmark of processing millions of individual rows.

## Estimators, tuning, and numerical accuracy

Use the original calibrated-weight, joint direction/recovery, sequential direction/recovery and paired bridge-head criteria. Both procedures share calibration weights, bridge heads, dictionaries, numerical checks and observations. Their direction/recovery fitting is the only methodological difference.

For each configuration set the common deterministic penalty to

lambda = 0.02*sqrt[(20,000/min(nW,nJ,nH))*log(nE)/log(20,000)].

This is a declared change from the historical common penalty based on a realized joint-block outcome count. Its logarithmic factor matches the sufficient concentration scale used in the learning theorem. Its deterministic definition avoids dependence of one training fit on the other blocks' response counts. It uses planned record counts, not population bias, coverage, or any unknown causal quantity. No evaluation outcome selects tuning.

Require certified objective gaps at most min(1e-6, 0.01*lambda^2). Retain the existing Gram checks and use the current observable covariance-trace check. Every failed prescribed check returns the whole real line. The population parameter does not enter fitting checks or confidence-set inversion. A programming or diagnostic-identity failure stops the run for correction and is recorded separately; it is not silently counted as a statistical fallback.

Invert the affine studentized estimating equation using the covariance that accounts for normalization by the realized observed-outcome count. Retain all connected components. No oracle population-bias subtraction is used. Additional training-influence corrections are not introduced into this experiment: the intended justification is the stated negligible-standardized-bias regime of the joint-learning and moment-inversion results.

## Prespecified outcomes

For each estimator and configuration report unconditional coverage, coverage conditional on successful fitting, failed-fit frequency and reasons, unbounded-set frequency, empty-set frequency, unconditional median diameter (retaining infinity), finite-set widths and their denominators, and rejection of the fixed false candidate 0.8. Report actual observed-outcome counts in all four blocks.

For successful fits report exact conditional population-moment bias and its signed structural and observation-correction components; its standardized RMS and mean; estimated/exact conditional evaluation variance ratios; standardized evaluated scores; instrument error against the estimator-specific limiting population target; conditional-centering residual; adjoint recovery residual; calibration residual; recovery-function error; bridge-contrast error; and numerical certificates. Report instrument errors and residuals with scale-normalized counterparts, since the two estimators have different population normalizations. Distance to the physical inverse-response weight is not a consistency requirement when weights are unidentified; use distance to the minimum-norm calibration target as the primary coefficient diagnostic.

Compute pointwise Wilson intervals for proportions. Report paired Monte Carlo uncertainty for method differences. Finite-width comparisons use matched finite sets and disclose the pair count. Never condition the headline coverage statistic on successful fits or bounded confidence sets.

## Interpretation

The experiment tests the behavior of the existing finite-dictionary procedures under an explicitly attainable information sequence. It does not establish uniform asymptotic validity, demonstrate a convergence-rate theorem from a finite grid, validate arbitrary learned representations, or establish universal superiority. All configurations and failures will be reported. Failure of bias to become negligible or of coverage to improve will be retained and discussed, without selecting a new favorable design after inspecting results.
