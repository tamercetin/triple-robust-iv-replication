# Theory and allocation conditions for the MNAR growth experiment

This experiment specializes the existing joint MNAR estimator and matched sequential comparator. It does not introduce a new estimator. The governing results are main Theorem 14 (joint convergence rates and causal bias), main Theorem 18 (uniform validity of the MNAR moment test), and their Appendix A proofs. Supporting statements are Online Appendix `mn2-thm:combined`, `mn2-cor:growing`, `mn2-lem:conc`, `mn2-thm:weight`, `mn2-thm:joint`, and `mn2-thm:head`. The data-generating law and estimators are those in Online Appendix `sec:stage6_mnar`.

## Fixed law and exact specifications

Fix the original one-stratum law with causal coefficient 0.4, instrument-strength parameter 0.3, shadow coefficient 0.4, response fraction 0.1, outcome-selection coefficient 0.5, and shadow-exclusion-violation coefficient zero. All these quantities remain fixed as sample sizes increase. The response probability is `0.1(1+0.5Y+0.1D)`, so its ratio to the response fraction belongs to `[0.4,1.6]`. Thus the experiment increases observed-outcome information without changing selection severity, relevance, recovery strength, or the underlying distribution.

The dictionary `phi=(1,Z,Q,ZQ)` spans all functions on the four values of `A=(Z,Q)`. The dictionary `zeta=(1,C)` spans all functions of binary `C`. Calibration and recovery critics are saturated indicators on `(V,H)` and `(V,Y)`, respectively. Consequently all three critic approximation errors are zero. The structural bridge `h0(C)=C/3` is exactly in the bridge dictionary. In particular, `E[Y-0.4D-C/3 | A]=0`, and the centered instrument `Z-(3/7)Q` has relevance `0.2184`.

Write `s(A)=0.4(1+0.2ZQ)`. The exact recovery function for any instrument in the dictionary is `g_a(H,V)=a(A)(H-1/2)/s(A)`. It belongs to the existing dictionary `(phi,H phi)`, because `s(A)` is bounded between 0.32 and 0.48 and `phi` saturates the four values of `A`. Moreover, `||g_a||_nu <= 1.71875 ||alpha||` for `a=phi'alpha`, since the largest eigenvalue of `E[phi phi']` is 1.21. Thus the exact-recovery solution operator has a fixed bound.

Independent enumeration of the finite law gives the following population checks. Matrix definitions are exactly those in main equation `eq:mnar_matrices`; orthogonal changes in Gram whitening leave the reported singular values and joint projection unchanged.

| Population quantity | Value |
| --- | ---: |
| Joint matrix `F` rank / coefficient dimension | 10 / 12 |
| Smallest positive singular value of `F` | 0.151256468 |
| Calibration matrix rank / weight dimension | 32 / 48 |
| Smallest calibration singular value | 0.19180107 |
| Minimum / maximum weight from minimum-Euclidean-coefficient-norm calibration | 0.5737540881 / 2.4853717824 |
| Smallest singular value of bridge cross-moment matrix `Q` | 0.45694639 |
| Minimum critic Gram eigenvalues `(G_C,G_1,G_U)` | `(1,0.107569368,0.2194838368)` |
| Joint-target relevance `E[a_0D]=||theta_0||^2` | 0.0035655554512675 |
| Reference count-centered evaluation-score variance | 0.004673190758957 |

The minimum-Euclidean-coefficient-norm calibration solution is strictly inside the existing weight bounds `[0,4]` and satisfies the physical lower bound 0.1. It need not equal the true inverse-response weight. For `w_*=A_W^dagger b_W`, write `w_*=A_W' q`; then `2<w_*,w_*-w> <= 2||q|| ||T(omega_w-omega_w*)||_nu`, which supplies the calibration variational source condition. The fixed positive singular values of `F` and `Q` supply finite constants for the stipulated one-half source conditions. These are verified properties of this particular fixed law, not additional claims about arbitrary MNAR models.

## Sample allocations and tuning

Use four independent samples `I_W,I_J,I_H,I_E`. Set `n_E=20,000*4^ell`, for `ell=0,...,5`. The balanced allocation has `n_W=n_J=n_H=n_E`; the additional-training allocation has `n_W=n_J=n_H=round(20,000*(n_E/20,000)^(5/4))`. The common initial allocation is shared by the two panels.

| Level | Evaluation records | Each balanced training block | Each additional-training block |
| --- | ---: | ---: | ---: |
| 0 | 20,000 | 20,000 | 20,000 |
| 1 | 80,000 | 80,000 | 113,137 |
| 2 | 320,000 | 320,000 | 640,000 |
| 3 | 1,280,000 | 1,280,000 | 3,620,387 |
| 4 | 5,120,000 | 5,120,000 | 20,480,000 |
| 5 | 20,480,000 | 20,480,000 | 115,852,375 |

Every expected observed-outcome count equals 0.1 times its block size and diverges along either allocation. Realized selected counts remain binomial and are reported separately. With probability tending to one, every training selected count is comparable to its expectation; evaluation selected counts also diverge. Exact multinomial sampling of sufficient cell counts implements the same i.i.d. finite-support experiment without materializing all rows.

For `n_tr=min(n_W,n_J,n_H)`, prescribe all three penalties by

`lambda_W=lambda_J=mu=0.02 sqrt[(20,000/n_tr) log(n_E)/log(20,000)]`.

This is deterministic design-based tuning. It does not use evaluation outcomes, latent variables, the true effect, or oracle calibration weights. Both estimators receive identical observations, dictionaries, penalties, bridge fits, and variance procedures. Use the calibration objective-gap acceptance bound `min(10^-6,0.01 lambda_W^2)`; retain the original estimator and solver, recording actual gaps and treating failure of the declared criterion as a failed fit. Joint fitting is by the existing direct linear solve. Its objective is exactly `Qhat(theta)=0.5||Fhat theta||^2+(lambda/2)||theta||^2-lambda ellhat'theta`. For normal-equation residual `r=(Fhat'Fhat+lambda I)theta-lambda ellhat`, the gap is at most `||r||^2/(2lambda)`. Record this bound; it refers to this objective without division by lambda.

## Sufficient asymptotic calculation

Let `M_tr` denote the common order of selected training counts and let `n=n_E`. Fixed dimension and exact dictionaries give `delta_n asymp sqrt(log(n)/M_tr)+log(n)/M_tr`. The prescribed penalties are of order `delta_n`. The theorem permits calibration and joint objective gaps (for the explicit `Qhat` above) of order `delta_n^2`, with bridge-coefficient errors of order `sqrt(delta_n)`. It yields conditional-centering, recovery, and calibration residuals of order `delta_n`; strong coefficient, bridge, and calibration errors of order `sqrt(delta_n)`; and population moment bias of order `delta_n^(3/2)`.

The operative requirement is `sqrt(n)|b_hat|/sigma_hat -> 0`. At the fixed law the limiting centered-score variance is positive and finite. The theorem's sufficient restriction is therefore `sqrt(n)(log(n)/M_tr)^(3/4) -> 0`, equivalently `M_tr / [n^(2/3) log(n)] -> infinity`. Both allocations satisfy it. The generic sufficient standardized-bias order is `n^(-1/4)(log n)^(3/4)` for balanced blocks and `n^(-7/16)(log n)^(3/4)` for the additional-training blocks. These are sufficient theoretical bounds, not fitted slopes or assertions that the finite-grid biases follow those powers exactly.

Bounded finite-support variables, fixed overlap, convergent bounded nuisance estimates, and the positive limiting score variance provide the conditional moment and variance conditions for Theorem 18. Gram/count gates must have vanishing failure probabilities; any fixed Gram threshold must lie below half the corresponding population lower bound. Exact nominal coverage additionally requires every fitting and evaluation failure probability to vanish. Failures are returned as the full prespecified parameter space and remain in unconditional coverage and informativeness summaries.

The experiment reports exact generator-side conditional population bias, standardized bias, component estimation errors, conditional variance accuracy, failures, coverage, and set geometry after fitting. Distance to the physical inverse-response weight is not a consistency criterion when calibration is nonunique; use the specified minimum-Euclidean-coefficient-norm calibrated reference and calibration residual for the learning audit. Numerical computations use finite precision on a finite grid: the theoretical sequence requires errors to continue decreasing at the stated orders. No finite set of simulations establishes an asymptotic rate, uniform coverage theorem, or validity outside the maintained model.
