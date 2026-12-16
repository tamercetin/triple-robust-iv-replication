# Heterogeneous effects with noisy pretreatment proxies

The finite-support experiment compares repeated estimates of two distinct population IV roots to the average treatment effect after relaxing the constant-effect assumption. It uses the regularized MAR series instrument in the article. Selection probabilities are supplied by the masking design; the outcome-free training and evaluation samples are independent.

Run from this directory with Python 3.9+ and NumPy (tested with NumPy 1.26.4):
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B run.py
python3 -B verify.py
```

- `protocol.md` describes the design, paired draws, estimands, inference and failure handling specified before the Monte Carlo run.
- `population_targets.csv` gives enumerated subgroup weights, ATE, limiting and finite-penalty instrument roots. The slope for the displayed closed-form direction and the slope for the actual scaled population projection are both reported.
- `replications.csv` retains all six estimates from each of 2,000 independent simulations, with denominator, test outcomes, and failure indicators. Common random numbers pair the six settings.
- `summary.csv` gives point-estimate quartiles, inclusion frequencies, their Monte Carlo standard errors and the paired Monte Carlo standard error for the difference between root coverage and ATE inclusion.
- `verify.py` checks limiting roots by rational arithmetic, rebuilds headline summaries from raw draws, checks equality of saddle and primal training solves, and checks all estimated-system population derivative directions against central finite differences.
- `validation.json` records those checks. The standard errors in the test include both independent samples. Root inclusion addresses a fixed population direction even though the sample direction is fitted.

The interaction direction gives negative IV weight to one pretreatment subgroup. This changes the estimand despite a correct observation model. All samples here have a fixed, positive population slope; the study is a sensitivity analysis for effect heterogeneity.
