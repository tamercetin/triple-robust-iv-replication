# Criteo release experiment

The fixed, exposure-trained sequential, and recovery-aware MAR weights were fitted on the archive's disjoint training/calibration blocks and scored on the same masks on one million held-out release rows. The early-stopping and selection plan is in protocol.md. Its recorded pre-fit SHA256 was 1d5e8e439dc17693e05fb59e255aadd5f898670bfad961d796ce505a1b782dc2. The fit and masked-estimate checkpoints in output/ document the order in which complete reference outcomes were accessed. The conversion bridge training block contained 24, 0, and 1 positives in the three strata. Calibration ties at the minimum collapsed the four requested quantile cells to three populated cells. The initial empty-bin assertion was corrected on calibration/training inputs before any fit or evaluation result.

The new weights use fixed features with learned score coefficients and a separately estimated MAR outcome correction. The sequential rule uses G/B, while the recovery-aware rule uses G/C, where C estimates the outcome-specific masking variance cost with fixed 5% shrinkage. The conventional comparator is a common-weight, stratum-centered assignment. See ml_evidence.csv for the estimation tasks, inputs, and archived algorithms. No unrestricted proxy encoder or latent representation is estimated.

Selective masking (eta=.8) gave 9,952 observed records of which 328 were visits and 15 conversions. For visits the fixed/sequential/recovery-aware AIPW roots were .256/.200/.250 and their respective full-release roots .2783/.2782/.2767. Exact conditional mask standard error of the root fell from .2208 to .2078 between learned instruments. The difference of their errors was +.0515, paired Gaussian 95% interval [-.0563,.1593]. For conversion the corresponding estimates were .0549/.0629/.0172 and references .03129/.03054/.03227. The estimated Gaussian interval excluded zero for fixed and sequential assignment scores and contained zero for the recovery-aware score. Each finite-sample Bernstein interval included zero. Uniform masking increased exact conditional conversion-root SE by 28.4% when moving from sequential to recovery-aware weights. The primary trial has only one evaluation draw per mask law. Intervals concern mask randomness conditional on fixed rows and trained scores. Outcome-dependent release inclusion, unknown source weights, unverifiable exposure exclusion and unavailable person IDs limit attribution; different instrument-specific roots are compared only as diagnostics. No native nonresponse mechanism or independent shadow measurement was established.

## Reproduction

With Python, NumPy, pandas, and scipy (observed versions 1.21.6, 1.3.5 and 1.7.3), from this directory and with the verified 311,422,618-byte existing release file:

~~~sh
python prepare.py --data /path/to/criteo.csv.gz --cache /path/to/private_cache
python analysis.py --cache /path/to/private_cache --out reproduced both
python verify.py --out reproduced
~~~

prepare.py rebuilds original 100,000 calibration, 2m training, independent 500k outcome and 500k bridge-training and 1m evaluation blocks using seed 2026100551, validates the raw file hash, compares the split-index digest to the archive, and stores masks and authorized observations in a private location. Treat that cache as nondistributable. The historical input hash is 2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc. q uses 10,008 observations and the bridge block 9,936. Reuse frozen historical calibration and q coefficients from the distributed frozen directory. Numerical libraries or Python versions can yield negligible floating-point differences. Historical verification and output provenance are in historical/source_manifest.csv; archival case summaries, paired ablations and full-data reference diagnostics are included. Repetition-level files for the earlier study remain in the project’s original archive. This package does not rerun that 192,000-evaluation historical study.

## Tables

- output/training.csv contains all fitted strata and outcomes for every rule and mask law. Risk and covariate moments are normalized over the whole training block.
- output/masked_estimates.csv holds 24 matched estimates for 3 rules × 2 outcomes × 2 masks × 2 augmentations. For IPW only q is zeroed in evaluation. Each rule uses its AIPW-fitted direction and its common frozen bridge, including for this ablation.
- output/intervals.csv contains all 48 normal and Bernstein 95% conditional mask-inversion intervals and their geometries. All are bounded. Exact full-line, empty-set, and failure count is zero in this run.
- output/results.csv joins masked estimates with full-release roots, raw and standardized moment errors and exact conditional mask SE. A realized signed discrepancy in this table is not a repeated-sample bias estimate.
- output/paired.csv contrasts the recovery-aware rule with each baseline on the same mask, for each outcome and augmentation. The error contrast subtracts each rule's own root, accounts for the common mask, and requires the full release only for diagnostics. The feasible intervals already existed at the time of the first reference query.
- output/checks.json records numerical and linkage checks. Archive manifest lists each verified prior input/output, its relative path and SHA256.
