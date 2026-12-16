# Additional MNAR results: publication figures

This package renders the previously executed fixed-law MNAR experiment. It
does not change the estimators, tune them again, run new simulations, or
replace any unfavorable result. Raw input hashes match the archived
experiment. `SOURCE_SHA256.json` identifies the input data.

## Files and suggested placement

- Figure 1: coverage, standardized population-moment bias and diameter as all
  four blocks grow. Recommended main-text figure after the existing joint
  MNAR results.
- Figure 2: instrument, conditional-moment, recovery, calibration, bridge and
  calibration-weight errors. Recommended online appendix.
- Figure 3: distributions of fitted standardized bias and evaluation-variance
  ratios. Recommended online appendix.
- Figure 4: paired joint-versus-sequential comparisons. Include in the main
  text if space permits; otherwise use the online appendix.
- Figure 5: normal-quantile diagnostics for the actual studentized moment and
  its infeasible population-centered counterpart. Recommended online appendix.

Every figure is supplied as vector PDF, editable vector SVG and 450-dpi PNG.
The combined atlas gives complete captions. `figure_insertions.tex` provides
LaTeX figure environments; copy the selected environments into the manuscript
and place the `figures` directory alongside the main source.

## Reproduce the figures

Install the versions in `requirements.txt`, then run from this directory:

```sh
python code/make_growth_learning.py
python code/make_distributions.py
python code/make_paired.py
python code/build_atlas.py
```

The first three commands regenerate all figures and plotting-data CSV files.
The last compiles the atlas and requires `pdflatex`. The simulation itself is
reproducible from the separately supplied `TRIV_Rep_MNAR_Growth_Experiment.zip`.

## Reading the figures

- The law is fixed and correctly specified; the response fraction is 0.1.
  Increasing block sizes increases both labeled and unlabeled information.
- B0 is a shared baseline, plotted in both allocation panels where needed.
  It represents 1,000 datasets, not two independent baseline experiments.
- Both estimators use identical four-block observations within each
  replication. Different sample-size configurations use independent draws.
- Headline coverage and diameter retain failed fits and infinite sets.
  Bias and estimation diagnostics condition on successful fits: 987 at B0,
  1,000 elsewhere for each method.
- Pointwise Monte Carlo intervals quantify simulation uncertainty. Empirical
  quantiles describe variation between replications. Neither is a confidence
  interval for a real-world causal effect, and neither is a simultaneous band.
- Conditional evaluation-variance accuracy does not demonstrate unconditional
  variance accuracy over repeated nuisance training. Oracle centering in the
  diagnostic plot is never used by the feasible confidence sets.
- The largest equal allocation has 20.48 million records per block; the
  largest additional-training allocation has approximately 115.85 million
  records per training block and 20.48 million evaluation records. Multinomial
  sufficient-count sampling is not a row-processing scalability benchmark.
- These results support an attainable information sequence. They do not
  establish uniform validity, general superiority of joint estimation, or
  performance under arbitrary learned representations or misspecification.

## Allocation lookup

All figures use the identifiers below. Each of the three training blocks has
the indicated training count; the blocks remain independent.

| Cell | Records per training block | Evaluation records | Expected outcomes per training block | Expected evaluation outcomes |
|---|---:|---:|---:|---:|
| B0 | 20,000 | 20,000 | 2,000.0 | 2,000 |
| B1 | 80,000 | 80,000 | 8,000.0 | 8,000 |
| B2 | 320,000 | 320,000 | 32,000.0 | 32,000 |
| B3 | 1,280,000 | 1,280,000 | 128,000.0 | 128,000 |
| B4 | 5,120,000 | 5,120,000 | 512,000.0 | 512,000 |
| B5 | 20,480,000 | 20,480,000 | 2,048,000.0 | 2,048,000 |
| R1 | 113,137 | 80,000 | 11,313.7 | 8,000 |
| R2 | 640,000 | 320,000 | 64,000.0 | 32,000 |
| R3 | 3,620,387 | 1,280,000 | 362,038.7 | 128,000 |
| R4 | 20,480,000 | 5,120,000 | 2,048,000.0 | 512,000 |
| R5 | 115,852,375 | 20,480,000 | 11,585,237.5 | 2,048,000 |
