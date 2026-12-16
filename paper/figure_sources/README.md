# Supplementary figure reproduction

Run `python make_figures.py` in an environment with NumPy and Matplotlib.
The script reads `data/` and writes the five vector PDFs and PNG previews to
`../figures/`. It does not run a simulation or alter any archived result.

All PDF canvases are 6 inches wide. The smallest actual PDF text span is
9.3 pt; inclusion at 6 inches, or at 0.98 of a 6-inch text block, preserves
at least 9 pt. Every used font is embedded. Final PDF text bounds and font
checks are recorded in `figure_validation.json`. All five rendered previews
were inspected, including axis labels, legends, interval caps, infinity
entries, and extreme QQ order statistics.

## Exact source provenance

`archive_provenance.json` records the exact archive path, member path,
SHA-256, and successful byte-for-byte comparison for every input used.
The figure-specific transformations and denominators are recorded in
`figure_provenance.json`. The following paths are relative to the full package
root. Historical `work_appendix_final/` prefixes in the provenance record
refer to the original working directory, not an additional required folder.

- `empirical_archive/additional_MNAR_figures.zip`, root
  `TRIV_Rep_Additional_MNAR_Figures/`:
  - `plot_data/fig05_normal_quantiles.csv`
  - `plot_data/fig03_fig05_audit.json`
  - `data/paired_comparisons.csv`
- `empirical_archive/original_replication.zip`, root
  `TRIV_Rep_Unified_Paper/`:
  - `stage6/results/mnar_summary.csv`
  - `stage8/results/rich_summary.csv`
  - `stage8/results/projection_summary.csv`

## Figure content and preserved qualifications

- `mnar_score_qq.pdf`: all 11,948 archived order statistics at B0, B3, and
  R5, with the archived common axes. The lower row changes both bias
  centering and variance normalization. Successful-fit counts are 987 per
  method at B0 and 1000 at B3/R5; failures remain in unconditional summaries.
- `joint_budget_diagnostics.pdf`: original MNAR joint-estimator budget
  comparisons R14/R06/R13 and R23/R06/R24. Coverage uses all 1000
  replications with Wilson intervals. Drift RMS and mean variance ratios
  use successful fits. RMS is reconstructed exactly as
  `sqrt(mean**2 + (n-1)/n * sample_sd**2)`; no RMS interval is implied.
- `pooled_recovery_comparison.pdf`: seven cells and three methods, with
  unconditional coverage and required-check failure frequencies and Wilson intervals.
  Failed fits include the stipulated numerical and statistical admissibility
  checks, including the slope-strength check; they are not all solver failures.
  The bottom panel is a table of unconditional median diameters, retaining
  infinity. R19 violates exclusion. The omitted finite-bias procedure's
  full-space returns remain disclosed in the manuscript caption.
- `mnar_paired_comparison.pdf`: all eleven joint-minus-sequential paired
  comparisons. Coverage uses all 1000 pairs; width uses common finite
  pairs (987 at B0, 1000 elsewhere). Width differences and their MCSE
  intervals are multiplied by 1000. Intervals use 1.959963984540054 MCSE.
- `projection_comparison.pdf`: all fifteen adaptive-cap frequencies with
  Wilson intervals and P15 mean widths with MCSE intervals. Every method
  has whole-set containment in 100/100 replications separately in each
  cell; cells are not pooled as a common-law binomial sample. All P01-P14
  mean widths equal 3 and are stated in the caption rather than replotted.

The authoritative final S7 captions are in `online_appendix_revised.tex` at
the package root. Their axis units, intervals and denominators remain unchanged. The pooled-recovery panel now says Required-check failures; the caption explicitly includes statistical admissibility checks. Main Figures 3 and 7 are reproducible vector exports under vector_reexport/.

The `--only pooled_recovery_comparison` argument regenerates just that figure.
Main Figures 3 and 7 have separate exact-data vector re-export code and input
provenance in `vector_reexport/`; see its README.txt.
