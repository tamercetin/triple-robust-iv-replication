MAIN FIGURES 4--6: FINAL TYPOGRAPHY REVISION

Purpose
-------
These three main-paper figures are redrawn solely to enlarge their labels and
annotations at the final manuscript inclusion width. No experiment was run,
no estimator was refitted, and no empirical result was altered.

Reproduction
------------
From any working directory:
  python3 /path/to/main_figure_sources/make_main_figures.py
  python3 /path/to/main_figure_sources/verify_main_figures.py

Requirements: Python 3, numpy, pandas, matplotlib, PyMuPDF.
The first command writes ../figures/fig01_inference.pdf,
../figures/fig02_learning.pdf, and ../figures/fig03_distributions.pdf,
plus inspection PNGs in previews/. The second command records the source
hash checks, PDF geometry, font sizes, and plotting-record counts in
verification.json. Run the main package's build_all.sh afterward.

Preserved numerical content
---------------------------
The data/ files are byte-identical to the original plotting records in
empirical_archive/additional_MNAR_figures.zip. input_provenance.json supplies
the exact original archive member, size, and SHA256 for each input. The three
original plotting scripts are retained unchanged in original_code/ for audit.

Figure 4 uses the original 24 plotting rows: six configurations per allocation
and method, with the shared B0 baseline retained in both columns. Coverage,
Wilson intervals, RMS bias, delta-method intervals, unconditional median
diameters, x-values, axis limits, and line/marker identities are preserved.

Figure 5 uses the original 108 plotting rows, preserving all six metric
definitions, the two allocation rules, method-specific versus shared fits,
RMS values, interval endpoints, and scales. Shared-fit curves remain plotted
once per allocation.

Figure 6 uses 43,948 original metric/observation rows, 44 original quantile rows,
and 17,644 original density-grid rows. It reads the stored Scott-rule density
ordinates and half-heights directly; it does not recompute a density, quantile,
or tail value. Every original tail mark, median, fifth/ninety-fifth percentile,
axis limit, and denominator is preserved.

Typography and layout changes
-----------------------------
All ordinary base text is at least 11.4 points on a 7.2-inch source canvas,
which is approximately 9.31 points when included at 0.98 of a 432-point text
width. Mathematical subscripts, superscripts, and accents are naturally smaller.
Labels are wrapped where needed. The six Figure 4 x-tick labels are rotated
35 degrees to avoid collisions. Notes in Figure 6 are wrapped into three lines.
Canvases are 7.2 x 7.4, 7.2 x 6.3, and 7.2 x 6.9 inches, respectively.
No plot data, uncertainty definition, statistical conditioning, or empirical
interpretation changed. The manuscript captions are unchanged.

Verification
------------
The inputs pass byte-count and SHA256 checks against their archived originals.
The PDF text bounding boxes remain inside each source canvas. Standalone
rendering was inspected for overlapping labels and clipping; the assembled
main PDF must also be inspected after compilation to confirm page placement.
