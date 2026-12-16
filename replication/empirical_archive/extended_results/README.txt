EMPIRICAL APPENDIX REDUCTION: LOSSLESS SOURCE / TABLE ARCHIVE

S10_original.tex and S11_original.tex preserve the complete preceding protocols,
interpretation, commands, archive-recovery narrative and all displayed numbers.
Every S11 longtable is separately preserved as a TeX fragment and a CSV. CSV
values are verbatim source cells (including LaTeX markup), not recalculated
statistics. Column names and companion TeX headers identify each metric.
reduction_verification.json identifies source lines, column names, row counts
and source hashes. Every CSV was read back and compared cell-for-cell.

The archived tables preserve 252 MAR, 122 original joint-MNAR and 124 affine-
comparison method rows, including all-cell coverage/fallback matrices. The
revised appendix PDF contains selected diagnostics rather than these exhaustive
matrices. Every archived pair was compared with its original source entry. Distinct
studies retain their own replications and cannot be treated as paired.
MAR/original-MNAR finite widths condition on bounded nonempty sets; affine
widths are unconditional medians, including infinity. Failed fits remain
in unconditional coverage denominators. No simulation or fit was rerun.

Original frozen records and executable empirical code remain in the separately
bundled replication archive at their existing stage6/, stage7/, stage8/,
nonlinear/ and application/ paths. These CSV extracts supplement that archive;
they do not replace replication-level records or their provenance ledgers.

REGENERATE THE EMPIRICAL REDUCTION
From this directory, run:
  python reduce_empirical.py
It reads the immutable S10_original.tex and S11_original.tex in this directory
and writes reconstructed chunks to regenerated/S10.tex and regenerated/S11.tex.
Verification reports, CSVs and intermediate archived fragments are written only
inside regenerated/. No current manuscript source or archived original is
overwritten. The generation helper inside regenerated/archive/ is an internal
copy; rerun only the top-level command above.
