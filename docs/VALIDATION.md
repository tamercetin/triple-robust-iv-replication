# Validation of this snapshot

- The empirical addendum's original `verify_claims.py` passed. It checked source fingerprints and archived MAR/MNAR diagnostics, Criteo tables, and the National JTPA results and common-target comparisons.
- The heterogeneous-effects simulation in §6.4 was regenerated in a clean temporary directory. All 12,000 method-by-law-by-replication rows, six summary rows, and six population-target rows matched the saved numeric values (relative tolerance 1e-10, absolute tolerance 1e-12). Text-level float formatting may differ.
- The repository does not represent a fresh run of every historical simulation. Neither empirical analysis was re-estimated from source microdata.
- The source ZIP contained an unclosed proof environment in the main text. It is now closed after the proof. The appendix's bibliography and missing internal reference targets were restored from the matching compact proof-link draft. No estimator code, numeric result, or mathematical proof text was changed for these typesetting repairs.
- The snapshot is not certified to match the exact version uploaded to the journal; the fingerprints in SOURCE_ARCHIVES.sha256 identify the upstream replication and manuscript archives.

- The corrected LaTeX source rebuilt the manuscript, appendix, and technical note in a clean working directory. The bundled link checker passed. These freshly built PDFs and reference maps are included.

- Private file locators in four documentation and audit-metadata files were replaced with neutral labels or a bundled relative link. Source archive fingerprints remain unchanged; delivered-member hashes record the edited files. The manuscript disclosures, model code, results and frozen scripts and original execution logs were retained.
- The empirical addendum delivery manifest no longer lists three older editorial preview files omitted from the repository. The original source manifest and archive fingerprints remain available.
