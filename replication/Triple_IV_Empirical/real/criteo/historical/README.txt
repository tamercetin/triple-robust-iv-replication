APPLICATION EXECUTION -- VERSION 0.6

Completed the unchanged v0.5 protocol. Its audit_only_this_stage flag describes
the historical v0.5 design stage; execution is authorized by the user's next-stage
request and recorded here without changing the frozen protocol bytes.

RESULTS
8 fits, no failures; 192 cells x 1000 remasks = 192000 method evaluations.
Bernstein empirical coverage 100% in every cell; intervals often wide.
Gaussian coverage 55.5%-96.4%; 1920 whole-line fallbacks retained.
Exact target: root of each fixed fitted finite-release moment, not causal truth.
Every q/zero-q pair holds its direction and bridge heads fixed.

REPRODUCE (from package root)
Obtain the publisher file using download_metadata.json and verify its SHA256.
python application/validate_pipeline.py
python application/validate_application.py
python application/run_criteo.py prepare --data /path/to/file.csv.gz --cache /path/to/private_cache
python application/run_criteo.py fit --cache /path/to/private_cache
python application/run_criteo.py evaluate --cache /path/to/private_cache
python application/analyze_results.py
python application/figures_tables.py
python build.py

Keep private_cache outside the distributable source package. Need roughly
2 GiB peak RAM in the recorded run and disk space for the public data/cache.
Timing is a single measured run, not a production benchmark.

FILES
protocol.json / protocol.sha256: original unchanged pre-experiment design.
implementation_specification.json: pre-fit resolution of numerical details.
run_criteo.py: data preparation, fitting and observed-label inference driver.
validate_pipeline.py / pipeline_validation.json: independent implementation checks.
fit_freeze.json / fit_coefficients.npz / feature_state.json: frozen model evidence.
fit_diagnostics.json / split_metadata.json: gate, labels and split provenance.
reference_diagnostics.csv: each root, slope, exact variance and moment diagnostics.
replications.csv.gz: every method/replication, including whole-line fallbacks.
summary.csv: all 192 cells; Wilson intervals, MC errors, all geometries.
paired_augmentation.csv: paired differences and finite-pair denominators.
label_counts.csv.gz: unique mask/outcome counts without method duplication.
evaluation_metadata.json: runtime, memory and real-data inference checks.
analyze_results.py / figures_tables.py: deterministic reporting and displays.
results_findings.tex: findings shared by manuscript and results report.
The v0.5 census, proof audit, inference kernel and enumeration checks are retained.

Criteo is the data publisher; its documented license is CC BY-NC-SA 4.0.
Raw records, evaluation labels and record-level predictions are not redistributed.
The package supplies fitted coefficients and aggregate/replication outputs;
reproduce from the pinned publisher data. No personal physical-user identifiers
are available in the public release.
