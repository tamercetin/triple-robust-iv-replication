# Replication corrections

## Rebuilding the earlier Criteo and Stage 3 repair

Use the `Triple_IV_JoE_Replication_Companion.zip` whose nested
`empirical_archive/original_replication.zip` has SHA-256
`0e57cba314405b55fd1c16efcd5f9d34a154347fc30e753b2c19d550ff416af7`.
The source overlay contains the helper patch, three Stage 3 files, and a build script. From the extracted overlay, with Python 3.11+ and Git on PATH:

```sh
python3 repack.py /path/to/Triple_IV_JoE_Replication_Companion.zip Triple_IV_JoE_Replication_Companion_revised.zip
```

The command writes a **new** outer ZIP. It patches the `triv_sieve.py` in
the top directory of the nested original archive. It puts the Stage 3
files under `TRIV_Rep_Unified_Paper/integration/reference_checks/stage3/`,
the path cited in the online appendix. The verifier imports its sibling
`code/stage3_inference.py`. That dependency is byte-identical to the
copy already in `mnar/development_sources/stage3/code/`. The JSON is
the archived reference output. The build refreshes the companion index,
archive validation, delivered-member digest list, empirical audit, and
outer manifest. The original-member digest list remains a provenance
record of the historical delivery. That overlay produces the earlier repair. The present edition also documents JTPA assignment odds in the application README and appends `alignment_reference` to the nonlinear summary in both archives. The summary generators export the same labels.

## Verifying a clean extraction

Extract the new companion into an empty directory. At its root run:

```sh
sha256sum -c MANIFEST.sha256
unzip -q empirical_archive/original_replication.zip
sha256sum -c empirical_archive/Delivered_Empirical_Members.sha256
cd TRIV_Rep_Unified_Paper
python3 integration/reference_checks/stage3/code/verify_stage3.py
```

On macOS use `shasum -a 256 -c` in place of `sha256sum -c`. The Stage 3
calculation has 68 deterministic finite-law checks. It rewrites its
working copy of the JSON; compare field values to the archived reference
allowing for floating-point precision.

**Criteo historical 192-configuration study.** From that same
`TRIV_Rep_Unified_Paper/` directory, with the pinned public release
specified in `application/download_metadata.json`, run:

```sh
python3 application/validate_application.py
python3 application/run_criteo.py prepare --data /path/to/criteo.csv.gz --cache /path/to/private_cache
python3 application/run_criteo.py fit --cache /path/to/private_cache
python3 application/run_criteo.py evaluate --cache /path/to/private_cache
```

With an existing verified cache and matching frozen fits, run the
`evaluate` step directly. On draw zero it checks two configurations in
each of six mask settings against the direct row-by-row score. A full
run uses 1,000 masks and writes 192,000 method records. Run it in a
working extraction since it writes the reproduction outputs. The
separate recovery-cost weighting comparison in the empirical addendum
has its own code and results.

**Stage 6 MNAR.** The observed-data confidence-set entry point is
`revision_step6/count_normalized_inference.py`, function `invert_fitted`.
The historical variance-at-the-true-effect branch is retained as a replay
diagnostic. From the nested project root, `python3 revision_step6/replay_stage6_guard.py`
reconstructs the archived comparison using the observable guard.

**Stage 6 generated controls under MAR.** The published historical
simulation uses `stage6/code/mar_study.py` and its imported
`historical/growing/code/regularized_triv.py` routines. In the **outer**
companion, `empirical_archive/profile_path/fit.py` implements the later
constructive five-block estimator, including the additional Gram and
calibration-Jacobian checks and coordinatewise derivative clipping.
From the outer companion root, use
`(cd empirical_archive/profile_path && python3 verify.py)` for its
matched-equation validation.

**Nonlinear MAR alignment.** In `nonlinear/summary.csv`, `mean_alignment`
averages the squared cosines recorded in `nonlinear/replications.csv.gz`
against the unit direction of the unscaled projected treatment signal.
At positive strength this is the population instrument direction. At
zero strength (N00, N01, N06, N07, N12, N13, N18, N19) it is the
prespecified local-alternative direction. The population instrument then
equals zero and has no normalized direction. The paired alignment
differences use the same reference. In both copies of the summary,
`alignment_reference` records `local_alternative_direction` at zero
strength and `population_instrument_direction` at positive strength. The published alignment figure
uses strength 3.

## Linked JTPA cohort and additional application files

The JTPA analysis excludes JC (Jersey City), OH (Marion), and MT
(Butte) to match the 18-month evaluation's historical nonresponse
comparison. Among the 5,892 linked adult women, the recorded treatment-to-control
odds are 2:1 for 5,621, 3:1 for 202, and 6:1 for 69. These counts use
`ratio` in the Upjohn first-follow-up header `head_fp1.dta`, merged on
`recid` with the baseline roster and the edited earnings file. The
primary estimates use common site shares and do not adjust for
individual assignment odds within sites.

Supply the separate `JoE_Referee_Sensitivity_Checks.zip` and the
instrument-selection archive alongside this companion when distributing
the manuscript. In the reviewed instrument-selection archive,
`Triple_IV_ReStat_Arac_Secimi.zip`, the Oregon analysis and table data
are under `oregon/source/Triple_IV_Oregon_MTO.zip`. The Rwanda results
and code are `rwanda/prior/results.csv` and `rwanda/prior/analyze.py`.
