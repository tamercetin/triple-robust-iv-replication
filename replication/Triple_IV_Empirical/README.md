# Triple IV empirical revision for Journal of Econometrics

The seven-block LaTeX placement file and its integrated copy are the editorial baseline. The new incremental sheet is in `preview/Triple_IV_JoE_Empirical_Revision.tex`. Copy individual NEW passages using their exact OLD text or unique anchor. The two conditional passages are already present in the integrated copy. The existing §6.1 power passage, §6.3 instrument-choice passage and S7.2.6 table are used once. The two preview PDFs were compiled on disposable copies with the author's build_pair.sh; the external label tables and bibliographies converged. See validation/build_check.json.

## Evidence index

Open **CLAIMS.csv** first. It maps each empirical comparison used in the revision to its command, saved output, design, execution status and input requirements. The first two entries refer to theoretical claims in the paper. **SOURCE_MEMBERS.csv** records original member names, byte lengths and SHA-256 digests. The delivered_bytes and delivered_sha256 columns give the updated size and digest for files revised after extraction. **ORIGINS.csv** identifies the archives. **SOURCE_MATCHES.csv** documents independent matches to the compact source archive and between the historical application and the held-out replication. Identical files are kept in both layouts only where an original analysis or its provenance uses that layout. SHA256SUMS covers the delivery itself, excluding the hash list.

**What was checked for this delivery.** No estimator, data preparation, simulation, random seed or new mask was run. The checks read stored replication rows, aggregates, source files and freezes. They also compare the two original affine intercepts and slopes within each draw, identify the three full-line failures in the alignment experiment, and verify the same-target identities across all JTPA splits. Code in the source folders is unmodified. The verifier at the bundle root and the manifests were written for this delivery. Historical feasibility replays and retrospective SE calculations are labeled separately from original runs.

From the extracted bundle root, verify without microdata (Python standard library):
```sh
python3 verify_claims.py
shasum -a 256 -c SHA256SUMS
```
The recorded verification output is in `validation/verified_claims.txt`.

## Source commands and inputs

The commands below document how to reproduce **earlier** analyses if desired. Run them in a separate copy because historical programs write their own result files. Historical environment metadata and dependencies accompany each study. NumPy, SciPy and pandas are used across the experiments. The archived JTPA full-cohort program also uses scikit-learn. No external data are needed to check the tables using verify_claims.py.

| Evidence | Working directory | Reproduction command and source of configuration |
|---|---|---|
| Paired MAR power | original | `python nonlinear/experiment.py --workers 4`, then `python nonlinear/analyze.py`. Nonlinear protocol.json and its hash fix 1,000 repetitions and seed 2026100531. N21 is the proxy design, N09 is the conditional-IV design. The original execution feeds identical log features, augmentation-training, bridge and evaluation records into the paired estimators. |
| Affine MNAR training variance | original | `python stage7/code/run_stage7.py rich --workers 6`, then `python stage7/code/analyze_stage7.py`. Protocols and freezes in stage7 and stage6; W/J/H/E are independent. The archived data-only feasibility replay in stage7/audit/feasibility_replay.json reproduced all 124,000 sets on the same 24,000 datasets. stage7/code/audit_feasibility.py and repaired_mnar_feasible.py document that check. |
| MNAR instrument selection | alignment | `python experiment.py run`, `python summarize.py`, `python verify.py`. Protocol, seed, split, population oracle and fixed ridge penalty precede the run. population_score_check.csv is a retrospective deterministic verification. |
| Bias-allowing sets; additional measurement | original | `python stage8/code/run_stage8.py rich --workers 6` for pooled recovery; `python stage9/code/run_stage9.py rich --workers 6` for the randomized follow-up. Stage-specific protocols, hashes, saved consolidated outcomes and execution records included. R09 in **Stage 9** requires new outcome measurements. |
| Fixed-law growth and stratified, fixed-respondent-budget comparisons | growth and stratified, respectively | Growth: `python code/run_experiment.py --run --workers 4`, then `python code/analyze_results.py`. Stratified: `python run.py`, then `python summarize.py`. Historical reports, source protocols and consolidated CSVs distinguish these two designs from the 1,000-seed paired rotation. |
| Wide-dictionary historical advertising study | original | See application/README.txt, protocol.json, split_metadata.json and evaluation_metadata.json. Run application/run_criteo.py with the prepare, fit and evaluate stages followed by application/analyze_results.py. The per-remask file contains method-level aggregates. |
| Three-stratum Criteo comparison | real/criteo | `python prepare.py --data /path/to/criteo.csv.gz --cache /private/cache`, `python analysis.py --cache /private/cache --out /tmp/criteo_output both`, `python verify.py --out /tmp/criteo_output`. The earlier fitted parameters and split are in frozen/. The new choice protocol and pre-reference checkpoints are in protocol.md and output/. |
| Previous full-cohort and fold-sensitive JTPA estimates | real/jtpa/source | Unzip JTPA_Dogrulama.zip in a working copy. Run `python validate.py /path/to/Upjohn.zip` and `python validate.py /path/to/Upjohn.zip --repeat`. The original aggregate results and execution logs are inside the same ZIP. The unchanged jtpa/collect_prior.py also extracts the published rows without raw data. |
| Held-out JTPA offer ITT and common site target | real | `python jtpa/compare.py /path/to/Upjohn.zip --out /tmp/jtpa_output`; `python common_target/check.py /path/to/Upjohn.zip --out /tmp/jtpa_output/standardized.csv`. Protocol and split seeds 416, 510 and 521 are archived. common_target/check.py uses the earlier estimates.csv for its equality check. |
| Criteo percentage changes | recalculation | audit.py reads two exact CSV members of the historical selection ZIP. The commands below assemble just those two members from the distributed copies and run the original reporting script. |

```sh
# Start at the bundle root. zip and python are sufficient.
(cd real && zip -q /tmp/triple_iv_recalc_inputs.zip criteo/output/results.csv criteo/historical/paired_augmentation.csv)
python recalculation/audit.py /tmp/triple_iv_recalc_inputs.zip
```

## Access and interpretation

Criteo source SHA-256 is 2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc. Prior Upjohn ZIP SHA-256 is 3607617e265ec3eac11436f3f19a25e43e3ecf53ba6de6b98a9dede53cc3a76b. The release, individual job-training records, private feature/label caches and row-level predictions are outside the delivery. The exact source files are required for re-estimation on either application. Code, protocols, split definitions, original aggregate results, eligible fitted coefficients and the simulation replication outputs are included. The empirical sources provide executed-output and freeze evidence; they do not supply an external time-stamped registry or an immutable OS command history for every individual process. Commands here are reproducible entry points. Intermediate batches, reports for unrelated applications and the unedited master source package are outside this empirical addendum.

Under Criteo's known artificial MAR law, SE and widths describe mask randomness on fixed released rows and frozen fits. Each fitted instrument has its own complete-record reference. The three-stratum comparison is separate from both the historical wide dictionary and MNAR shadow recovery. In JTPA, natural survey response determines which values of the same administrative earnings measure are hidden. The comparison estimates offer contrasts for the linked sample. Once site shares agree, equality follows by construction. Both applications leave the relative performance of joint selection for a common effect under natural MNAR recording open.
