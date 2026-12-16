# Replication index

Extract the companion ZIP into an empty directory. All top-level paths below start there. The current manuscript, online appendix, bibliography and the scripts and inputs for the published figures are in the separate LaTeX project. The companion includes `technical_note.pdf`. Sections 2–3 of that note concern simultaneous coverage of the whole identified set. Online Appendix Theorem S5.17 concerns pointwise coverage for a compatible parameter value.

## Evidence by exhibit

In the table, **original** means `empirical_archive/original_replication.zip`, member root `TRIV_Rep_Unified_Paper/`. **Addendum** means `Triple_IV_JoE_Empirical_Replication.zip`, member root `Triple_IV_Empirical/`. Paths in either archive are relative to its member root. The addendum's `CLAIMS.csv` supplies the exact historical command, settings, input requirements and evidence status for each of its claims. Its `README.md` gives the execution commands. Earlier editorial previews are not included in the GitHub snapshot. For the expanded repository layout, use the [reproduction guide](../docs/REPRODUCE.md).

| Manuscript evidence | Programs and designs | Saved evidence and interpretation |
|---|---|---|
| §6.1, MAR at fixed outcome budget | Original `nonlinear/experiment.py`, `nonlinear/analyze.py`, `nonlinear/protocol.json` | `nonlinear/replications.csv.gz`, `nonlinear/summary.csv`. Rich-dictionary training compares N26/N27. Power compares scores on the same fitted instrument in N21 (proxy, .081 to .301) and N09 (conditional IV, .120 to .520). |
| §6.2, weak relevance and generated controls | Original `mc/simulation.py`, `mc/protocol.json`, `stage6/code/mar_study.py`, `next_study/protocol.json` | `mc/replications.csv.gz`, `stage6/results/mar_summary.csv`, `mar_paired.csv` and `mar_failures.csv` in the same directory. `empirical_archive/profile_path/` contains the separate profiled-fit implementation. |
| §6.3 and §S7.2, affine-shadow training variance, pooled recovery and new follow-up measurements | Original `stage6/code/mnar_study.py`, `revision_step6/count_normalized_inference.py`, `stage7/code/run_stage7.py`, `stage8/code/pooled_recovery.py`, `stage9/code/run_stage9.py` | Stages 7–9 each provide `results/rich_summary.csv` under the respective stage. Stage 7 holds the score fixed in R08/R10/R12 (.439–.477 versus .955–.961 coverage). Stage 8 retains every tested value in 14,000 draws, including one failed fit. Stage 9 R09 collects additional outcomes. |
| §6.3 and §S7.2, growth, outcome-free budget and paired selection | `empirical_archive/growth_experiment.zip` opens at `TRIV_Rep_MNAR_Growth_Experiment/`, with `PROTOCOL.md` and `code/run_experiment.py`. Addendum `stratified/run.py` and `alignment/experiment.py` each have a local `protocol.md`. | Growth `results/summary.csv` and `results/paired_comparisons.csv`. Addendum `stratified/results.csv` records the separate 160-replication budget design. `alignment/paired_contrasts.csv` and `alignment/replications.csv.gz` cover the selection design (mixed, 11.912 versus 8.327 standardized bias, 0/997 successful fits covered and 3/1,000 overall for both methods). `alignment/population_directions.csv` was specified before simulation. `alignment/population_score_check.csv` records the later population diagnostic. |
| §6.4, heterogeneous effects | `empirical_archive/heterogeneity/protocol.md`, `run.py` and `verify.py` in the same folder | `population_targets.csv`, `replications.csv` and `summary.csv` there distinguish coverage of the instrument-specific target from coverage of the ATE. |
| §6.5 and Table S7.7, Criteo | Original `application/run_criteo.py` and `application/protocol.json`. Addendum `real/criteo/analysis.py` and `recalculation/audit.py` | Original `application/summary.csv`; addendum `real/criteo/output/results.csv`, `real/criteo/output/paired.csv` and `recalculation/criteo_factorial.csv`. These records distinguish the original dictionary, the matched three-stratum comparison under artificial masking, and subsequent contrasts calculated from saved results. |
| §6.6, National JTPA | Addendum `real/jtpa/source/JTPA_Dogrulama.zip`, `real/jtpa/compare.py`, `real/common_target/check.py` | `real/jtpa/prior_core.csv` and `prior_split.csv` store the earlier offer-ITT estimates and split sensitivity. `real/jtpa/estimates.csv` stores the held-out comparisons. `real/common_target/results.csv` shows the three rules coincide under common site shares. |

## Archive coverage and verification

`empirical_archive/Extended_Results_Index.csv` records 35 saved files and their digests, with paths relative to the companion root. Growth tables are under `empirical_archive/growth_tables/`; the supporting figure archive `empirical_archive/additional_MNAR_figures.zip` opens at `TRIV_Rep_Additional_MNAR_Figures/`.

The previous delivery had 472 historical empirical members. The repaired delivery updates the Criteo score helper and adds three Stage 3 reference files. The nonlinear summary and its generator identify the reference direction for each alignment value. `empirical_archive/Delivered_Empirical_Members.sha256` lists the files in the repaired nested ZIP. Private editorial material and earlier manuscript drafts from the working archive were excluded. `empirical_archive/Original_Empirical_Members.sha256` identifies the retained members. `empirical_archive/Archive_Validation.json` gives the working archive and delivery digests. The growth and additional-figure ZIPs preserve the source archive bytes. The empirical addendum includes the same alignment labels and specifies the recorded assignment odds in the JTPA cohort.

Source microdata and row-level empirical caches must be obtained separately for rerunning the applications. Criteo uses the public Uplift Prediction release identified in original `application/download_metadata.json`. JTPA uses the [Upjohn National JTPA Study archive](https://www.upjohn.org/data-tools/employment-research-data-center/national-jtpa-study). The addendum's README records the data digests and working-directory instructions. A fresh full empirical execution is separate from verification of saved results.

To check integrity and reaggregate the archived diagnostics from the extracted companion directory, run:

```sh
shasum -a 256 -c MANIFEST.sha256
python3 audit/verify_empirical_package.py
unzip -q Triple_IV_JoE_Empirical_Replication.zip
(cd Triple_IV_Empirical && shasum -a 256 -c SHA256SUMS && python3 verify_claims.py)
```

## Replication corrections

See `REPAIR.md` for the public application and Stage 3 checks, the observed-data Stage 6 inversion, the nonlinear alignment field and the historical generated-control procedure.
