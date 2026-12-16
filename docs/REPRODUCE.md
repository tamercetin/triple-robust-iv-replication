# Reproducing the results

Use Python 3.12. Install the versions in the repository's requirements file for the tested core rerun; study-specific historical settings are also retained. Fix BLAS thread counts (e.g. OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1) when comparing Monte Carlo results. Run historical commands in copies, not over the saved reference results.

## Where old archive paths live in this repository

| In the original companion index | Extracted repository directory |
| --- | --- |
| empirical_archive/original_replication.zip | replication/TRIV_Rep_Unified_Paper/ |
| Triple_IV_JoE_Empirical_Replication.zip | replication/Triple_IV_Empirical/ |
| empirical_archive/growth_experiment.zip | replication/TRIV_Rep_MNAR_Growth_Experiment/ |
| empirical_archive/additional_MNAR_figures.zip | replication/TRIV_Rep_Additional_MNAR_Figures/ |
| Heterogeneity, extended tables, and profiled fit | replication/empirical_archive/ |
| Historical penalty and population sensitivity checks | replication/sensitivity_checks/ |

Archive-level verifiers requiring the original nested ZIP layout refer to the source companion, not this expanded layout. The source ZIP checksums are in SOURCE_ARCHIVES.sha256; FILES.sha256 verifies the expanded repository. Older editorial preview PDFs and a duplicate manuscript-side copy of the empirical addendum were omitted. The repository retains the final companion's code and results for that addendum.

## Selected entry points

| Exhibit | Working directory | Commands |
| --- | --- | --- |
| Main §6.1, MAR fixed-budget power | replication/TRIV_Rep_Unified_Paper | `python nonlinear/experiment.py --workers 4`, then `python nonlinear/analyze.py` |
| Main §6.2 and appendix, generated controls and weak relevance | replication/TRIV_Rep_Unified_Paper | See mc/protocol.json, stage6/code/mar_study.py, and the companion index |
| Main §6.3, MNAR comparisons | replication/TRIV_Rep_Unified_Paper | `python stage7/code/run_stage7.py rich --workers 6`; later Stages 8 and 9 have their own rich runners and protocols |
| Main §6.3, paired selection | replication/Triple_IV_Empirical/alignment | `python experiment.py run`, then `python summarize.py` and `python verify.py` |
| Main §6.3, fixed-law growth | replication/TRIV_Rep_MNAR_Growth_Experiment | `python code/run_experiment.py --run --workers 4`, then `python code/analyze_results.py` |
| Main §6.4, heterogeneous effects | Repository root | `bash scripts/replicate.sh heterogeneity` |
| Main and supplementary figures | paper | See main_figure_sources/README.txt and figure_sources/README.md; after editing, use build_pair.sh, also used in a scratch copy by the root paper command. The distributed 69/116-page reading PDFs are a separate version. |

The first two paper PDFs should stay together under the supplied filenames to preserve their relative PDF links. The archive index includes the precise output files, denominators and interpretation. Full-space returns, failed required checks, and finite-pair comparisons must not be silently dropped.
