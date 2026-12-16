"""Apply the empirical update without altering any theorem or proof block."""
from pathlib import Path
import shutil,re,json
R=Path(__file__).resolve().parents[2];audit=R/'stage6/audit'
for name in ['manuscript.tex','supplement.tex','README.txt','claim_map.csv']:
 p=audit/('pre_stage6_'+name)
 if not p.exists():shutil.copyfile(R/name,p)
s=(audit/'pre_stage6_manuscript.tex').read_text()
s=s.replace('MNAR empirical validation remains a separate, unexecuted study.','A further 396,500 frozen method evaluations expose remaining finite-sample drift in the implemented MNAR score and severe conservatism of confidence projection; all failures and comparator outcomes are retained.')
s=s.replace('The empirical evidence below concerns the completed MAR and representation\nstudies; the MNAR theory has deterministic verification but awaits its\nprespecified empirical extension.','The empirical evidence includes the frozen MAR and MNAR extension. It distinguishes the conditional mathematical guarantees from the finite-sample behavior of the specified implementations: normalized training drift causes substantial MNAR undercoverage, and finite-sample projection is generally uninformative at the tested budgets.')
s=s.replace('The completed controlled studies use MAR labels. They separate nuisance robustness from nonlinear moment learning; the earlier representation experiments are also retained. They do not validate the new MNAR learner or its efficiency claims. No MNAR Monte Carlo or real-data causal result is asserted in this edition.','The earlier controlled studies use MAR labels and separate nuisance robustness from nonlinear moment learning. The frozen extension in Section~\\ref{sec:stage6_main} adds growing-system MAR and structured-MNAR experiments. Neither study establishes empirical attainment of the model-specific semiparametric efficiency bounds; no new real-data causal effect is asserted.')
s=s.replace('\\section{Discussion}\\label{sec:discussion}','\\input{stage6/main_empirical}\n\n\\section{Discussion}\\label{sec:discussion}')
a=s.index('The next empirical study is specified separately');b=s.index('The results concern a constant structural effect',a)
s=s[:a]+'''The frozen extension is now complete. Its negative results are part of the
methodological assessment: evaluation-variance consistency alone does not
remove fitted-score drift, while finite-sample outer coverage alone does
not imply useful precision. The implemented joint MNAR learner does not
meet nominal coverage in the primary grid. The near-full-space projections
also leave a substantial practical precision gap. A further implementation
must control the complete training contribution and regularization bias,
and sharpen the compatible-law confidence region, before making a broad
empirical reliability or superiority claim. These requirements do not alter
the original causal target or the stated identifying information.\n\n'''+s[b:]
(R/'manuscript.tex').write_text(s)
s=(audit/'pre_stage6_supplement.tex').read_text();a=s.index('\\noindent This supplement');b=s.index('\\tableofcontents',a)
s=s[:a]+'''\\noindent This integrated supplement retains all MAR and structured-MNAR identification, learning, regular and weak inference, efficiency, and sensitivity results, with their full proofs. Edition 2.1, 6 October 2026, adds the complete frozen Stage-6 empirical validation. Scientific failures, confidence-set geometry, actual labels, and archive-recovery provenance are explicit. The main paper and supplement are generated from the same source package.\n'''+s[b:]
s=s.replace('No new simulation was run to select a favorable result during preparation of the unified paper.','The earlier experiments remain separate from the newly executed, frozen Stage-6 studies. No new simulation was run to select a favorable result.')
s=s.replace("The source package's empirical-preservation manifest checks every retained experimental file against the preceding completed version.","The current recovery audit distinguishes verified original bytes, deterministic reconstruction, and unavailable legacy metadata; see Section~\\ref{sec:stage6_results}.")
s=s.replace('\\bibliography{references}','\\input{stage6/empirical_supplement}\n\\bibliography{references}')
(R/'supplement.tex').write_text(s)
p=R/'mnar/integration_notes.tex';s=p.read_text();a=s.index('\\section{Empirical return and completeness record}')
s=s[:a]+r'''\section{Empirical return and completeness record}\label{sec:empirical_return}
The empirical return is completed in Sections~\ref{sec:stage6_design}--\ref{sec:stage6_results}. The preceding MAR protocol retains its 42 cells, six methods, and 1,000 replications per cell. A separately frozen MNAR amendment supplies 24 rich-law cells and 15 projection cells. Results retain failures, unmatched oracle diagnostics, all set geometries, and the distinction between point coverage and whole-set containment. The earlier public-release masking study remains conditional; no auxiliary shadow channel is imputed to those records.

The integration preserves all 58 pre-MNAR statements and all 61 numbered MNAR results, plus six main-text synthesis statements, their assumptions, examples, vector diagrams, and source comparisons. There are 119 full proofs. Stage-6 source recovery and the preservation audit are recorded separately. Original invalid identification, marginal-propensity MNAR, universal encoder-recovery, and unrestricted union-efficiency claims remain superseded. Empirical results do not replace any theorem assumption.
'''
p.write_text(s)
print('Empirical integration applied; theorem/proof text unedited.')
