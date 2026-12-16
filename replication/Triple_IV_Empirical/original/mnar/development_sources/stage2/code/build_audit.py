"""Build reproducibility and completion records without changing prior work."""
from pathlib import Path
import csv, hashlib, json, re
import numpy, scipy

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT.parents[1]
AUDIT=ROOT/'audit'; AUDIT.mkdir(exist_ok=True)
prior=WORK/'mnar_extension_20261006/package/audit/empirical_return.json'
expected=json.loads(prior.read_text())
study=WORK/'work_v10/TRIV_Rep_Unified_Paper/next_study'
for name, digest in expected['files'].items():
    actual=hashlib.sha256((study/name).read_bytes()).hexdigest()
    assert actual==digest, f'Frozen empirical file changed: {name}'
(AUDIT/'empirical_return.json').write_text(json.dumps(expected,indent=2)+'\n')

results=json.loads((AUDIT/'stage2_verification.json').read_text())
assert results['all_pass'] and results['number_of_checks']==100
source=ROOT/'TRIV_Rep_MNAR_Stage2.tex'
label_records=[
 ('prop:leak','Nonunique-weight leakage and dual drift','Calibration and integrability; recoverability for cancellation','Exact identity; counterexample retained'),
 ('prop:measurement','Affine raw measurement and retained anchor','Shadow exclusion, nonzero measurement slope, bounded moments','Recoverable dictionary; no full selection identification'),
 ('lem:conc','Budget-correct matrix concentration','Frozen bounded features and stable Grams; iid rows','Separate full-row and selected-row rates'),
 ('thm:weight','Constrained calibration learning','Declared box, norm transfer, variational source and approximation','Calibration residual and strong error, with optimization tolerance'),
 ('prop:target','Joint projection target','Fixed finite operator and coefficient metric','Kernel projection and relevance identity'),
 ('thm:joint','Joint perturbation and source bounds','Operator/right-side perturbations; explicit source exponent','Strong and residual bounds; solver-gap transfer'),
 ('cor:fullres','Full conditional-moment errors','Critic approximation control','Causal and recovery residual rates'),
 ('lem:ymoment','Outcome moments through a nontrue calibrator','Recoverable dictionary and independent head block','Calibration-to-outcome-moment transfer'),
 ('thm:head','Paired bridge-head learning','Same projection map; head source and approximation','Combined bridge error, without a full treatment bridge'),
 ('thm:combined','Coupled score remainder','Recoverable class and exact comparison calibrator','Two-product bound; leakage retained outside class'),
 ('cor:growing','Attainable growing-class regime','Uniform constants, source exponents one half, specified tuning','Remainder order delta^(3/2); not a CLT or efficiency theorem'),
 ('lem:encoder','Feature perturbation and refitting','L2 feature errors and common Gram floor','Finite-feature operator stability; not universal latent recovery'),
]
aux=(ROOT/'TRIV_Rep_MNAR_Stage2.aux').read_text()
with (AUDIT/'proof_register.csv').open('w',newline='') as f:
    writer=csv.writer(f); writer.writerow(['number','label','result','assumptions','established_scope'])
    for label,title,assumptions,scope in label_records:
        match=re.search(r'\\newlabel\{'+re.escape(label)+r'\}\{\{(\d+)\}',aux)
        assert match,label
        writer.writerow([match.group(1),label,title,assumptions,scope])

identities={
 'stage1':{'library_file_id':'libfile_216a675d7a6c8191a41f44ab3a1bbe27',
           'file_id':'file_0000000024688230bd9bc1131ac8f6b1',
           'name':'TRIV_Rep_MNAR_Stage1.pdf','read_current_on_utc':'2026-10-06'},
 'original_figure_reference':{'library_file_id':'libfile_1c52d0441fe0819192c5dd68a2cab137',
                              'name':'Triple_Robust_Instrumental_Variable_Estimation(1).pdf',
                              'pages':[6,53]},
 'local_stage1_tex_sha256':hashlib.sha256((WORK/'mnar_extension_20261006/package/TRIV_Rep_MNAR_Stage1.tex').read_bytes()).hexdigest(),
 'stage2_tex_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'libraries':{'numpy':numpy.__version__,'scipy':scipy.__version__},
 'literature_primary_urls':[
   'https://arxiv.org/abs/2006.07201','https://arxiv.org/abs/2208.08291',
   'https://arxiv.org/abs/2307.13793','https://doi.org/10.1093/jrsssb/qkad047',
   'https://proceedings.mlr.press/v235/li24bu.html'],
 'literature_scope':'Targeted comparator/source check, not an exhaustive novelty certification',
}
(AUDIT/'source_record.json').write_text(json.dumps(identities,indent=2)+'\n')
status={
 'stage':2,'status':'Completed for the explicitly stated bounded-sieve, recoverable-class model',
 'formal_results':len(label_records),'numerical_checks':results['number_of_checks'],
 'theory_completed':['implementable positive calibration QP','joint direction/recovery projection',
 'paired bridge-head learners','finite-sample deterministic bounds','bounded-feature probability bounds',
 'separate full/selected budgets','source/critic/approximation/optimization accounting',
 'representation/refitting bounds','explicit growing-stratum family','nonidentified-weight leakage correction'],
 'subsequent_stages':['3: influence expansion, regular inference, variance and canonical gradient',
 '4: weak-identification, partial-identification and sensitivity coverage',
 '5: integrate proved results into the manuscript and supplement',
 '6: return to empirical validation; old frozen protocol plus separate MNAR amendment'],
 'not_claimed':['unrestricted MNAR identification','arbitrary-dependence inference',
 'universal SSL latent recovery','unknown-smoothness adaptive rates','union efficiency',
 'new Monte Carlo evidence','JMLR acceptance or certified literature uniqueness'],
 'existing_manuscripts_modified':False,'frozen_study_modified_or_executed':False,
}
(AUDIT/'completion_record.json').write_text(json.dumps(status,indent=2)+'\n')
(ROOT/'README.txt').write_text('''TRIV-Rep structured MNAR: Stage 2 (6 October 2026 UTC)

Main deliverable: TRIV_Rep_MNAR_Stage2.pdf
Formal results: 12. Numerical checks: 100, all passed.

Contents
  TRIV_Rep_MNAR_Stage2.tex       complete note source and proofs
  figures/                     editable TikZ, vector PDFs and SVG exports
  code/mnar_learners.py         reusable finite-dictionary estimators
  code/verify_stage2.py         algebra checks and one fixed-seed smoke run
  code/build_audit.py           provenance/completion records in the source workspace
  audit/                       proof register, verification, scope, and empirical return

To run the reusable verification from this directory:
  python3 code/verify_stage2.py
Requires Python 3, numpy, and scipy. The script uses seed 20261006 without seed
selection. No confidence coverage or empirical superiority is assessed.

To compile figures (TeX Live with TikZ, standalone, and Latin Modern):
  cd figures
  pdflatex causal_atlas.tex
  pdflatex observation_atlas.tex
  pdflatex learning_architecture.tex
  cd ..
  pdflatex TRIV_Rep_MNAR_Stage2.tex
  pdflatex TRIV_Rep_MNAR_Stage2.tex
  pdflatex TRIV_Rep_MNAR_Stage2.tex

build_audit.py checks prior-project file hashes and is intended for the original
project workspace; its saved outputs are included for stand-alone inspection.
The two numerical scripts needed to rerun learner verification are self-contained.

The inference theory is the next stage. The current note proves learner and
remainder bounds under its explicit scientific and rate assumptions. In particular,
nonunique selection weights require a recoverable direction class or a retained
leakage term. Positive moment-calibration weights are not automatically physical
inverse selection probabilities.

Existing main/supplement files and Stage 1 are unchanged. The empirical work returns
after completion and integration of the MNAR extension. The frozen 42-cell study
has not been executed or modified in this stage.
''')
print(json.dumps({'proofs':len(label_records),'checks':results['number_of_checks'],
                  'empirical_hashes_unchanged':True},indent=2))
