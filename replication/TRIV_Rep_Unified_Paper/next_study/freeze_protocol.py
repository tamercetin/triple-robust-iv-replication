"""Freeze a planned experiment; this script does not run Monte Carlo replications."""
from pathlib import Path
import json,csv,math,hashlib

ROOT=Path(__file__).resolve().parent
P=ROOT.parent
rows=[]
def add(regime,panel,n,rho,strength,mratio=2.,koffset=0):
    N=n*rho;K=max(2,math.ceil(math.log2(N))+koffset);k=15+5*K
    M=math.ceil(mratio*n)
    kappa={'zero':0.,'local1':1/math.sqrt(N),'local4':4/math.sqrt(N),'fixed':.25}[strength]
    bins=max(2,math.floor((.005*k**1.2*N**.6)**(1/3)))
    mu_r=.64+(1/30 if regime=='Q' else 0)
    rows.append(dict(cell_id=f'G{len(rows)+1:02d}',regime=regime,panel=panel,n_each_labeled_block=n,
      rho=rho,N_scale=N,M_outcome_free=M,total_records=M+4*n,expected_labels_total=4*N*mu_r,
      expected_labels_each=N*mu_r,K=K,nuisance_dimension=k,derivative_bins=bins,
      derivative_cells=bins**3,strength=strength,treatment_loading=kappa,
      population_scalar_slope=kappa*(.24-.01/3),ridge=.01*math.sqrt((1+K)/N),
      dual_penalty=.01*math.sqrt((1+K)/N),replications=1000))
for regime in ['Q','L','P']:
    for n in [10000,40000]:
        for strength in ['zero','local1','local4','fixed']:
            add(regime,'primary',n,.1,strength)
for regime in ['Q','L','P']:
    for mr in [.5,8.]:add(regime,'anchor_budget',10000,.1,'local4',mratio=mr)
    for ko in [-4,4]:add(regime,'approximation_complexity',10000,.1,'local4',koffset=ko)
    for n,rho in [(2500,.4),(40000,.025)]:add(regime,'label_fraction_fixed_N',n,rho,'local4')
assert len(rows)==42
cols=list(rows[0])
with (ROOT/'cells.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
code=P/'historical/growing/code/regularized_triv.py'
protocol={
 'version':'1.0',
 'frozen_date_pacific':'2026-10-05',
 'frozen_date_utc':'2026-10-06',
 'status':'planned_not_executed',
 'scientific_question':'When does correction of the entire refitted growing nuisance system improve coverage and useful precision at equal total observed-data budgets?',
 'primary_target':'tau0=1.5 constant structural effect; compatible-value coverage at zero relevance',
 'source_estimator':'historical/growing/code/regularized_triv.py',
 'source_sha256':hashlib.sha256(code.read_bytes()).hexdigest(),
 'source_change_policy':'The archived implementation stays unchanged. Implement adapters in next_study. Bug corrections require a dated protocol amendment before confirmatory execution, retaining old code and any diagnostic runs.',
 'sample_design':{'blocks':['outcome-free anchor M','nuisance n','dual calibration n','derivative regression n','evaluation n'],
   'independent':True,'N_definition':'n*rho is label-probability scale; expected labels per block are N*(0.64+1/30 for Q, otherwise 0.64).',
   'record_budget':'M+4*n; outcome-free block acquires no outcome labels',
   'label_budget':'Count labels in all four labeled blocks, not just evaluation.',
   'randomness':'Use identical generated blocks for every method in a cell-replication; independent named streams for the five blocks.'},
 'seeds':{'confirmatory_entropy':20261005202855,'implementation_diagnostic_entropy':20261005202856,
   'rule':'numpy.random.SeedSequence([entropy, cell_index_1_based, replication_index_0_based, block_index_0_based]); one fixed NumPy PCG64 Generator per block',
   'selection':'No outcome-based seed selection, replacement of difficult replications, or stopping after favorable results.'},
 'methods':[
  {'id':'raw','type':'ablation','moment':'phi','variance':'sample covariance of evaluated phi','purpose':'Separate full correction from uncorrected independent-evaluation fitting.'},
  {'id':'dual_only','type':'ablation','moment':'phi-g@w','variance':'sample covariance of the evaluated corrected pair','purpose':'Omit learned-anchor correction only.'},
  {'id':'direct_anchor','type':'ablation','moment':'phi-g@w+lambda_direct(X)*(Z-chi_hat)','lambda_target':'partial_chi phi; omits the refitted-system -w.T partial_chi g term','purpose':'Isolate omitted indirect refitting effects.'},
  {'id':'full_system','type':'feasible primary','moment':'phi-g@w+lambda_full(X)*(Z-chi_hat)','lambda_target':'partial_chi phi-w.T partial_chi g','purpose':'Theorem 19 implementation with estimated anchor and all correction components.'},
  {'id':'full_covariate','type':'feasible comparator','moment':'(Z-pi_hat(X))*(mu_hat+S*(Y-mu_hat)/p_hat-l_hat-t*(D-d_hat))','training':'Pool all three auxiliary labeled blocks for outcome, propensity and augmented-center fits. Use the M outcome-free records plus the three training blocks for instrument and treatment regressions. Evaluation remains independent.',
    'features':{'relative_label':'[1,Z,H,V^2,T_1,...,T_K]','outcome':'[1,D,Z,H,H^3,V,T_1,...,T_K]','instrument':'[1,H,V,T_1,...,T_K]','treatment_and_augmented_center':'[1,H,H^2,H^3,V,V^2,T_1,...,T_K]'},
    'ridge':'For each regression use .01*sqrt((1+K)/N_train) with N_train=record_count*rho for label/outcome/augmented-center fits and N_train=record_count for instrument/treatment fits.',
    'purpose':'Strong feasible full-information baseline; receives no true nuisance function or regime label. This is an explicit baseline, not claimed to reproduce every published estimator.'},
  {'id':'oracle_anchor','type':'infeasible diagnostic','moment':'full-system pipeline with chi0 supplied and anchor correction zero','purpose':'Separate cost of estimating the anchor; never headline as a feasible competitor.'}
 ],
 'inference':{'alpha':.05,'method':'Every method inverts its undivided scalar moment using the covariance of its actually evaluated two-component score. No weak-IV Wald strawman.',
   'reference_geometry':'quadratic_set in frozen implementation; validate numerical root geometry independently',
   'fallback':'A method returns the whole real line when one of its required fits/domain checks/derivative cells or moments fails. Failures of components unused by another method do not make that other method fail. Retain every failure reason and replication.',
   'degeneracy':'A zero empirical score variance is reported and uses a whole-line fallback; near-degeneracy is separately recorded.',
   'numeric_tolerances':{'relative_eigenvalue_tolerance':1e-12,'relative_polynomial_tolerance':1e-12,'policy':'Rescale polynomials before root classification. PSD violations exceeding tolerance fail; smaller negative eigenvalues may be set to zero with the intervention recorded. Test membership and topology independently.'},
   'false_candidates':[2.,2.5],
   'zero_relevance':'Rejection of another compatible value is a size/compatibility diagnostic, not identification power.'},
 'outputs':['every cell-replication-method result','coverage with Monte Carlo standard errors and Wilson intervals','paired differences with paired Monte Carlo standard errors','interval/disconnected/half-line/whole-line/empty/singleton proportions','failure rates and reasons','false-candidate rejection only interpreted as power when identified','finite-set width conditional on boundedness; infinite-width mass separately','bias of evaluated moment and empirical variance diagnostics','actual records and labels in every block','timing and memory measured separately from inferential runs'],
 'finite_sample_rules':{'relative_propensity_domain':'Use the global analytic domain check of the declared feature basis; no post-result clipping or retuning to rescue cells.',
   'derivative_bins':'max(2,floor((.005*k^1.2*N^0.6)^(1/3))), k=15+5*K; target clip 1e4*sqrt(1+K)',
   'K':'ceil(log2(N)) except the declared offsets in cells.csv',
   'ridge_dual':'.01*sqrt((1+K)/N)',
   'scope':'Finite-sample experiments assess these fixed constants; they do not verify uniform asymptotic conditions or arbitrary neural-network guarantees.'},
 'implementation_before_confirmatory':['Make unavailable outcomes inaccessible to fitters; regime tags and true nuisances stay in the generator/auditor.',
   'Check equation and profile derivatives against independent numerical differentiation.',
   'Verify labels/records are counted across every training block for every feasible method.',
   'Check confidence-set geometry and covariance against direct calculations.',
   'Run a separate small diagnostic timing batch using only diagnostic seeds. Do not tune to its coverage. Publish any changes as amendments before confirmatory runs.'],
 'replications':{'per_cell':1000,'cells':42,'datasets':42000,'method_evaluations':252000,'nominal_coverage_mcse':math.sqrt(.95*.05/1000),
   'interpretation':'About 0.69 percentage-point Monte Carlo SE near 95 percent coverage. Display uncertainty; no cell is certified by being near nominal.'},
 'fixed_information_rule':'Within every cell, all feasible methods have access to the same total records and labels. The full-covariate method may pool auxiliary training blocks because it does not need correction-specific partitions. Cross-cell budget changes are labeled explicitly.',
 'decision_rule':'Report every prespecified result. Retain a broad methodological claim only if theory and observed calibration support it. Do not claim universal superiority from selected cells. If correction cost dominates or coverage fails, diagnose against the stated drift and variance conditions and revise the scope honestly.'
}
(ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2))
frozen={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['protocol.json','cells.csv']}
(ROOT/'protocol_hashes.json').write_text(json.dumps(frozen,indent=2))
print(json.dumps({'status':protocol['status'],'cells':42,'planned_datasets':42000,'planned_method_evaluations':252000,'hashes':frozen},indent=2))
