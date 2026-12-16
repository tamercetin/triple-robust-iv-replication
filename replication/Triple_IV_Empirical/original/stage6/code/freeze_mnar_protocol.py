from pathlib import Path
import json,csv,hashlib,datetime,itertools
R=Path(__file__).resolve().parents[2];dest=R/'stage6/protocols';cells=[]
def add(**kw):
 c=dict(n=20000,n_weight=20000,rho=.1,kappa=.3,gamma=.4,selection=.5,violation=0.,compression=1.,strata=1,panel='primary',replications=1000);c.update(kw);c['cell_id']=f'R{len(cells)+1:02d}';cells.append(c)
for n,k,g in itertools.product([20000,80000],[0.,.08,.3],[.1,.4]):add(n=n,n_weight=n,kappa=k,gamma=g)
add(n=80000,n_weight=80000,rho=.025,panel='fixed_expected_labels')
add(n=10000,n_weight=10000,rho=.2,panel='fixed_expected_labels')
add(compression=.25,panel='channel_compression');add(compression=0.,panel='channel_compression')
add(gamma=.025,panel='near_weak_recovery');add(selection=0.,panel='MAR_control')
add(violation=.15,panel='shadow_violation')
add(n=80000,n_weight=80000,strata=4,panel='dictionary_growth')
add(n=80000,n_weight=80000,strata=8,panel='dictionary_growth')
add(gamma=0.,panel='unrecoverable')
add(n_weight=5000,panel='calibration_budget');add(n_weight=80000,panel='calibration_budget')
proj=[]
def pa(**kw):
 c=dict(n=20000,rho=.1,kappa=.2,gamma=.125,tau=.8,panel='projection',replications=500);c.update(kw);c['cell_id']=f'P{len(proj)+1:02d}';proj.append(c)
for n,k,g in itertools.product([20000,80000],[.04,.2],[0.,.04,.125]):pa(n=n,kappa=k,gamma=g)
pa(n=80000,kappa=0.,panel='zero_causal_strength');pa(n=80000,rho=.025,panel='fixed_expected_labels');pa(n=320000,panel='larger_sample')
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
pro={
 'version':'MNAR-empirical-v1.0','frozen_at_utc':now,'status':'frozen_before_implementation_performance_runs',
 'objective':'Validate the integrated causal/recovery learner, actual normalized inference and finite-support confidence projection, retaining finite-sample failures.',
 'information_rule':'Known finite observable alphabets and feature maps are supplied equally to feasible methods; no probability, latent U, true bridge, true propensity, or scientific parameter is passed to a feasible fit. Method identifiers do not select a true nuisance model.',
 'seed':{'confirmatory':202610061726,'diagnostic':202610061727,'rule':'PCG64 SeedSequence([entropy, family_number, cell_number, replication, block_number]); no seed selection or dropped replications'},
 'rich_model':{
  'tau':.4,'latent':'U in {-1,1}, uniform. Given U, Z,Q,C are independent binary signs with reliabilities .3,.7,.6.',
  'treatment':'P(D=1|U,Z,Q)=(1+.3 U+kappa*(.8 Z+.2*(Z Q-.21)))/2',
  'outcome':'Y in {-1,0,1}; P(Y=0|D,U)=.2; P(Y=+/-1|D,U)=(.8 +/- (.4 D+.2 U))/2.',
  'causal_interpretation':'Constant-effect witness Y(d)=.4 d+epsilon, epsilon=Y-.4D, E[epsilon|A]=(.2/.6)E[C|A]. The disturbance may depend on treatment. No latent U is observed by methods.',
  'measurement':'H is Bernoulli(.5+gamma*(1+.5 Z Q)*Y). Compressed B equals H with probability (1+compression)/2 and 1-H otherwise.',
  'selection':'S is Bernoulli(rho*(1+selection*Y+.1 D+violation*(2H-1))). Its marginal response rate is rho. violation=0 is the shadow model.',
  'known_support':'V=(Z,Q,C,D) has 16 cells; Y has 3 values, H/B binary; A=(Z,Q), C is the causal proxy. These alphabets do not encode unknown probabilities or effect values.',
  'strata':'A uniform independent observed stratum index of stated size; conditional fits in each stratum, pooled evaluation. No stratum shares unknown nuisance coefficients.',
  'blocks':'Independent weight/calibration N_W, joint/recovery N, paired-head N, evaluation N. Counts are drawn from the exact observable multinomial law. They are sufficient for every fitted finite-dictionary calculation. No missing outcome counts are supplied.',
  'scope':'Finite-dictionary empirical validation, not a neural-encoder or computational large-row scalability demonstration.'},
 'learners':{
  'features':'phi=[1,Z,Q,ZQ]; zeta=[1,C]; eta=phi tensor [1,channel]. Calibration xi is sqrt(48) times (Y,V) indicators; calibration critics are sqrt(32) times (channel,V) indicators; recovery critics are sqrt(48) times (Y,V) indicators.',
  'penalties':'Within each stratum lambda_W=lambda_J=mu_H=.02*sqrt(2000/M_J), where M_J is its actual joint-training label count. This uses no true response frequency. Sequential recovery uses the same lambda_J. No data-dependent tuning.',
  'weights':'Box 0 <= omega <= 4; global positivity is by the partition basis. Convex objective gap <=1e-6 is required; original Stage 2 solver tolerance retained.',
  'grams':'Minimum critic eigenvalue >=1e-8. Empty stratum, required label count, Gram, finite-score or optimizer-certificate failure returns the full real line for that method.',
  'paired_heads':'Original regularized paired-head solve using calibration-weighted outcome moment and full treatment moment. Sequential and joint fits share these head estimates.',
  'joint':'Joint projection onto approximate causal centering and outcome-recovery constraints; original Stage 2 fit_joint.',
  'sequential':'First learn a causal direction by the same regularized projection using C_K; then fit its recovery function by regularized R_T least squares. Same data and features, no population operator supplied.',
  'MAR':'Sequential causal direction, cell outcome and propensity fits on weight block, MAR augmented paired heads on head block, and independent evaluation. Propensity uses (count_S+.5)/(count_full+1), outcome uses cell selected sums/(count_S+.5). This is a misspecification diagnostic under MNAR.',
  'oracle_weight':'Infeasible diagnostic supplying physical rho/P(S=1|Y,V), with the joint fitted direction/recovery and independently fitted paired heads. Never ranked as a feasible method.',
  'uncentered_variance':'Same joint estimate and data; omits response-count centering in its variance. An ablation, not a distinct causal competitor.',
  'compression':'In channel-compression cells, an additional joint fit uses B alone; primary joint retains H. Both have access to identical records. The comparison isolates discarded measurement information.'},
 'inference':{'alpha':.05,'point_methods':'Complete quadratic inversion of the undivided normalized moment, actual count-corrected covariance, all real-line geometries. Not a Wald comparison.','training_drift':'Evaluation-only reference-score inference is assessed honestly; no claim of automatic coverage when fitted drift or stability conditions fail. Exact population drift and conditional variance are computed only by a separate finite-law auditor after fitting.','candidate_tests':[.4,.8],'zero_strength':'False-candidate rejection is a compatibility/size diagnostic at zero slope, not identification power.','reported':'coverage/MCSE/Wilson, paired differences, bounded-width conditional summaries, infinite-width mass, median absolute root error, moment bias, normalized population drift, leakage, actual record/label counts, solver failures and all set geometries.'},
 'projection_model':{'source':'Stage 4 equations lowerAD--lowerH; tau=.8, T=1.5, kappa<=.2, gamma<=.125. V=(A,D), A,D in {-1,1}, Y in {-1,0,1}, H binary.','scientific_bounds':'theta=[-1.5,1.5], physical omega in [rho,2], bridge |h|<=1. Known finite alphabets; coefficients estimated only from observed counts.','methods':['projection_CP','projection_Hoeffding','plug_in_projection (diagnostic without sampling allowance)'],'population_reference':'Compute the sharp compatible interval directly from missing-outcome joint masses, independently of the weight-parameterized confidence code; verify equality to the population weight LP.','coverage':'Both true-parameter coverage and simultaneous containment of the entire population identified interval.','certification':'Original outward LP dual certificates for supplied arrays; empty/unbounded/uncertified branches handled explicitly. Exact binomial bands are outward-rounded floats; no formal end-to-end machine-arithmetic coverage claim.','performance_scope':'Finite-sample conservative projection coverage may be achieved with uninformative sets; width and full-space frequency are mandatory.'},
 'prior_art_comparison':{'functional_recovery':'Li, Miao and Tchetgen Tchetgen (2023); sequential matched series construction is an explicit comparator, not claimed a literal replication of that paper.','joint_bias':'2SSI (Li et al., ICML 2024) uses a treatment-residual shadow; no unjustified matched-causal ranking under our auxiliary-measurement model.','weak_shadow':'Chen, Simchi-Levi and Xiong (2026) use weak-shadow LP bounds; our evaluated code additionally imposes the stated causal bridge and physical-law confidence event. No claim that generic shadow LPs originate here.'},
 'decisions':'Report all frozen cells. No coverage-based retuning, seed replacement or stopping. Any code correction gets a pre-confirmatory amendment, retaining diagnostics. Bad calibration narrows claims rather than deleting cells.',
 'rich_cells':cells,'projection_cells':proj}
for filename,rows in [('MNAR_cells.csv',cells),('MNAR_projection_cells.csv',proj)]:
 with (dest/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(dest/'MNAR_protocol.json').write_text(json.dumps(pro,indent=2)+'\n')
h={f:hashlib.sha256((dest/f).read_bytes()).hexdigest() for f in ['MNAR_protocol.json','MNAR_cells.csv','MNAR_projection_cells.csv']};(dest/'MNAR_protocol_hashes.json').write_text(json.dumps(h,indent=2)+'\n');print(now,len(cells),len(proj))
