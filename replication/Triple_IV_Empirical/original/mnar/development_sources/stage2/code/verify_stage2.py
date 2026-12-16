"""Deterministic algebra checks and one fixed-seed integration smoke test.

NOT a Monte Carlo performance/coverage study. No seed is selected using results.
Run: python3 code/verify_stage2.py
"""
from pathlib import Path
from itertools import product
import json
import numpy as np
from scipy.linalg import null_space
from mnar_learners import (inverse_sqrt, fit_weights, fit_joint, fit_heads,
                          weight_matrices, joint_matrices, evaluate_affine, GramGateError)

ROOT = Path(__file__).resolve().parents[1]
(ROOT/'audit').mkdir(exist_ok=True)
rng = np.random.default_rng(20261006)
checks = []


def check(name, condition, value=None):
    checks.append({'name': name, 'pass': bool(condition),
                   'value': None if value is None else float(value)})
    assert condition, (name, value)


def close(name, actual, expected, tol=2e-9):
    error = float(np.linalg.norm(np.asarray(actual)-np.asarray(expected)))
    check(name, error <= tol, error)


def leq(name, left, right, tol=2e-9):
    check(name, left <= right+tol, left-right)


def pop_outer(x, z, probabilities):
    return x.T @ (probabilities[:, None]*z)


def onehot(keys, known=None):
    keys = [tuple(np.round(np.atleast_1d(x), 10)) for x in keys]
    categories = sorted(set(keys)) if known is None else known
    mapping = {x:i for i,x in enumerate(categories)}
    result = np.zeros((len(keys), len(categories)))
    result[np.arange(len(keys)), [mapping[x] for x in keys]] = np.sqrt(len(categories))
    return result, categories


# Nonidentified outcome-selection law; a causal contrast remains identified.
rows = []
for av in [-1., 1.]:
    w = np.array([4., 2., 2.]) if av < 0 else np.array([2., 2., 4.])
    for i,y in enumerate([-1., 0., 1.]):
        selected_mass = np.array([.1, .2, .1])[i]
        pb = .5+.3*y
        for b in [0., 1.]:
            rows.append((.5*selected_mass*w[i]*(pb if b else 1-pb), av,y,b,1/w[i]))
x=np.array(rows); prob,av,y,b,pi=x.T
rho=float(prob@pi); prob1=prob*pi/rho
xi, xi_keys=onehot(np.column_stack([av,y]))
u, u_keys=onehot(np.column_stack([av,b]))
phi=np.column_stack([np.ones(len(x)),av]); zeta=np.ones((len(x),1))
eta=u; chi=xi
gu=pop_outer(u,u,prob); gc=pop_outer(zeta,zeta,prob); g1=pop_outer(chi,chi,prob1)
aw=inverse_sqrt(gu)@pop_outer(u,xi,prob1); bw=inverse_sqrt(gu)@(prob@u)
wc=np.linalg.pinv(aw)@bw
check('calibration_has_nontrivial_null_space', aw.shape[1]-np.linalg.matrix_rank(aw)==2)
check('minimum_coefficient_norm_calibrator_is_positive', np.min(xi@wc)>0)
check('calibrator_is_not_automatically_physical_inverse_propensity', np.min(xi@wc)<rho)
close('exact_population_calibration',aw@wc,bw)
wt=fit_weights(aw,bw,.025,0.,5/np.sqrt(xi.shape[1]))
check('box_qp_solver_success',wt.success)
leq('box_qp_objective_certificate',wt.objective_gap_certificate,1e-7)
check('weight_global_lower_and_upper',np.min(xi@wt.coefficients)>=0 and np.max(xi@wt.coefficients)<=5)
mult=np.linalg.pinv(aw.T)@wc
close('weight_source_multiplier',aw.T@mult,wc)
lw=2*np.linalg.norm(mult)
wr=np.linalg.norm(aw@wt.coefficients-bw)
leq('weight_residual_theorem_exact',wr,2*np.sqrt(.025**2*lw**2+wt.objective_gap_certificate))
leq('weight_strong_coefficient_theorem_exact',np.linalg.norm(wt.coefficients-wc),
    np.sqrt(.025*lw**2+wt.objective_gap_certificate/.025))
for h in [-.04,.04]:
    direction=null_space(aw)[:,0]
    alt=wc+h*direction
    close(f'nonunique_calibrator_same_observed_moments_{h}',aw@alt,bw)
    close(f'nonunique_calibrator_same_causal_moment_{h}',np.dot(prob1,(xi@alt)*av*y),.2)

ck=inverse_sqrt(gc)@pop_outer(zeta,phi,prob)
rt=inverse_sqrt(g1)@pop_outer(chi,eta,prob1)
my=inverse_sqrt(g1)@pop_outer(chi,phi*y[:,None],prob1)
f=np.block([[ck,np.zeros((1,eta.shape[1]))],[-my,rt]])
ell=np.r_[prob@(phi*av[:,None]),np.zeros(eta.shape[1])]
kernel=null_space(f); theta0=kernel@(kernel.T@ell)
close('joint_target_kernel',f@theta0,np.zeros(f.shape[0]))
close('joint_target_slope_identity',ell@theta0,theta0@theta0)
check('joint_target_nonzero',np.linalg.norm(theta0)>0)
a0=phi@theta0[:2]; g0=eta@theta0[2:]
close('recoverable_causal_ratio',np.dot(prob,g0)/np.dot(prob,a0*av),.2)
close('causal_critic_projection',np.linalg.norm(ck@theta0[:2]),abs(prob@a0))
expected_recovery=np.zeros(len(x))
for aa, yy in xi_keys:
    mask=(av==aa)&(y==yy)
    expected_recovery[mask]=np.dot(prob1[mask],g0[mask])/prob1[mask].sum()-a0[mask]*yy
close('recovery_critic_projection',np.linalg.norm(rt@theta0[2:]-my@theta0[:2]),
      np.sqrt(np.dot(prob1,expected_recovery**2)))

# Every perturbation check uses the prespecified generator, without selection.
eigen,vec=np.linalg.eigh(f.T@f)
off=ell-theta0
source=vec@np.array([(vec[:,j]@off)/np.sqrt(t) if t>1e-10 else 0 for j,t in enumerate(eigen)])
source_norm=np.linalg.norm(source)
for lam in [.003,.03,.3]:
    population=fit_joint(f,ell,lam)
    close(f'joint_normal_equation_{lam}',population.normal_equation_residual,0)
    leq(f'joint_source_strong_{lam}',np.linalg.norm(population.coefficients-theta0),source_norm*np.sqrt(lam))
    leq(f'joint_source_residual_{lam}',np.linalg.norm(f@population.coefficients),source_norm*lam)
    for noise in [.0001,.001,.01]:
        fh=f+noise*rng.normal(size=f.shape)
        lh=ell+noise*rng.normal(size=ell.shape)
        fit=fit_joint(fh,lh,lam)
        df=np.linalg.norm(fh-f,2); dl=np.linalg.norm(lh-ell); l0=np.linalg.norm(ell)
        bound=dl+df*l0/np.sqrt(lam)
        leq(f'joint_perturbation_strong_{lam}_{noise}',np.linalg.norm(fit.coefficients-population.coefficients),bound)
        bound_r=(np.linalg.norm(f@population.coefficients)+.5*np.sqrt(lam)*dl+1.25*df*l0
                 +df*dl+df*df*l0/np.sqrt(lam))
        leq(f'joint_perturbation_residual_{lam}_{noise}',np.linalg.norm(f@fit.coefficients),bound_r)
        approx=fit.coefficients+noise*rng.normal(size=ell.shape)
        err=approx-fit.coefficients
        gap=.5*(np.linalg.norm(fh@err)**2+lam*np.linalg.norm(err)**2)
        leq(f'joint_objective_gap_strong_{lam}_{noise}',np.linalg.norm(err),np.sqrt(2*gap/lam))
        leq(f'joint_objective_gap_residual_{lam}_{noise}',np.linalg.norm(f@err),np.sqrt(2*gap)+df*np.sqrt(2*gap/lam))

# Explicit two-direction recovery-cost example.
strength=np.array([.1,1.]); relevance=np.array([2.,1.])
ff=np.column_stack([-np.eye(2),np.diag(strength)])
ll=np.r_[relevance,np.zeros(2)]; nn=null_space(ff); tt=nn@(nn.T@ll)
close('two_direction_analytic_alpha',tt[:2],relevance*strength**2/(1+strength**2))
close('two_direction_analytic_beta',tt[2:],relevance*strength/(1+strength**2))

# Leakage when recoverability is absent: perfect calibration does not remove it.
yp=np.array([-1.,0.,1.]); p1=np.ones(3)/3
wtrue=np.array([.6,1.2,1.2]); wdag=np.ones(3)
leak=np.dot(p1,(wdag-wtrue)*yp)
close('leakage_zero_calibration_residual',np.dot(p1,wdag-wtrue),0)
close('leakage_nonzero_target_bias',leak,-.2)
check('naive_nonidentified_weight_product_bound_fails',abs(leak)>.1)

# Head theorem checked on inverse problems with a rank-deficient head operator.
q=rng.normal(size=(6,3))@rng.normal(size=(3,5))
eig,v=np.linalg.eigh(q.T@q)
root=(v*np.sqrt(np.maximum(eig,0)))@v.T
u0=rng.normal(size=5); v0=root@u0
true_d=rng.normal(size=6); tau=1.5; true_y=tau*true_d+q@v0
for mu in [.01,.1,1.]:
    dq=.002*rng.normal(size=q.shape); dy=.003*rng.normal(size=6); dd=.001*rng.normal(size=6)
    vy,vd=fit_heads(q+dq,true_y+dy,true_d+dd,mu)
    bound=(np.linalg.norm(u0)*np.sqrt(mu)
           +(np.linalg.norm(dy)+abs(tau)*np.linalg.norm(dd))/(2*np.sqrt(mu))
           +np.linalg.norm(dq,2)*np.linalg.norm(v0)/np.sqrt(mu))
    leq(f'paired_head_source_perturbation_{mu}',np.linalg.norm(vy-tau*vd-v0),bound,2e-7)

# Tensor-replicated classes preserve normalized source constants as dimension grows.
for k in [2,4,8]:
    fk=np.kron(np.eye(k),f); lk=np.tile(ell,k)/np.sqrt(k)
    targetk=np.tile(theta0,k)/np.sqrt(k)
    fitk=fit_joint(fk,lk,.01)
    close(f'growing_class_kernel_{k}',fk@targetk,np.zeros(fk.shape[0]))
    close(f'growing_class_target_norm_{k}',np.linalg.norm(targetk),np.linalg.norm(theta0))
    leq(f'growing_class_source_bound_{k}',np.linalg.norm(fitk.coefficients-targetk),source_norm*.1)

# Fail closed on invalid Grams / absent labels.
try:
    inverse_sqrt(np.diag([1.,0.]))
    check('singular_gram_gate',False)
except GramGateError:
    check('singular_gram_gate',True)
empty=evaluate_affine(np.ones(3),np.zeros(3),np.zeros(3),np.zeros(3),np.ones(3),
                      np.zeros(3,dtype=bool),np.array([]),np.array([]))
check('empty_selected_evaluation',empty['status']=='no_observed_outcomes')

# One fixed-seed end-to-end smoke run in a finite endogenous-treatment model.
# Core is enumerated exactly first; the run checks execution, not estimator quality.
rows=[]
for u0,ez,eq,ec,nu in product([-1.,1.],repeat=5):
    zz=.5*u0+ez; qq=u0+eq; cc=u0+ec; dd=.5*zz+.75*u0+nu
    for ey in [-1.,0.,1.]:
        yy=1.5*dd+(2/3)*u0+.5*nu+ey
        pp=.2*(1+.25*yy/10+.15*dd/4)
        pb=.5+yy/20
        for bb in [0.,1.]:
            rows.append(((pb if bb else 1-pb)/96,zz,qq,cc,dd,yy,bb,pp))
core=np.array(rows); mass,z,qv,c,d,y,b,pi=core.T
check('endogenous_core_population_mass',abs(mass.sum()-1)<1e-12)
rho=float(mass@pi); selmass=mass*pi/rho
phi=np.column_stack([np.ones(len(core)),z,qv]); zeta=np.column_stack([np.ones(len(core)),c])
eta=np.column_stack([np.ones(len(core)),z,qv,b,z*b,qv*b])
xi,xi_keys=onehot(np.column_stack([y,z,qv,c,d]))
uu,u_keys=onehot(np.column_stack([b,z,qv,c,d]))
chi=xi
# Conditional bridge and valid centered direction, exactly over the full population.
close('endogenous_core_bridge_moments',mass@(phi*(y-1.5*d-(2/3)*c)[:,None]),np.zeros(3))
close('endogenous_core_centering',mass@(zeta*(z-.5*qv)[:,None]),np.zeros(2))
close('endogenous_core_relevance',np.dot(mass,(z-.5*qv)*d),.5)

# Exact core at the center of the growing-stratum family in Section 7.1.
# This is a population matrix check, not a sample-size performance experiment.
phisat, _ = onehot(np.column_stack([z,qv]))
gu0=pop_outer(uu,uu,mass); g10=pop_outer(xi,xi,mass)
aw0=inverse_sqrt(gu0)@pop_outer(uu,xi,mass)
bw0=inverse_sqrt(gu0)@(mass@uu)
wcenter=np.linalg.pinv(aw0)@bw0
close('growing_family_center_calibrator_is_one',xi@wcenter,np.ones(len(core)),1e-8)
check('growing_family_calibration_rank',np.linalg.matrix_rank(aw0)==64)
ck0=inverse_sqrt(pop_outer(zeta,zeta,mass))@pop_outer(zeta,phisat,mass)
rt0=inverse_sqrt(g10)@pop_outer(xi,uu,mass)
my0=inverse_sqrt(g10)@pop_outer(xi,phisat*y[:,None],mass)
f0=np.block([[ck0,np.zeros((2,uu.shape[1]))],[-my0,rt0]])
check('growing_family_joint_kernel_dimension',f0.shape[1]-np.linalg.matrix_rank(f0)==6)
check('growing_family_head_rank',np.linalg.matrix_rank(pop_outer(phisat,zeta,mass))==2)
source_center=np.linalg.pinv(aw0.T)@wcenter
close('growing_family_center_source_multiplier',aw0.T@source_center,wcenter,1e-8)
check('growing_family_center_interior_box',np.min(xi@wcenter)>.5 and np.max(xi@wcenter)<2.)

def sample_block(n=20000):
    idx=rng.choice(len(core),size=n,p=mass)
    selected=rng.random(n)<pi[idx]
    return idx, selected, idx[selected]

iw,sw,lwidx=sample_block(); ij,sj,lj=sample_block(); ih,sh,lh=sample_block(); ie,se,le=sample_block()
awh,bwh=weight_matrices(uu[iw],uu[lwidx],xi[lwidx],gram_floor=.005)
wf=fit_weights(awh,bwh,.02,0.,3/np.sqrt(xi.shape[1]))
fh,ll=joint_matrices(phi[ij],zeta[ij],d[ij],chi[lj],phi[lj],eta[lj],y[lj],gram_floor=.005)
jf=fit_joint(fh,ll,.02); aa=phi@jf.coefficients[:3]; gg=eta@jf.coefficients[3:]
qhat=phi[ih].T@zeta[ih]/len(ih)
yhat=np.mean(phi[lh]*(y[lh]*(xi[lh]@wf.coefficients))[:,None],axis=0)
dhat=np.mean(phi[ih]*d[ih,None],axis=0)
hy,hd=fit_heads(qhat,yhat,dhat,.02)
ev=evaluate_affine(aa[ie],gg[ie],zeta[ie]@hy,zeta[ie]@hd,d[ie],se,y[le],xi[le]@wf.coefficients)
check('integration_qp_success',wf.success)
leq('integration_qp_certificate',wf.objective_gap_certificate,1e-6)
leq('integration_joint_solve_certificate',jf.objective_gap_certificate,1e-15)
check('integration_evaluation_is_finite',ev['status']=='computed_not_inference' and np.isfinite(ev['estimate']))
close('evaluation_selected_mean_equals_plugin_rho',
      ev['numerator'],np.mean(gg[ie]-aa[ie]*(zeta[ie]@hy))
      +np.sum((xi[le]@wf.coefficients)*(aa[le]*y[le]-gg[le]))/se.sum())

# Actual population drift for the fitted functions, with the true weight.
omega=xi@wf.coefficients; eh=zeta@hy-1.5*(zeta@hd)-(2/3)*c
g_cond=np.empty(len(core))
for key in xi_keys:
    mask=np.all(np.isclose(np.column_stack([y,z,qv,c,d]),key,atol=1e-9),axis=1)
    g_cond[mask]=np.dot(selmass[mask],gg[mask])/selmass[mask].sum()
drift=np.dot(mass,gg-aa*(zeta@hy+1.5*(d-zeta@hd)))+np.dot(selmass,omega*(aa*y-gg))
rhs=-np.dot(mass,aa*eh)+np.dot(selmass,(omega-rho/pi)*(aa*y-g_cond))
close('integration_exact_fitted_population_drift',drift,rhs,1e-8)

report={'type':'Algebra, deterministic numerical inequalities, and one fixed-seed software smoke test; not empirical validation',
        'seed':20261006,'checks':checks,'number_of_checks':len(checks),'all_pass':all(c['pass'] for c in checks),
        'nonidentified_weight_nullity':2,'nonidentified_identified_target':.2,'leakage_counterexample':leak,
        'finite_core_dimensions':{'weight':xi.shape[1],'weight_critic':uu.shape[1],'joint':fh.shape[1]},
        'smoke_training_rows_per_block':20000,'smoke_selected_counts':[int(sw.sum()),int(sj.sum()),int(sh.sum()),int(se.sum())],
        'smoke_qp_certificate':wf.objective_gap_certificate,'smoke_joint_certificate':jf.objective_gap_certificate,
        'smoke_evaluation_not_performance_evidence':ev,'smoke_population_drift':drift}
(ROOT/'audit/stage2_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:report[k] for k in ['number_of_checks','all_pass','nonidentified_weight_nullity','leakage_counterexample',
                                     'finite_core_dimensions','smoke_selected_counts','smoke_qp_certificate']},indent=2))
