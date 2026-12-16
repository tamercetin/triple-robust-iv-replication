"""Deterministic finite-law checks, not an empirical validation study.

Run from any directory: python3 /absolute/path/to/code/verify_stage3.py
"""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import null_space
from stage3_inference import evaluate, canonical_gradient, optimal_direction

ROOT = Path(__file__).resolve().parents[1]
CHECKS = []


def check(name, condition, value=None):
    CHECKS.append({'name': name, 'pass': bool(condition),
                   'value': None if value is None else float(value)})
    if not condition:
        raise AssertionError((name, value))


def close(name, actual, expected, tol=2e-7):
    error = float(np.linalg.norm(np.asarray(actual)-np.asarray(expected)))
    check(name, error <= tol, error)


def jacobian(fun, x, step=1e-6):
    x = np.asarray(x, float)
    e = np.eye(len(x))*step
    return np.stack([(np.asarray(fun(x+d))-np.asarray(fun(x-d)))/(2*step)
                     for d in e], axis=-1)


A = np.array([-1., -1., 1., 1.])
D = np.array([-1., 1., -1., 1.])
Y = np.array([-1., 0., 1.])
L, J = 4, 3
nu0 = np.array([.375, .125, .125, .375])


def causal_target(nu, mean):
    ea, ed, ey = nu@A, nu@D, nu@mean
    slope = nu@(A*D)-ea*ed
    tau = (nu@(A*mean)-ea*ey)/slope
    intercept = ey-tau*ed
    direction = (A-ea)/slope
    return tau, intercept, direction


# Affine observed model: 32 observed cells, 27 free coordinates.
r0 = .4+.05*D
f10 = np.stack([.23+.02*A, .49-.01*D, .28-.02*A+.01*D], axis=1)
b0 = .49+.01*D
s0 = .22+.01*A
z0 = .5+.045*A+.02*D
x_aff = np.r_[nu0[:-1], r0, f10[:, :2].ravel(), b0, s0, z0]


def unpack_aff(x):
    nu = np.r_[x[:3], 1-np.sum(x[:3])]
    r = x[3:7]
    f = x[7:15].reshape(L, J-1)
    f = np.c_[f, 1-f.sum(axis=1)]
    return nu, r, f, x[15:19], x[19:23], x[23:27]


def aff_prob(x):
    nu, r, f, b, s, z = unpack_aff(x)
    p, cells = [], []
    for v in range(L):
        for j, y in enumerate(Y):
            q = b[v]+s[v]*y
            for h in [0, 1]:
                p.append(nu[v]*r[v]*f[v, j]*(q if h else 1-q))
                cells.append((1, v, j, h))
        for h in [0, 1]:
            p.append(nu[v]*(1-r[v])*(z[v] if h else 1-z[v]))
            cells.append((0, v, -1, h))
    return np.array(p), cells


def aff_target(x):
    nu, r, f, b, s, z = unpack_aff(x)
    mu0 = (z-b)/s
    mean = r*(f@Y)+(1-r)*mu0
    return causal_target(nu, mean)[0]


p_aff, aff_cells = aff_prob(x_aff)
j_aff = jacobian(lambda x: aff_prob(x)[0], x_aff)
c_aff = jacobian(aff_target, x_aff)
aff = canonical_gradient(p_aff, j_aff, c_aff)
close('affine_probability_normalization', p_aff.sum(), 1)
check('affine_observed_chart_full_rank', aff['rank'] == 27, aff['rank'])
close('affine_gradient_centered', p_aff@aff['gradient'], 0)
close('affine_all_tangent_derivatives', j_aff.T@aff['gradient'], c_aff)
close('affine_bound_equals_gradient_norm', p_aff@aff['gradient']**2, aff['bound'])
close('affine_projection_idempotent', aff['projection']@aff['projection'], aff['projection'])
close('affine_projection_weighted_self_adjoint',
      p_aff[:, None]*aff['projection'], (p_aff[:, None]*aff['projection']).T)

nu, r, f1, b, s, z = unpack_aff(x_aff)
mu0 = (z-b)/s
f00 = np.stack([.30-mu0/2, np.full(L, .40), .30+mu0/2], axis=1)
f01 = f00+.025*np.array([1, -2, 1])[None, :]
check('two_missing_outcome_distributions_positive', min(f00.min(), f01.min()) > 0)
close('missing_distribution_null_direction_mean', (f01-f00)@Y, 0)
close('missing_distribution_null_direction_mass', (f01-f00).sum(axis=1), 0)


def lift_affine(f0):
    full_y = r[:, None]*f1+(1-r[:, None])*f0
    pi = r[:, None]*f1/full_y
    mean = full_y@Y
    tau, intercept, a = causal_target(nu, mean)
    p, phi = [], []
    for selected, v, j, h in aff_cells:
        g = a[v]*(h-b[v])/s[v]
        score = g-a[v]*(tau*D[v]+intercept)
        if selected:
            q = b[v]+s[v]*Y[j]
            p.append(nu[v]*full_y[v, j]*pi[v, j]*(q if h else 1-q))
            score += (a[v]*Y[j]-g)/pi[v, j]
        else:
            q = b[v]+s[v]*Y
            p.append(nu[v]*np.sum(full_y[v]*(1-pi[v])*(q if h else 1-q)))
        phi.append(score)
    return np.array(p), np.array(phi), pi, tau


pa, phia, pia, taua = lift_affine(f00)
pb, phib, pib, taub = lift_affine(f01)
close('different_selection_laws_same_observed_distribution', pa, pb)
close('full_law_lift_matches_observed_chart', pa, p_aff)
check('selection_laws_actually_different', np.linalg.norm(pia-pib) > .01,
      np.linalg.norm(pia-pib))
close('causal_target_identical_for_two_lifts', taua, taub)
close('target_matches_observed_functional', taua, aff_target(x_aff))
close('first_lift_score_derivative', j_aff.T@phia, c_aff)
close('second_lift_score_derivative', j_aff.T@phib, c_aff)
close('first_lift_projection_is_canonical', aff['projection']@phia, aff['gradient'])
close('second_lift_projection_is_canonical', aff['projection']@phib, aff['gradient'])
close('affine_pythagorean_variance_gap', p_aff@phia**2-aff['bound'],
      p_aff@(phia-aff['gradient'])**2)
check('unprojected_valid_score_is_not_affine_efficient',
      p_aff@phia**2-aff['bound'] > .01, p_aff@phia**2-aff['bound'])

# The actual Stage 2 calibration branch: choose a minimum-norm calibrator,
# without identifying or estimating a compatible physical propensity.
rho_aff = nu@r
wcal = np.zeros((L, J))
for v in range(L):
    q1 = b[v]+s[v]*Y
    qm = np.stack([1-q1, q1])
    mat = r[v]*qm*f1[v][None, :]
    rhs = rho_aff*(r[v]*(qm@f1[v])+(1-r[v])*np.array([1-z[v], z[v]]))
    wcal[v] = np.linalg.pinv(mat)@rhs
    close(f'actual_learner_calibration_equations_stratum_{v}', mat@wcal[v], rhs)
mean_aff = r*(f1@Y)+(1-r)*mu0
tau_cal, h_cal, a_cal = causal_target(nu, mean_aff)
phical = []
for selected, v, j, h in aff_cells:
    gc = a_cal[v]*(h-b[v])/s[v]
    phic = gc-a_cal[v]*(tau_cal*D[v]+h_cal)
    if selected:
        phic += wcal[v, j]/rho_aff*(a_cal[v]*Y[j]-gc)
    phical.append(phic)
phical = np.asarray(phical)
close('nonidentified_calibrator_is_valid_affine_gradient', j_aff.T@phical, c_aff)
close('actual_calibration_limit_projection_is_canonical', aff['projection']@phical, aff['gradient'])

# Add tau and h explicitly, constrain their causal moments, and recover same EIF.
theta = np.r_[x_aff, taua, causal_target(nu, r*(f1@Y)+(1-r)*mu0)[1]]


def constraints(th):
    nu, r, f, b, s, z = unpack_aff(th[:-2])
    mean = r*(f@Y)+(1-r)*(z-b)/s
    residual = mean-th[-2]*D-th[-1]
    return np.array([np.sum(nu[A == av]*residual[A == av]) for av in [-1, 1]])


df = jacobian(constraints, theta)
j_extended = np.c_[j_aff, np.zeros((len(p_aff), 2))]
ct = np.zeros(len(theta)); ct[-2] = 1
aff_con = canonical_gradient(p_aff, j_extended, ct, df)
close('constrained_chart_causal_moments', constraints(theta), 0)
close('constrained_and_eliminated_target_gradients_agree', aff_con['gradient'], aff['gradient'])
close('constrained_and_eliminated_bounds_agree', aff_con['bound'], aff['bound'])

# One-step population drift is second order in an off-truth observed-model fit.
pilot_direction = np.linspace(-.6, .7, len(x_aff))
pilot_drifts = []
for step in [.008, .004, .002]:
    xp = x_aff+step*pilot_direction
    ppilot = aff_prob(xp)[0]
    jpilot = jacobian(lambda x: aff_prob(x)[0], xp)
    cpilot = jacobian(aff_target, xp)
    pilot = canonical_gradient(ppilot, jpilot, cpilot)
    drift1 = aff_target(xp)-aff_target(x_aff)+p_aff@pilot['gradient']
    pilot_drifts.append(abs(drift1))
check('affine_one_step_quadratic_drift_first_halving',
      pilot_drifts[1] < .30*pilot_drifts[0], pilot_drifts[1]/pilot_drifts[0])
check('affine_one_step_quadratic_drift_second_halving',
      pilot_drifts[2] < .30*pilot_drifts[1], pilot_drifts[2]/pilot_drifts[1])

# Unrestricted shadow model with four B states and three Y states: Q full rank.
B = 4
f_full = np.stack([.25-.05*A+.02*D, np.full(L, .4), .35+.05*A-.02*D], axis=1)
pi_full = .45+.10*Y[None, :]+.04*D[:, None]
qbase = np.array([[.60, .15, .10], [.20, .50, .15], [.10, .20, .55], [.10, .15, .20]])
q_full = np.tile(qbase[None, :, :], (L, 1, 1))
x_sh = np.r_[nu0[:-1], f_full[:, :2].ravel(), pi_full.ravel(), q_full[:, :3, :].ravel()]


def unpack_sh(x):
    nu = np.r_[x[:3], 1-x[:3].sum()]
    f = x[3:11].reshape(L, 2); f = np.c_[f, 1-f.sum(axis=1)]
    pi = x[11:23].reshape(L, J)
    q = x[23:].reshape(L, B-1, J)
    q = np.concatenate([q, (1-q.sum(axis=1))[:, None, :]], axis=1)
    return nu, f, pi, q


def sh_prob(x, pi_scale=1.):
    nu, f, pi, q = unpack_sh(x)
    pi = pi*pi_scale
    p, cells = [], []
    for v in range(L):
        for j in range(J):
            for h in range(B):
                p.append(nu[v]*f[v, j]*pi[v, j]*q[v, h, j])
                cells.append((1, v, j, h))
        for h in range(B):
            p.append(nu[v]*np.sum(f[v]*(1-pi[v])*q[v, h]))
            cells.append((0, v, -1, h))
    return np.array(p), cells


def sh_target(x):
    nu, f, _, _ = unpack_sh(x)
    return causal_target(nu, f@Y)[0]


p_sh, sh_cells = sh_prob(x_sh)
j_sh = jacobian(lambda x: sh_prob(x)[0], x_sh)
c_sh = jacobian(sh_target, x_sh)
sh = canonical_gradient(p_sh, j_sh, c_sh)
close('unrestricted_probability_normalization', p_sh.sum(), 1)
check('unrestricted_shadow_chart_full_rank', sh['rank'] == 59, sh['rank'])
close('unrestricted_gradient_derivative', j_sh.T@sh['gradient'], c_sh)
nu, f, pi, q = unpack_sh(x_sh)
tau, h0, a_v = causal_target(nu, f@Y)
rho = float(np.sum(nu[:, None]*f*pi))
dim = 2+L*B
F = np.zeros((1+L*J, dim)); F[0, :2] = [nu[A == -1].sum(), nu[A == 1].sum()]
ell = np.zeros(dim)
ell[:2] = [np.sum(nu[A == av]*D[A == av]) for av in [-1, 1]]
for v in range(L):
    for j in range(J):
        row = 1+v*J+j
        F[row, int(A[v] == 1)] = -Y[j]
        F[row, 2+v*B:2+(v+1)*B] = q[v, :, j]
score_features = np.zeros((len(p_sh), dim))
for i, (selected, v, j, hh) in enumerate(sh_cells):
    score_features[i, int(A[v] == 1)] = -(tau*D[v]+h0)
    score_features[i, 2+v*B+hh] = 1
    if selected:
        score_features[i, int(A[v] == 1)] += Y[j]/pi[v, j]
        score_features[i, 2+v*B+hh] -= 1/pi[v, j]
H = score_features.T@(p_sh[:, None]*score_features)
optimal = optimal_direction(F, ell, H)
xopt = optimal['coefficients']
phi_opt = score_features@xopt
close('variance_optimal_joint_constraints', F@xopt, 0)
close('variance_optimal_slope_normalized', ell@xopt, 1)
close('variance_optimal_joint_matches_observed_canonical_gradient', phi_opt, sh['gradient'])
close('variance_optimal_bound_matches_observed_information', optimal['bound'], sh['bound'])
Z = null_space(F)
x_euclidean = Z@(Z.T@ell)/(np.linalg.norm(Z.T@ell)**2)
phi_euclidean = score_features@x_euclidean
gap = p_sh@phi_euclidean**2-sh['bound']
check('euclidean_joint_direction_has_positive_efficiency_gap', gap > .001, gap)
close('unrestricted_variance_gap_identity', gap, p_sh@(phi_euclidean-phi_opt)**2)

# Variance decomposition and rare-label behavior under a fixed full law.
a = xopt[:2][(A > 0).astype(int)]
g = xopt[2:].reshape(L, B)
var_full = np.sum(nu[:, None]*f*a[:, None]**2*(Y[None, :]-tau*D[:, None]-h0)**2)
conditional_var_g = np.sum(q*(g[:, :, None]-a[:, None, None]*Y[None, None, :])**2, axis=1)
noise_var = np.sum(nu[:, None]*f*(1/pi-1)*conditional_var_g)
close('efficiency_variance_conditional_decomposition', p_sh@phi_opt**2, var_full+noise_var)
rare_records = []
for scale in [1., .1, .01, .001]:
    p_scaled, _ = sh_prob(x_sh, scale)
    vals, uv, fv, ss = [], [], [], []
    for selected, v, j, hh in sh_cells:
        fval = g[v, hh]-a[v]*(tau*D[v]+h0)
        uval = rho/pi[v, j]*(a[v]*Y[j]-g[v, hh]) if selected else 0.
        fv.append(fval); uv.append(uval); ss.append(selected)
        vals.append(fval+(uval/(rho*scale) if selected else 0))
    vals, uv, fv, ss = map(np.array, (vals, uv, fv, ss))
    vscore = p_scaled@vals**2
    direct = var_full+np.sum(nu[:, None]*f*(1/(scale*pi)-1)*conditional_var_g)
    close(f'rare_label_variance_identity_{scale}', vscore, direct, tol=1e-6)
    close(f'rare_label_score_centered_{scale}', p_scaled@vals, 0)
    rare_records.append({'scale': scale, 'rho': scale*rho, 'variance': vscore,
                         'rho_times_variance': scale*rho*vscore,
                         'fourth_over_variance_squared': float((p_scaled@vals**4)/vscore**2)})

# Nonzero H'ajek correction: correct weights and bridge, deliberately wrong g.
ss = np.array([c[0] for c in sh_cells], bool)
vv = np.array([c[1] for c in sh_cells])
jj = np.array([c[2] for c in sh_cells])
hh = np.array([c[3] for c in sh_cells])
ar = a[vv]; dr = D[vv]
gr = g[vv, hh]+.4+.1*hh
yr = np.where(ss, Y[np.maximum(jj, 0)], np.nan)
wr = np.where(ss, rho/pi[vv, np.maximum(jj, 0)], np.nan)
fr = gr-ar*(tau*dr+h0)
ur = np.zeros(len(ss)); ur[ss] = wr[ss]*(ar[ss]*yr[ss]-gr[ss])
cr = (p_sh@ur)/rho
chi = fr-p_sh@fr+ss/rho*(ur-cr)
psi_known_rho = fr+ur/rho
close('protected_population_drift_zero_with_wrong_recovery', p_sh@fr+cr, 0)
check('protected_limit_has_nonzero_selected_residual_mean', abs(cr) > .3, cr)
close('random_label_count_influence_correction', chi, psi_known_rho+cr*(1-ss/rho))
check('omitting_count_correction_changes_variance',
      abs(p_sh@chi**2-p_sh@psi_known_rho**2) > .01,
      p_sh@chi**2-p_sh@psi_known_rho**2)
counts = np.maximum(np.round(7000*p_sh).astype(int), 1)
index = np.repeat(np.arange(len(counts)), counts)
pn = counts/counts.sum()
rhohat = pn@ss
emp_score = pn@fr+(pn@ur)/rhohat
ztrue = ss/rho*(ur-cr)
rn = (rho/rhohat-1)*(pn@ztrue)
close('exact_normalized_empirical_expansion', emp_score, pn@chi+rn)
chat = (pn@ur)/rhohat
qemp = chi-pn@chi
chitilde = fr-pn@fr+ss/rhohat*(ur-chat)
var_delta = ss*(1/rhohat-1/rho)*(ur-cr)-(ss/rhohat-rhohat/rho)*(chat-cr)
close('exact_variance_normalization_subtraction', chitilde-qemp, var_delta)
result = evaluate(ar[index], gr[index], wr[index], np.full(len(index), h0),
                  np.zeros(len(index)), dr[index], ss[index], yr[index])
close('implemented_ratio_identity', (result.estimate-tau)*result.slope, emp_score)
close('implemented_influence_centered', result.influence_numerator.mean(), 0)
check('implemented_variance_positive', result.score_variance > 0, result.score_variance)
check('unselected_outcome_values_never_needed', np.isnan(yr[~ss]).all())

# Drift derivative and exact quadratic remainder via full-law enumeration.
rows = []
for v in range(L):
    for j in range(J):
        for hh0 in range(B):
            rows.append((v, j, hh0, nu[v]*f[v, j]*q[v, hh0, j]))
V, JJ, HB, pp = np.array(rows).T
V, JJ, HB = V.astype(int), JJ.astype(int), HB.astype(int)
pp1 = pp*pi[V, JJ]/rho
true_w = rho/pi[V, JJ]
a_base = a[V]+.12
g_base = g[V, HB]+.3
e_base = np.full(len(pp), .14)
w_base = true_w+.09*Y[JJ]
da = .13+.04*A[V]
dg = .08*(HB-1)
de = np.full(len(pp), -.06)
dw = .07+.03*Y[JJ]
# Use B-conditional expectation by averaging over the enumerated full shadow.
def tg(gvals):
    out = np.zeros_like(gvals)
    for v in range(L):
        for j in range(J):
            mask = (V == v)&(JJ == j)
            out[mask] = q[v, :, j]@gvals[mask]
    return out

def drift(aa, gg, ww, ee):
    return -pp@(aa*ee)+pp1@((ww-true_w)*(aa*Y[JJ]-tg(gg)))

Lder = -pp@(da*e_base+a_base*de)+pp1@(dw*(a_base*Y[JJ]-tg(g_base)))
Lder += pp1@((w_base-true_w)*(da*Y[JJ]-tg(dg)))
quadratic = -pp@(da*de)+pp1@(dw*(da*Y[JJ]-tg(dg)))
for step in [.01, .1, 1.]:
    observed = drift(a_base+step*da, g_base+step*dg, w_base+step*dw, e_base+step*de)
    expected = drift(a_base, g_base, w_base, e_base)+step*Lder+step**2*quadratic
    close(f'exact_nuisance_drift_expansion_{step}', observed, expected)
rg_bad = a[V]*Y[JJ]-tg(g[V, HB]+.4)
bad_v = np.ones(len(pp))
coef = pp1@(bad_v*rg_bad)
check('protected_limit_nonorthogonal_training_derivative', abs(coef) > .1, coef)
for n in [10000, 100000000]:
    value = drift(a[V], g[V, HB]+.4, true_w+n**(-.25)*bad_v, np.zeros(len(pp)))
    close(f'slow_correct_weight_drift_{n}', value, n**(-.25)*coef)

# Invalid rank / zero-label conditions raise, rather than return fake inference.
try:
    evaluate(np.ones(3), np.ones(3), np.full(3, np.nan), np.zeros(3),
             np.zeros(3), np.ones(3), np.zeros(3), np.full(3, np.nan))
except ValueError:
    check('zero_label_gate', True)
else:
    check('zero_label_gate', False)
try:
    canonical_gradient([.5, .5], np.zeros((2, 1)), np.ones(1))
except ValueError:
    check('nonidentified_target_tangent_gate', True)
else:
    check('nonidentified_target_tangent_gate', False)

summary = {'status': 'passed', 'checks': CHECKS, 'number_of_checks': len(CHECKS),
           'empirical_performance_study': False, 'monte_carlo_replications': 0,
           'affine_example': {'tau': float(taua), 'bound': aff['bound'],
                              'unprojected_score_variance': float(p_aff@phia**2),
                              'rank': aff['rank'], 'observed_cells': len(p_aff)},
           'unrestricted_example': {'tau': float(tau), 'bound': sh['bound'],
                                    'euclidean_score_variance': float(p_sh@phi_euclidean**2),
                                    'rank': sh['rank'], 'observed_cells': len(p_sh)},
           'rare_label_identity_checks': rare_records,
           'normalization_example': {'c': float(cr), 'correct_variance': float(p_sh@chi**2),
                                     'uncorrected_variance': float(p_sh@psi_known_rho**2)}}
(ROOT/'audit').mkdir(exist_ok=True)
(ROOT/'audit'/'stage3_verification.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k not in ['checks', 'rare_label_identity_checks']}, indent=2))
