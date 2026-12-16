"""Finite-law algebra and numerical-certificate verification; no Monte Carlo study."""
from pathlib import Path
import json
import math
import numpy as np
from scipy.linalg import null_space
from stage4_inference import (quadratic_set,contains,invert_score,finite_score_band,
                             score_summary,confidence_projection,projection_branch,
                             exact_dual_certificate,exact_farkas_certificate,
                             categorical_confidence_inputs,binomial_interval)

ROOT=Path(__file__).resolve().parents[1]
CHECKS=[]


def check(name,condition,value=None):
    CHECKS.append({'name':name,'pass':bool(condition),'value':None if value is None else float(value)})
    if not condition: raise AssertionError((name,value))


def close(name,actual,expected,tol=2e-8):
    error=float(np.linalg.norm(np.asarray(actual)-np.asarray(expected)))
    check(name,error<=tol,error)


def width(intervals):
    return sum(b-a for a,b in intervals)


# Exhaust the algebraic sign/discriminant branches, retaining the set topology.
cases=[('bounded',1,0,-1,1),('empty',1,0,1,0),('two_rays',-1,0,1,2),
       ('all',-1,0,-1,1),('singleton',1,-2,1,1),('downward_double_root',-1,2,-1,1),
       ('left_halfline',0,1,-1,1),('right_halfline',0,-1,1,1),
       ('zero_polynomial',0,0,0,1),('constant_reject',0,0,1,0)]
for name,a,b,c,count in cases:
    intervals=quadratic_set(a,b,c)
    check(name+'_topology',len(intervals)==count)
    points=np.linspace(-4,4,321)
    error=sum(contains(intervals,t)!=(a*t*t+b*t+c <= 1e-14) for t in points)
    close(name+'_inequality_membership',error,0)

# Stable positive-semidefinite covariance; unbiased and biased analytic inversion.
V=np.array([[1.2,.14],[.14,.3]])
for l,j,b0,b1 in [(.2,1.,0.,0.),(.7,.015,0.,0.),(.7,.03,.1,.02),(-.3,0.,.2,.05)]:
    ci=invert_score(l,j,V,100,1.96,b0,b1)
    pts=np.linspace(-20,20,1703)
    discrepancy=0
    for t in pts:
        left=abs(l-t*j);right=b0+b1*abs(t)+1.96*math.sqrt(max(0.,V[0,0]-2*t*V[0,1]+t*t*V[1,1])/100)
        if abs(left-right)>1e-9:
            discrepancy+=contains(ci,t)!=(left<=right)
    close(f'analytic_biased_inversion_{l}_{j}_{b0}_{b1}',discrepancy,0)
    loose=invert_score(l,j,V,100,1.96,b0+.1,b1+.01)
    check(f'sensitivity_monotonicity_{l}_{j}_{b0}_{b1}',
          all(not contains(ci,t) or contains(loose,t) for t in pts))

# Actual label-count normalization and null-specific variance, no root needed.
f0=np.array([.2,-.1,.7,-.4,.15,.31]);v=np.array([1,-1,.5,-.5,.2,-.2])
ss=np.array([1,0,1,0,0,1]);u=np.array([.4,np.nan,-.8,np.nan,np.nan,.6])
sm=score_summary(f0,v,u,ss)
close('zero_empirical_slope_permitted',sm['J'],0)
close('normalization_intercept',sm['L'],f0.mean()+u[ss==1].mean())
close('centered_score_q',sm['q'].mean(),0)
for t in [-2.,0.,1.3]:
    direct=f0-t*v-np.mean(f0-t*v)
    direct[ss==1]+=(u[ss==1]-sm['c'])/sm['rho']
    close(f'candidate_variance_identity_{t}', np.mean(direct**2),
          sm['V'][0,0]-2*t*sm['V'][0,1]+t*t*sm['V'][1,1])
zero=score_summary(f0,v,np.full(6,np.nan),np.zeros(6))
check('zero_labels_summary_gate',not zero['available'])
check('zero_labels_band_returns_full_space',finite_score_band(1,0,6,0,(1,1,1))==[(-math.inf,math.inf)])

A_vals=np.array([-1.,-1.,1.,1.]);D_vals=np.array([-1.,1.,-1.,1.]);Y_vals=np.array([-1.,0.,1.])


def full_and_observed(tau=.8,kappa=.2,gamma=.1,rho=.2):
    nu=(1+kappa*A_vals*D_vals)/4
    f=np.stack([1/3-tau*kappa*A_vals/2,np.full(4,1/3),1/3+tau*kappa*A_vals/2],axis=1)
    pi=rho/(3*f)
    q=.5+gamma*(Y_vals[None,:]-tau*kappa*A_vals[:,None])
    obs=[];cells=[];full=[]
    for v in range(4):
        for yy in range(3):
            for hh in [0,1]:
                mass=nu[v]*f[v,yy]*(q[v,yy] if hh else 1-q[v,yy])
                full.append((v,yy,hh,mass,pi[v,yy]))
                cells.append((1,v,yy,hh));obs.append(mass*pi[v,yy])
        for hh in [0,1]:
            cells.append((0,v,-1,hh))
            obs.append(nu[v]*np.sum(f[v]*(1-pi[v])*(q[v] if hh else 1-q[v])))
    return np.array(obs),cells,nu,f,pi,q,full


def moments(prob,cells):
    ss=np.array([x[0] for x in cells],bool);rho=prob@ss
    U=np.zeros((len(prob),12));XI=np.zeros((len(prob),12))
    AA=np.zeros((len(prob),2));Z=np.ones((len(prob),1));yy=np.zeros(len(prob));dd=np.zeros(len(prob))
    for i,(sel,v,j,h) in enumerate(cells):
        U[i,2*v+h]=1;U[i,8+v]=1;AA[i,int(A_vals[v]>0)]=1;dd[i]=D_vals[v]
        if sel: XI[i,3*v+j]=1;yy[i]=Y_vals[j]
    prob1=prob*ss/rho
    matA=U.T@(prob1[:,None]*XI);bv=prob@U
    matB=(AA*yy[:,None]).T@(prob1[:,None]*XI)
    dv=prob@(AA*dd[:,None]);Q=AA.T@(prob[:,None]*Z)
    return matA,bv,matB,dv,Q,rho


def projection(mats,n=100000,m=None,radii=(0.,0.),deltaB=0.,deltaC=0.,theta=(-1.5,1.5)):
    matA,bv,matB,dv,Q,rho=mats
    if m is None:m=int(n*rho)
    return confidence_projection(matA,bv,matB,dv,Q,n,m,rho,2.,.5,1.,1.,
                                 deltaB=deltaB,deltaC=deltaC,theta=theta,radii=radii)


p,cells,nu,f,pi,q,full=full_and_observed()
mats=moments(p,cells);matA,bv,matB,dv,Q,rho=mats
w=(3*f).ravel()
close('observed_law_normalized',p.sum(),1)
close('physical_weight_calibration',matA@w,bv)
close('causal_bridge_matrix_identity',matB@w-.8*dv,0)
check('physical_weight_positivity',w.min()>=rho and w.max()<=2.)
check('selection_not_identified',np.linalg.matrix_rank(matA)<matA.shape[1],np.linalg.matrix_rank(matA))
direction=null_space(matA)[:,0]
wa=w+.015*direction
close('nonunique_physical_weights_same_observed_calibration',matA@wa,bv)
close('nonunique_physical_weights_same_causal_moment',matB@wa,matB@w)
check('alternate_weight_is_physical',wa.min()>=rho and wa.max()<=2.)
exact=projection(mats)
check('sharp_population_projection_contains_true_target',contains(exact['intervals'],.8))
check('sharp_population_projection_point_identified',width(exact['intervals'])<1e-7,width(exact['intervals']))
check('population_projection_uses_outward_certificates',
      all(b['status'] in ['certified empty','outer certified bounds'] for b in exact['branches']))

# Loss of either source of identifying information keeps the whole parameter set.
for kappa,gamma,name in [(0.,.1,'zero_causal_relevance'),(.2,0.,'zero_recovery'),(0.,0.,'both_zero')]:
    pp,cc,*_=full_and_observed(kappa=kappa,gamma=gamma)
    ci=projection(moments(pp,cc))
    check(name+'_retains_all_scientific_values',ci['intervals']==[(-1.5,1.5)])
    pp1,*_=full_and_observed(tau=-.7,kappa=kappa,gamma=gamma)
    close(name+'_observational_equivalence',pp,pp1)

# Sensitivity envelopes expand the set, while V-marginal restrictions stay exact.
delta=np.r_[np.full(8,.002),np.zeros(4)]
sensitive=projection(mats,deltaB=delta,deltaC=.001)
check('sensitivity_projection_contains_nominal_target',contains(sensitive['intervals'],.8))
check('sensitivity_projection_expands_width',width(sensitive['intervals'])>width(exact['intervals'])+.01,
      width(sensitive['intervals']))

# Deterministic realizable counts, not Monte Carlo. Check the confidence event
# and its simultaneous preservation of several compatible weight witnesses.
counts=np.maximum(np.round(1000000*p).astype(int),1);pn=counts/counts.sum()
emp=moments(pn,cells);n=int(counts.sum());m=int(np.dot(counts,[c[0] for c in cells]))
ci=projection(emp,n=n,m=m,radii=None)
eN,eM=ci['eN'],ci['eM']
check('realizable_count_array_coefficient_event',
      np.max(abs(emp[0]-matA))<=eM and np.max(abs(emp[1]-bv))<=eN and
      np.max(abs(emp[2]-matB))<=2*eM and np.max(abs(emp[3]-dv))<=2*eN and
      np.max(abs(emp[4]-Q))<=eN and abs(emp[5]-rho)<=eN)
check('confidence_projection_contains_population_target',contains(ci['intervals'],.8))
for ww,name in [(w,'first'),(wa,'alternate')]:
    G,gg,bb,target=projection_branch(*emp[:5],ci['rho_lower'],2.,.5,eN,eM,1.,1.,0.,0.,1,(-1.5,1.5))
    zz=np.r_[ww,0.,0.,.8]
    check(name+'_compatible_law_in_sample_polyhedron',np.max(G@zz-gg)<=1e-12,np.max(G@zz-gg))
zero_proj=confidence_projection(None,None,None,None,None,20,0,0.,2.,.5,1.,1.,theta=(-2.,3.))
check('projection_zero_label_fallback',zero_proj['intervals']==[(-2.,3.)])

# Exact binomial primitive bands retain known cell structure and sign propagation.
fc=np.zeros((4,2),int);sc=np.zeros((4,3,2),int)
for count,(sel,v0,j0,h0) in zip(counts,cells):
    fc[v0,h0]+=count
    if sel:sc[v0,j0,h0]+=count
cp=categorical_confidence_inputs(fc,sc,Y_vals,(A_vals>0).astype(int),np.zeros(4,int),D_vals)
cp_mats=cp['matrices'];cp_err=cp['errors']
for key,point,true in zip(['A','b','B','d','Q'],emp[:5],mats[:5]):
    close('binomial_input_matrix_'+key,cp_mats[key],point)
    check('propagated_coefficient_confidence_event_'+key,
          np.all(abs(cp_mats[key]-true)<=cp_err[key]+1e-14))
check('binomial_frequency_lower_bound',cp['rho_lower']<=rho<=cp['rho_upper'])
cp_ci=confidence_projection(cp_mats['A'],cp_mats['b'],cp_mats['B'],cp_mats['d'],cp_mats['Q'],
                           cp['N'],cp['M'],cp['rhohat'],2.,.5,1.,1.,theta=(-1.5,1.5),
                           radii=(0.,0.),error_bounds=cp_err,rho_lower_override=cp['rho_lower'])
check('binomial_projection_covers_true_target',contains(cp_ci['intervals'],.8))
check('binomial_projection_retains_coefficient_structure',width(cp_ci['intervals'])<width(ci['intervals']),
      width(cp_ci['intervals']))
check('binomial_zero_and_full_count_boundaries',
      binomial_interval(0,10,.05)[0]==0 and binomial_interval(10,10,.05)[1]==1)

# Exact weak-duality certificates, including stationarity repair for unbounded t.
G=np.array([[1.,0.],[-1.,0.],[1.,-1.],[0.,-1.]])
gg=np.array([2.,-1.,0.,0.]);bounds=np.array([2.,math.inf]);cost=np.array([0.,1.])
cert=exact_dual_certificate(G,gg,cost,[0.,1.,1.+1e-11,0.],bounds,1)
check('dual_unbounded_target_residual_exactly_zero',cert['target_residual']=='0')
check('dual_rounding_certificate_outward',cert['bound']<=1. and cert['bound']>1.-1e-8,cert['bound'])
bad=exact_dual_certificate(G,gg,cost,[0.,0.,0.,0.],bounds,1)
check('uncertified_endpoint_rejected',bad is None)
fg=np.array([[1.,0.],[-1.,0.],[0.,-1.]])
fb=np.array([0.,-1.,0.])
farkas=exact_farkas_certificate(fg,fb,[.5,.5,0.],bounds,1)
check('exact_infeasibility_certificate',farkas['certified_empty'],farkas['margin'])
fnot=exact_farkas_certificate(fg,np.array([2.,-1.,0.]),[.5,.5,0.],bounds,1)
check('feasible_system_not_declared_empty',not fnot['certified_empty'])

# KL and joint-strength bound on prespecified finite support, with exact summation.
kl_records=[]
for kappa in [.04,.2]:
    for gamma in [.015,.1]:
        for rh in [.025,.2]:
            p0,*_=full_and_observed(tau=-.6,kappa=kappa,gamma=gamma,rho=rh)
            p1,*_=full_and_observed(tau=.9,kappa=kappa,gamma=gamma,rho=rh)
            kl=float(p0@np.log(p0/p1));bound=8*rh*kappa*kappa*gamma*gamma*1.5**2
            tv=.5*np.abs(p0-p1).sum()
            name=f'{kappa}_{gamma}_{rh}'
            check('KL_bound_'+name,kl<=bound+1e-14,kl/bound)
            check('TV_bound_'+name,tv<=2*math.sqrt(rh)*kappa*gamma*1.5+1e-14,tv)
            kl_records.append({'kappa':kappa,'gamma':gamma,'rho':rh,'KL':kl,'KL_upper':bound,'TV':tv})

# Verify the observable probabilities, endogeneity, and benchmark moment directly.
selected_y=np.zeros((4,3));mean_h=np.zeros(4);cov_de=np.zeros(2)
for v,j,h,mass,piv in full:
    selected_y[v,j]+=mass*piv/nu[v]
    mean_h[v]+=mass*h/nu[v]
close('selected_outcome_law_uniform',selected_y,np.full((4,3),rho/3))
close('shadow_marginal_carries_no_target_information',mean_h,.5)
close('endogeneity_conditional_covariance',
      sum(nu[v]*f[v,j]*(D_vals[v]-.2*A_vals[v])*(Y_vals[j]-.8*D_vals[v])
          for v in range(4) for j in range(3)), -.8*(1-.2**2))
selected_benchmark=sum(p[i]*A_vals[v]*(h-.1*Y_vals[j]) for i,(s,v,j,h) in enumerate(cells) if s)/rho
close('benchmark_selected_moment',selected_benchmark,-.1*.8*.2)
for tt in [-1.,0.,.8,1.2]:
    close(f'benchmark_slope_identity_{tt}',selected_benchmark+.1*tt*np.dot(nu,A_vals*D_vals),.1*.2*(tt-.8))

# Exact sensitivity identity without shadow exclusion, from an altered selection law.
ar=[];gr=[];ur=[];pr=[];p1r=[];wr=[];yy=[]
nu,f=full_and_observed()[2:4]
raw=[]
for v in range(4):
    for j in range(3):
        qb=.5+.1*(Y_vals[j]-.8*.2*A_vals[v])
        for h in [0,1]:
            mass=nu[v]*f[v,j]*(qb if h else 1-qb)
            sel=.25+.035*Y_vals[j]+.04*(h-qb)
            raw.append((v,j,h,mass,sel,qb))
raw=np.array(raw);vv,jj,hh=raw[:,:3].T.astype(int);prob=raw[:,3];pis=raw[:,4]
rho_s=prob@pis;prob1=prob*pis/rho_s
pi_y=.25+.035*Y_vals[jj];omega0=rho_s/pi_y
a=A_vals[vv];gfun=a*(hh-.5)/.1+.2;weights=omega0+.03*Y_vals[jj]
fscore=gfun-a*(.8*D_vals[vv]);uscore=weights*(a*Y_vals[jj]-gfun)
drift=prob@fscore+prob1@uscore
rg=np.zeros(len(prob));delta_s=np.zeros(len(prob))
for v0 in range(4):
    for j0 in range(3):
        mask=(vv==v0)&(jj==j0)
        tg=(prob1[mask]@gfun[mask])/prob1[mask].sum()
        rg[mask]=a[mask]*Y_vals[jj[mask]]-tg
    for h0 in [0,1]:
        mask=(vv==v0)&(hh==h0)
        delta_s[mask]=(prob1[mask]@omega0[mask])/prob[mask].sum()-1
expected=prob1@((weights-omega0)*rg)-prob@(delta_s*gfun)
close('shadow_violation_exact_drift_identity',drift,expected)
check('shadow_violation_not_silently_zero',abs(prob@(delta_s*gfun))>.005,prob@(delta_s*gfun))

summary={'status':'passed','number_of_checks':len(CHECKS),'checks':CHECKS,
         'monte_carlo_replications':0,'empirical_validation':False,
         'population_projection':exact['intervals'],
         'sensitivity_projection':sensitive['intervals'],
         'deterministic_count_projection':ci['intervals'],
         'binomial_count_projection':cp_ci['intervals'],
         'coefficient_confidence_event_verified':True,'KL_checks':kl_records,
         'optimization_note':'Dual certificates are exact for the supplied dyadic coefficient arrays; no end-to-end rounding claim.'}
(ROOT/'audit').mkdir(exist_ok=True)
(ROOT/'audit/stage4_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k not in ['checks','KL_checks']},indent=2))
