"""Derivative and covariance checks before the frozen simulation is run."""
import json, time
import numpy as np
import simulation as s
rng=np.random.default_rng(2026100500)
errors=[]
for regime in s.REGIMES:
 cell=dict(s.PROTOCOL['cells'][0],regime=regime,labels=500,strength=3)
 tr,cov,kap=s.population(cell);pc,qc,coh,learned=s.REGIMES[regime];rho=.1
 mom,mm,mc=s.gaussian_aggregate(rng,5000,cov[:4,:4])
 x,lab,y=s.sample_records(rng,5000,tr,rho,.6)
 xe,se,ye=s.sample_records(rng,5000,tr,rho,.6)
 alpha,beta,mu,IFa,IFb,IFmu,clip=s.fit_nuisance(x,lab,y,rho,pc,qc)
 params,T,jac=s.map_log_moments(mom,mu,coh,learned)
 numeric=np.empty_like(jac)
 for j in range(len(mom)):
  shifted=mom.astype(complex);shifted[j]+=1e-25j
  numeric[:,j]=s.map_log_moments(shifted,mu,coh,learned,jacobian=False)[0].imag/1e-25
 assert np.allclose(jac,numeric,atol=2e-10,rtol=2e-10),(regime,np.max(abs(jac-numeric)))
 coef,grad,gc,gua,gub,clip=s.eval_score(xe,se,ye,rho,s.REGIMES[regime],alpha,beta,params)
 predicted=IFa@gua+IFb@gub-(IFmu@(T.T@gc) if coh else 0)
 b,c,f,xq=s.features(x,pc,qc);L=len(x)
 def weighted_score(weights):
  aa=np.linalg.solve(f.T@(weights[:,None]*f),f.T@(weights*lab/rho))
  sel=lab==1
  bb=np.linalg.solve(xq[sel].T@(weights[sel,None]*xq[sel]),xq[sel].T@(weights[sel]*y[sel]))
  arr=s.nuisance_arrays(x,lab,y,aa,bb,rho,pc,qc)
  muv=np.sum(weights[:,None]*b*arr[7][:,None],axis=0)/L
  par,TT=s.map_log_moments(mom,muv,coh,learned,jacobian=False)
  return s.eval_score(xe,se,ye,rho,s.REGIMES[regime],aa,bb,par)[0].mean(0)
 worst=0
 for j in [np.flatnonzero(lab)[0],np.flatnonzero(lab==0)[0]]:
  e=1e-8;direction=-np.ones(L);direction[j]+=L
  direct=(weighted_score(1+e*direction)-weighted_score(1-e*direction))/(2*e)
  err=abs(direct[0]-predicted[j]);worst=max(worst,err)
  assert np.isclose(direct[0],predicted[j],rtol=3e-5,atol=3e-5),(regime,direct,predicted[j])
  assert abs(direct[1])<1e-7
 errors.append({'regime':regime,'log_moment_jacobian_max_error':float(np.max(abs(jac-numeric))),
                'nuisance_pipeline_derivative_max_error':float(worst)})
# Independent normal moment identities with a nonzero mean.
mean=np.array([.2,-.4]);cov=np.diag([2.,3.]);Om=s.gaussian_moment_cov(mean,cov)
assert np.isclose(Om[2,2],2*2**2+4*.2**2*2)
assert np.isclose(Om[2,5],0)
assert np.isclose(Om[0,3],mean[1]*2)
assert np.linalg.eigvalsh(Om)[0]>-1e-10
# Distributional check of exact aggregate sampler using an independent validation seed.
tr,cov,kap=s.population(s.PROTOCOL['cells'][0]);target=np.r_[np.zeros(4),cov[:4,:4].ravel()]
Ncheck=3000;Mcheck=100;draws=np.array([s.gaussian_aggregate(rng,Mcheck,cov[:4,:4])[0] for _ in range(Ncheck)])
expected=s.gaussian_moment_cov(np.zeros(4),cov[:4,:4])/Mcheck
se=np.sqrt(np.diag(expected)/Ncheck)
maxz=float(np.max(abs(draws.mean(0)-target)/se))
assert maxz<5
relative=float(np.linalg.norm(np.cov(draws.T)-expected)/np.linalg.norm(expected))
assert relative<.12
# All regimes execute without a failure in a validation replication; no coverage-based tuning.
start=time.perf_counter()
for regime in s.REGIMES:
 cell=dict(s.PROTOCOL['cells'][0],regime=regime)
 ans=s.one_rep(cell,0,seed=2026100500)
 assert not any(r['failure'] for r in ans),(regime,ans)
 assert ans[1]['root']==ans[2]['root']
result={'derivatives':errors,'aggregate_distribution_check':{'draws':Ncheck,'rows_per_draw':Mcheck,'maximum_mean_z':maxz,'relative_covariance_error':relative},
        'all_regimes_execute':True,'scope':'Independent validation seed; no method was tuned to coverage outcomes.',
        'five_validation_replications_seconds':time.perf_counter()-start}
(s.ROOT/'validation_results.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
