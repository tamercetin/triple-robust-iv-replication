import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,numpy as np
from scipy.linalg import null_space
import mnar_study as m
R=m.R;checks=[]
def ck(name,err,tol=1e-8):
 err=float(abs(err));checks.append({'name':name,'error':err,'tol':tol,'pass':err<tol});assert err<tol,(name,err)
pro=json.loads((R/'stage6/protocols/MNAR_protocol.json').read_text())
for c in pro['rich_cells']:
 law=m.population(*[c[k] for k in ['kappa','gamma','rho','selection','violation','compression']]);assert law['full'].min()>=0 and law['observed'].min()>=0
 ck(c['cell_id']+'_law_mass',law['observed'].sum()-1)
 pv=law['full'].sum(axis=(1,2,3));ey=law['full'].sum(axis=(2,3))@m.Y
 err=ey-pv*(.4*m.V[:,3]+(.2/.6)*m.V[:,2]);ck(c['cell_id']+'_causal_bridge',np.max(np.abs(m.PHI.T@err)))
 a=m.V[:,0]-(.3/.7)*m.V[:,1]
 ck(c['cell_id']+'_causal_centering',np.max(np.abs(m.ZETA.T@(pv*a))))
 if c['violation']==0:
  fullH=law['full'].sum(axis=3);selH=law['selected'].sum(axis=3)
  ck(c['cell_id']+'_shadow_exclusion',np.max(np.abs(fullH/fullH.sum(axis=2)[:,:,None]-selH/selH.sum(axis=2)[:,:,None])))
# Known-support definition carries no hidden parameter values.
assert m.V.shape==(16,4) and np.array_equal(m.Y,[-1,0,1])
ck('fixed_observable_alphabets',0)
# Weight nonidentification and target invariance.
law=m.population(.3,.4,.1,.5,0.,1.);pf=law['full'].sum(axis=(1,3));ps=law['selected'].sum(axis=3)/.1
aw=np.zeros((32,48))
for v in range(16):
 for h in range(2):aw[2*v+h,3*v:3*v+3]=ps[v,:,h]
kern=null_space(aw);assert kern.shape[1]==16
ck('unidentified_weight_nullity_16',0)
om=law['omega'].ravel();d=kern[:,0];om2=om+.01*d
ck('alternative_weight_calibration',np.linalg.norm(aw@om2-pf.ravel()))
ck('alternative_weight_outcome_functionals',np.max(np.abs(m.PHI.T@np.sum(ps.sum(axis=2)*(om2.reshape(16,3)-law['omega'])*m.Y,axis=1))))
assert (om2>.1).all();ck('alternative_weight_is_physical',0)
# Count-to-row equivalence: arbitrary fixed diagnostic data, no confirmatory seed.
rng=np.random.default_rng(pro['seed']['diagnostic']);data=m.draw(40000,1,law,rng)[0]
f,s=m.channel_counts(data,0);fv,fh=np.nonzero(f>=0)
fullids=np.repeat(np.arange(32),f.ravel());flat=s.reshape(48,2);selectedids=np.repeat(np.arange(96),flat.ravel())
vs=selectedids//6;ys=(selectedids//2)%3;hs=selectedids%2
xi=np.sqrt(48)*np.eye(48)[vs*3+ys];uu=np.sqrt(32)*np.eye(32)[fullids];us=np.sqrt(32)*np.eye(32)[vs*2+hs]
wm,wt=m.learn.weight_matrices(uu,us,xi)
pf,ps,pV,pVY,ckmat,dd=m.components(data,0);gu=32*pf.ravel();manual=np.zeros((32,48))
for v in range(16):
 for h in range(2):manual[2*v+h,3*v:3*v+3]=np.sqrt(32*48)*ps[v,:,h]/np.sqrt(gu[2*v+h])
ck('count_calibration_matches_row_matrix',np.max(np.abs(wm-manual)))
ck('count_rhs_matches_row_target',np.max(np.abs(wt-np.sqrt(32)*pf.ravel()/np.sqrt(gu))))
et=np.column_stack([m.PHI[vs],m.PHI[vs]*hs[:,None]])
F,ell=m.learn.joint_matrices(m.PHI[fullids//2],m.ZETA[fullids//2],m.V[fullids//2,3],xi,m.PHI[vs],et,m.Y[ys])
al,be,_=m.direction_fit(data,0,.02,'joint');coef=m.learn.fit_joint(F,ell,.02).coefficients
ck('count_joint_matches_row_coefficients',np.max(np.abs(np.r_[al,be]-coef)),1e-7)
# Exact drift identity for arbitrary nuisance coefficients, including nontrue weights.
al=np.array([.01,.8,-.2,.03]);be=rng.normal(size=8);hy=np.array([.03,.2]);hd=np.array([.1,.1]);omega=np.ones((16,3))
fit={'a':m.PHI@al,'g':m.ETA[0]@be,'hy':m.ZETA@hy,'hd':m.ZETA@hd,'omega':omega}
fv,vv,uv,ss=m.arrays(fit);p=law['observed'];drift=p@(fv-.4*vv)+p@uv/.1
p1=law['selected']/.1;pc=p1.sum(axis=(2,3));tg=np.sum(p1*fit['g'][:,None,:,:],axis=(2,3))/pc
err=fit['hy']-.4*fit['hd']-(.2/.6)*m.V[:,2];rhs=-pv@(fit['a']*err)+np.sum(pc*(omega-law['omega'])*(fit['a'][:,None]*m.Y-tg))
# pv for the reference law, not the last validation cell.
pv=law['full'].sum(axis=(1,2,3));rhs=-pv@(fit['a']*err)+np.sum(pc*(omega-law['omega'])*(fit['a'][:,None]*m.Y-tg))
ck('exact_fitted_population_drift',drift-rhs)
counts=np.r_[data['missing'].ravel(),data['sel'].ravel()];idx=np.repeat(np.arange(256),counts)
sumref=m.weak.score_summary(fv[idx],vv[idx],uv[idx],ss[idx]);rhohat=data['m']/data['n'];c=counts@uv/data['m'];pw=counts/data['n'];q=fv-pw@fv+ss/rhohat*(uv-c);rr=vv-pw@vv
cv=np.array([[pw@(q*q),pw@(q*rr)],[pw@(q*rr),pw@(rr*rr)]])
ck('count_normalized_variance_matches_row_formula',np.max(np.abs(cv-sumref['V'])))
ck('count_normalized_mean_matches_row_formula',pw@fv+c-sumref['L'])
# Immutable selected-only interface exposes no latent U or missing Y field.
assert set(data)=={'full','sel','missing','n','m'};ck('observed_count_interface_only',0)
report={'status':'pass','checks':checks,'number_of_checks':len(checks),'population_design_amendments':['MNAR_amendment_1.json','MNAR_amendment_2.json'],'empirical_performance_validation':False}
(R/'stage6/audit/mnar_implementation_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='checks'},indent=2))
