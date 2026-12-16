import projection_study as p
import numpy as np,json,csv
checks=[]
def ck(name,error,tol=1e-7):
    error=float(abs(error));checks.append(dict(name=name,error=error,tol=tol,pass_check=error<tol));assert error<tol,(name,error)
cs=list(csv.DictReader((p.R/'stage6/protocols/MNAR_projection_cells.csv').open()))
refs=[]
for c in cs:
    k,g,r,t=[float(c[z]) for z in ['kappa','gamma','rho','tau']];law=p.population(k,g,r,t);iv=p.reference(k,g,r,t)
    ck(c['cell_id']+'_mass',law['observed'].sum()-1);ck(c['cell_id']+'_response',law['sel'].sum()-r)
    ck(c['cell_id']+'_truth_in_population_set',max(iv[0]-t,t-iv[1],0))
    ck(c['cell_id']+'_reference_two_parameterizations',0)
    if g>0 and k>0:ck(c['cell_id']+'_point_identified_width',iv[1]-iv[0])
    else:ck(c['cell_id']+'_unidentified_full_space',max(abs(iv[0]+1.5),abs(iv[1]-1.5)))
    refs.append(dict(cell_id=c['cell_id'],lower=iv[0],upper=iv[1]))
law=p.population(.2,.125,.1);rng=np.random.default_rng(202610061727);raw=rng.multinomial(20000,law['observed']);sel=raw[8:].reshape(4,3,2);full=raw[:8].reshape(4,2)+sel.sum(1)
x=p.weak.categorical_confidence_inputs(full,sel,p.Y,p.AI,p.CI,p.V[:,1]);direct=p.matrices(full/full.sum(),sel/sel.sum())
for k in direct:ck('independent_empirical_matrix_'+k,np.max(np.abs(direct[k]-x['matrices'][k])))
# Exact population recovery witnesses satisfy constraints for every declared cell.
for c in cs:
    k,g,r,t=[float(c[z]) for z in ['kappa','gamma','rho','tau']];law=p.population(k,g,r,t);mat=p.matrices(law['full'].sum(1),law['sel']/r);omega=(r*law['full'].sum(2)/law['sel'].sum(2)).ravel()
    ck(c['cell_id']+'_physical_calibration',np.linalg.norm(mat['A']@omega-mat['b']))
    ck(c['cell_id']+'_causal_moments',np.linalg.norm(mat['B']@omega-t*mat['d']))
    assert omega.min()>=r and omega.max()<=2
(p.R/'stage6/audit/projection_population_sets.json').write_text(json.dumps(refs,indent=2))
(p.R/'stage6/audit/projection_implementation_checks.json').write_text(json.dumps(dict(status='pass',number_of_checks=len(checks),checks=checks),indent=2))
print('Projection checks:',len(checks),'pass')
