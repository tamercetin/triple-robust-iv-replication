"""Frozen matched Stage 8 experiments, including every earlier adverse cell."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv,gzip,time,hashlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage8/code'));import pooled_recovery as pool
import adaptive_projection as adaptive
sys.path.insert(0,str(R/'stage6/code'));import projection_study as pr
old=pool.base.old

def law_for(cell,k=0):
    stress=cell.get('stress','')
    pars=[float(cell[x]) for x in ['kappa','gamma','rho','selection','violation','compression']]
    if stress=='stratum':pars[0]=.05+.10*k
    law=old.population(*pars)
    if not stress:return law
    pyv=law['full'].sum((2,3));full=np.zeros_like(law['full']);sel=np.zeros_like(full)
    for v,(z,q,c,d) in enumerate(old.V):
        for yi,y in enumerate(old.Y):
            b=.5;s=float(cell['gamma'])*(1+.2*z*q)
            if stress=='CD':b+=.1*c+.06*d
            if stress=='nonlinear':b+=.12*z*(y*y-.8)
            if stress=='stratum':b+=.06*(-1)**k;s*=.5+k/(int(cell['strata'])-1)
            hp=b+s*y;assert 0<hp<1
            for h in [0,1]:
                for bv in [0,1]:
                    ph=hp if h else 1-hp;pb=1. if bv==h else 0.
                    full[v,yi,h,bv]=pyv[v,yi]*ph*pb
                    sel[v,yi,h,bv]=full[v,yi,h,bv]*float(cell['rho'])*(1+float(cell['selection'])*y+.1*d)
    miss=full.sum(1)-sel.sum(1);rho=sel.sum()
    return dict(full=full,selected=sel,missing=miss,rho=rho,omega=rho*full.sum((2,3))/sel.sum((2,3)),observed=np.r_[miss.ravel(),sel.ravel()])

def draw(n,K,laws,rng):
    ns=rng.multinomial(n,np.ones(K)/K)
    return [old.draw(int(nn),1,law,rng)[0] for nn,law in zip(ns,laws)]

def rich_rep(cell,rep,seed):
    K=int(cell['strata']);ci=int(cell['cell_id'][1:]);laws=[law_for(cell,k) for k in range(K)]
    ns=[int(cell['n_weight'])]+[int(cell['n'])]*3
    blocks=[draw(n,K,laws,np.random.default_rng(np.random.SeedSequence([seed,81,ci,rep,b]))) for b,n in enumerate(ns)]
    w,j,h,e=blocks;common=dict(cell_id=cell['cell_id'],rep=rep,n=int(cell['n']),n_weight=int(cell['n_weight']),strata=K,stress=cell.get('stress',''),records_total=sum(ns),labels_total=sum(d['m'] for b in blocks for d in b));rows=[]
    for view in [0]+([1] if cell['panel']=='channel_compression' else []):
        suffix='_compressed' if view else ''
        try:rr=pool.base.infer(w,j,h,e,view)[0]
        except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as ex:rr=old.failure(ex)
        rows.append({**common,**rr,'method':'saturated'+suffix})
        fitted=None
        for model in ['A','selected']:
            try:
                ff=pool.fit(w,j,h,e,model,view)
                if model=='selected':fitted=ff
                rr=pool.regular(ff,'pooled_'+model)
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as ex:rr=old.failure(ex)
            rows.append({**common,**rr,'method':'pooled_'+model+suffix})
        try:
            if fitted is None:raise ValueError('selected fit unavailable')
            rr=pool.finite_bound(fitted,j,h,e,view)
        except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as ex:
            rr=pool.assess([pool.THETA],'selected_finite',full_space=1);rr.update(failed=1,reason=str(ex))
        rows.append({**common,**rr,'method':'selected_finite'+suffix})
    return rows

def projection_rep(cell,rep,seed):
    ci=int(cell['cell_id'][1:]);n=int(cell['n']);k=float(cell['kappa']);gamma=float(cell['gamma']);rho=float(cell['rho']);tau=float(cell['tau'])
    law=pr.population(k,gamma,rho,tau);truth=pr.reference(k,gamma,rho,tau)
    train=np.random.default_rng(np.random.SeedSequence([seed,82,ci,rep,0])).multinomial(n//2,law['observed'])
    test=np.random.default_rng(np.random.SeedSequence([seed,82,ci,rep,1])).multinomial(n-n//2,law['observed']);raw=train+test;rows=[]
    for method in ['coherent_CP','fixed_UL','adaptive_UL']:
        start=time.perf_counter()
        z=adaptive.project(raw,train) if method=='adaptive_UL' else pool.cp.project(raw,train,'CP' if method=='coherent_CP' else 'UL')
        cs=z['intervals'];rows.append(dict(cell_id=cell['cell_id'],rep=rep,method=method,n=n,cover=int(old.weak.contains(cs,tau)),whole_set_cover=int(any(lo<=truth[0]+1e-10 and hi>=truth[1]-1e-10 for lo,hi in cs)),width=sum(hi-lo for lo,hi in cs),full_space=int(cs==[pr.THETA]),failed=z['failed'],reason=z['reason'],set_json=json.dumps(cs),certificates=len(z['certificates']),rounds=json.dumps(z.get('rounds',[])),likelihood_gaps=json.dumps(z.get('gaps',[])),refinement_cap=int('refinement_cap' in z.get('statuses',[])),seconds=time.perf_counter()-start))
    return rows

def worker(job):
    kind,cell,start,stop,seed,out=job;rows=[];tm=time.time()
    for rep in range(start,stop):rows.extend((rich_rep if kind=='rich' else projection_rep)(cell,rep,seed))
    keys=sorted(set().union(*(r.keys() for r in rows)));p=Path(out)/f"{cell['cell_id']}_{start:04d}_{stop:04d}.csv.gz";tmp=p.with_suffix('.tmp')
    with gzip.open(tmp,'wt',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    tmp.replace(p);return dict(kind=kind,cell=cell['cell_id'],start=start,stop=stop,rows=len(rows),seconds=time.time()-tm)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['rich','projection']);p.add_argument('--diagnostic',action='store_true');p.add_argument('--reps',type=int);p.add_argument('--cells',default='');p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    protocol=json.loads((R/'stage8/protocols/protocol.json').read_text())
    if not a.diagnostic:
        freeze=json.loads((R/'stage8/protocols/implementation_freeze.json').read_text())
        for name,h in freeze['hashes'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
        assert a.reps is None and not a.cells
    cells=list(csv.DictReader((R/'stage8/protocols'/('rich_cells.csv' if a.kind=='rich' else 'projection_cells.csv')).open()))
    if a.cells:cells=[c for c in cells if c['cell_id'] in a.cells.split(',')]
    nrep=a.reps if a.diagnostic and a.reps else protocol['replications'][a.kind]
    seed=protocol['seeds']['diagnostic' if a.diagnostic else 'confirmatory'];out=R/'stage8/results'/(a.kind+('_diagnostic' if a.diagnostic else ''));out.mkdir(exist_ok=True)
    jobs=[(a.kind,c,s,min(nrep,s+10),seed,str(out)) for c in cells for s in range(0,nrep,10) if not (out/f"{c['cell_id']}_{s:04d}_{min(nrep,s+10):04d}.csv.gz").exists()]
    start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,ff in enumerate(as_completed([ex.submit(worker,j) for j in jobs]),1):print(json.dumps({**ff.result(),'done':i,'total':len(jobs),'elapsed':time.time()-start}),flush=True)
    (out/'execution.json').write_text(json.dumps(dict(complete=True,replications=nrep,seed=seed,seconds=time.time()-start),indent=2))
if __name__=='__main__':main()
