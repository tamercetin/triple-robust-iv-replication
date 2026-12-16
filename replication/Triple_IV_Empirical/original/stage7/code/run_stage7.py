"""Independent Stage 7 confirmation with unchanged Stage 6 adverse cells."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv,gzip,hashlib,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage7/code'));import repaired_mnar as repair
import coherent_projection as coherent
old=repair.old
sys.path.insert(0,str(R/'stage6/code'));import projection_study as proj

def rich_rep(cell,rep,seed):
    law=old.population(*[float(cell[x]) for x in ['kappa','gamma','rho','selection','violation','compression']])
    ci=int(cell['cell_id'][1:]);K=int(cell['strata']);ns=[int(cell['n_weight'])]+[int(cell['n'])]*3
    w,j,h,e=[old.draw(n,K,law,np.random.default_rng(np.random.SeedSequence([seed,7,ci,rep,b]))) for b,n in enumerate(ns)]
    common=dict(cell_id=cell['cell_id'],rep=rep,panel=cell['panel'],n=int(cell['n']),n_weight=int(cell['n_weight']),strata=K,records_total=sum(ns),labels_total=sum(d['m'] for block in [w,j,h,e] for d in block))
    rows=[]
    for method in ['joint','sequential','MAR_diagnostic']:
        try:
            if method=='MAR_diagnostic':fit=old.fit_mar(w,j,h);mode='mar'
            else:fit=old.fit_mnar(w,j,h,0,method);mode='mnar'
            rr=old.moment_values(fit,e,law,mode)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as ex:rr=old.failure(ex)
        rows.append({**common,**rr,'method':method})
    for view in [0]+([1] if cell['panel']=='channel_compression' else []):
        suffix='_compressed' if view else ''
        try:out=repair.infer(w,j,h,e,view=view,gate_z=4.)
        except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as ex:
            out=[{**old.failure(ex),'method':method} for method in ['repaired_full','repaired_omit_training']]
        rows.extend({**common,**rr,'method':rr['method']+suffix} for rr in out)
    return rows

def projection_rep(cell,rep,seed):
    n=int(cell['n']);ci=int(cell['cell_id'][1:]);k=float(cell['kappa']);g=float(cell['gamma']);rho=float(cell['rho']);tau=float(cell['tau'])
    law=proj.population(k,g,rho,tau);truth=proj.reference(k,g,rho,tau)
    # Two independent multinomials are exactly the observations in a random
    # fixed-size split of an iid sample; all methods receive their pooled counts.
    train=np.random.default_rng(np.random.SeedSequence([seed,8,ci,rep,0])).multinomial(n//2,law['observed'])
    test=np.random.default_rng(np.random.SeedSequence([seed,8,ci,rep,1])).multinomial(n-n//2,law['observed']);raw=train+test
    miss=raw[:8].reshape(4,2);sel=raw[8:].reshape(4,3,2);full=miss+sel.sum(1);m=int(sel.sum())
    inp=old.weak.categorical_confidence_inputs(full,sel,proj.Y,proj.AI,proj.CI,proj.V[:,1]);rows=[]
    for method in ['projection_CP','coherent_CP','coherent_UL']:
        start=time.perf_counter()
        try:
            if method=='projection_CP':
                z=old.weak.confidence_projection(**inp['matrices'],n=n,mselected=m,rhohat=m/n,W=2.,H=1.,ystar=1.,dstar=1.,theta=proj.THETA,error_bounds=inp['errors'],radii=(0.,0.),rho_lower_override=inp['rho_lower'])
                iv=z['intervals'];fail=int(any('fallback' in b['status'] for b in z['branches']));reason=';'.join(b['status'] for b in z['branches']) if fail else ''
                cert=sum(sum('exact_bound' in c for c in b.get('certificates',[]) if c) for b in z['branches']);penalty=np.nan
            else:
                z=coherent.project(raw,train,method.split('_')[1]);iv=z['intervals'];fail=z['failed'];reason=z['reason'];cert=len(z['certificates']);penalty=max((c['residual_penalty'] for c in z['certificates']),default=np.nan)
            cs=iv
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as ex:cs=[proj.THETA];fail=1;reason=str(ex);cert=0;penalty=np.nan
        rows.append(dict(cell_id=cell['cell_id'],rep=rep,method=method,n=n,labels=m,cover=int(old.weak.contains(cs,tau)),whole_set_cover=int(any(lo<=truth[0]+1e-10 and hi>=truth[1]-1e-10 for lo,hi in cs)),width=sum(hi-lo for lo,hi in cs),full_space=int(cs==[proj.THETA]),empty=int(not cs),failed=fail,reason=reason,set_json=json.dumps(cs),population_lo=truth[0],population_hi=truth[1],endpoint_certificates=cert,max_dual_residual_penalty=penalty,seconds=time.perf_counter()-start))
    return rows

def worker(job):
    kind,cell,start,stop,seed,out=job;rows=[];tm=time.time()
    for rep in range(start,stop):rows.extend((rich_rep if kind=='rich' else projection_rep)(cell,rep,seed))
    keys=sorted(set().union(*(r.keys() for r in rows)));p=Path(out)/f"{cell['cell_id']}_{start:04d}_{stop:04d}.csv.gz";tmp=p.with_suffix('.tmp')
    with gzip.open(tmp,'wt',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    tmp.replace(p);return dict(kind=kind,cell=cell['cell_id'],start=start,stop=stop,rows=len(rows),seconds=time.time()-tm)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['rich','projection']);p.add_argument('--workers',type=int,default=6);p.add_argument('--diagnostic',action='store_true');p.add_argument('--reps',type=int);p.add_argument('--cells',default='');args=p.parse_args()
    protocol=json.loads((R/'stage7/protocols/protocol.json').read_text())
    if not args.diagnostic:
        freeze=json.loads((R/'stage7/protocols/implementation_freeze.json').read_text())
        for k,v in freeze['hashes'].items():assert hashlib.sha256((R/k).read_bytes()).hexdigest()==v,k
        assert args.reps is None
    name='MNAR_cells.csv' if args.kind=='rich' else 'MNAR_projection_cells.csv'
    cells=list(csv.DictReader((R/'stage6/protocols'/name).open()))
    if args.cells:cells=[c for c in cells if c['cell_id'] in args.cells.split(',')]
    nrep=args.reps if args.diagnostic and args.reps else protocol['replications'][args.kind]
    seed=protocol['seed']['diagnostic' if args.diagnostic else 'confirmatory']
    out=R/'stage7/results'/(args.kind+('_diagnostic' if args.diagnostic else ''));out.mkdir(exist_ok=True)
    jobs=[(args.kind,c,s,min(nrep,s+20),seed,str(out)) for c in cells for s in range(0,nrep,20) if not (out/f"{c['cell_id']}_{s:04d}_{min(nrep,s+20):04d}.csv.gz").exists()]
    started=time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,f in enumerate(as_completed([ex.submit(worker,j) for j in jobs]),1):print(json.dumps({**f.result(),'batches_done':i,'batches_total':len(jobs),'elapsed':time.time()-started}),flush=True)
    (out/'execution.json').write_text(json.dumps(dict(complete=True,kind=args.kind,replications=nrep,seed=seed,elapsed=time.time()-started,workers=args.workers),indent=2))
if __name__=='__main__':main()
