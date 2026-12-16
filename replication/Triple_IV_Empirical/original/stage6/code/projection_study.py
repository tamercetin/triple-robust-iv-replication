"""Frozen finite-support MNAR confidence projection; independent mass-LP reference."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from scipy.optimize import linprog
from pathlib import Path
import json,csv,gzip,time,sys,hashlib,itertools
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'mnar/development_sources/stage4/code'))
import stage4_inference as weak
V=np.array(list(itertools.product([-1.,1.],repeat=2)));Y=np.array([-1.,0.,1.]);AI=(V[:,0]>0).astype(int);CI=np.zeros(4,dtype=int);THETA=(-1.5,1.5)

def matrices(full,sel):
    A=np.zeros((12,12));b=np.r_[full.ravel(),full.sum(1)];B=np.zeros((2,12));d=np.zeros(2);Q=np.zeros((2,1))
    for v in range(4):
        for y in range(3):
            j=3*v+y;A[2*v:2*v+2,j]=sel[v,y];A[8+v,j]=sel[v,y].sum();B[AI[v],j]=Y[y]*sel[v,y].sum()
        d[AI[v]]+=V[v,1]*full[v].sum();Q[AI[v],0]+=full[v].sum()
    return dict(A=A,b=b,B=B,d=d,Q=Q)

@lru_cache(None)
def population(kappa,gamma,rho,tau=.8):
    full=np.zeros((4,3,2));selected=np.zeros_like(full)
    for v,(a,d) in enumerate(V):
        pv=.25*(1+kappa*a*d);py=np.array([1/3-tau*kappa*a/2,1/3,1/3+tau*kappa*a/2])
        for j,y in enumerate(Y):
            ph=.5+gamma*(y-tau*kappa*a);selprob=rho/(3*py[j]);assert 0<ph<1 and 0<selprob<1
            full[v,j]=pv*py[j]*np.array([1-ph,ph]);selected[v,j]=full[v,j]*selprob
    missing=full.sum(1)-selected.sum(1);assert abs(selected.sum()-rho)<1e-12
    return dict(full=full,sel=selected,missing=missing,rho=rho,observed=np.r_[missing.ravel(),selected.ravel()])

def independent_identified_set(law,W=2.,H=1.):
    # Unknowns x(v,y)=P(V=v,Y=y,S=0), constant h, target t.
    # Independent physical-mass parameterization, no recovery weights.
    full,sel,rho=law['full'],law['sel'],law['rho'];ch=sel/sel.sum(2)[:,:,None];p1=sel.sum(2)/rho
    E=[];rhs=[]
    for v in range(4):
        for b in range(2):
            row=np.zeros(14);row[3*v:3*v+3]=ch[v,:,b];E.append(row);rhs.append(law['missing'][v,b])
    for a in range(2):
        row=np.zeros(14);vs=np.where(AI==a)[0]
        for v in vs:row[3*v:3*v+3]=Y
        row[12]=-full[vs].sum();row[13]=-sum(V[v,1]*full[v].sum() for v in vs)
        E.append(row);rhs.append(-sum(sel[v].sum(1)@Y for v in vs))
    bounds=[(0.,float(x)) for x in ((W-rho)*p1).ravel()]+[(-H,H),THETA];ends=[]
    for sign in [1.,-1.]:
        obj=np.r_[np.zeros(13),sign];res=linprog(obj,A_eq=E,b_eq=rhs,bounds=bounds,method='highs')
        if not res.success:raise RuntimeError('population mass LP '+res.message)
        ends.append(float(res.x[-1]))
    return tuple(ends)

@lru_cache(None)
def reference(kappa,gamma,rho,tau=.8):
    law=population(kappa,gamma,rho,tau);iv=independent_identified_set(law)
    mat=matrices(law['full'].sum(1),law['sel']/rho)
    z=weak.confidence_projection(**mat,n=1,mselected=1,rhohat=rho,W=2.,H=1.,ystar=1.,dstar=1.,theta=THETA,radii=(0.,0.),rho_lower_override=rho)
    assert z['intervals'] and abs(z['intervals'][0][0]-iv[0])<1e-7 and abs(z['intervals'][-1][1]-iv[1])<1e-7,(iv,z['intervals'])
    return iv

def one_rep(cell,rep,entropy):
    n=int(cell['n']);rho=float(cell['rho']);k=float(cell['kappa']);g=float(cell['gamma']);tau=float(cell['tau']);ci=int(cell['cell_id'][1:]);law=population(k,g,rho,tau);truth=reference(k,g,rho,tau)
    rng=np.random.default_rng(np.random.SeedSequence([entropy,2,ci,rep,0]));raw=rng.multinomial(n,law['observed']);miss=raw[:8].reshape(4,2);sel=raw[8:].reshape(4,3,2);full=miss+sel.sum(1);m=int(sel.sum())
    inp=weak.categorical_confidence_inputs(full,sel,Y,AI,CI,V[:,1]);rows=[]
    for method in ['projection_CP','projection_Hoeffding','plug_in_projection']:
        fail=0;reason='';statuses=[];start=time.perf_counter();certs=0
        try:
            if m==0:iv=[THETA];fail=1;reason='zero labels'
            else:
                extra={}
                if method=='projection_CP':extra=dict(error_bounds=inp['errors'],radii=(0.,0.),rho_lower_override=inp['rho_lower'])
                elif method=='plug_in_projection':extra=dict(radii=(0.,0.),rho_lower_override=m/n)
                res=weak.confidence_projection(**inp['matrices'],n=n,mselected=m,rhohat=m/n,W=2.,H=1.,ystar=1.,dstar=1.,theta=THETA,**extra);iv=res['intervals'];statuses=[b['status'] for b in res['branches']]
                certs=sum(sum('exact_bound' in c for c in b.get('certificates',[]) if c) for b in res['branches'])
                fail=int(any('fallback' in x for x in statuses));reason=';'.join(statuses) if fail else ''
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as e:iv=[THETA];fail=1;reason=str(e)
        whole=any(lo<=truth[0]+1e-10 and hi>=truth[1]-1e-10 for lo,hi in iv)
        rows.append(dict(cell_id=cell['cell_id'],rep=rep,method=method,n=n,labels=m,cover=int(weak.contains(iv,tau)),whole_set_cover=int(whole),width=sum(hi-lo for lo,hi in iv),full_space=int(iv==[THETA]),empty=int(not iv),disconnected=int(len(iv)>1),failed=fail,reason=reason,set_json=json.dumps(iv),population_lo=truth[0],population_hi=truth[1],solver_status=';'.join(statuses),endpoint_certificates=certs,seconds=time.perf_counter()-start))
    return rows

def worker(job):
    cell,start,stop,entropy,out=job;rows=[];t=time.time()
    for rep in range(start,stop):rows.extend(one_rep(cell,rep,entropy))
    path=Path(out)/f"{cell['cell_id']}_{start:04d}_{stop:04d}.csv.gz";tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path);return dict(cell=cell['cell_id'],start=start,stop=stop,rows=len(rows),seconds=time.time()-t)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--reps',type=int,default=500);p.add_argument('--diagnostic',action='store_true');p.add_argument('--cells',default='');args=p.parse_args();pro=json.loads((R/'stage6/protocols/MNAR_protocol.json').read_text());cells=list(csv.DictReader((R/'stage6/protocols/MNAR_projection_cells.csv').open()))
    if args.cells:cells=[c for c in cells if c['cell_id'] in args.cells.split(',')]
    if not args.diagnostic:assert args.reps==500 and (R/'stage6/protocols/MNAR_implementation_freeze.json').exists()
    entropy=pro['seed']['diagnostic' if args.diagnostic else 'confirmatory'];out=R/'stage6/results'/('projection_diagnostic' if args.diagnostic else 'projection');out.mkdir(exist_ok=True)
    jobs=[(c,s,min(s+20,args.reps),entropy,str(out)) for c in cells for s in range(0,args.reps,20) if not (out/f"{c['cell_id']}_{s:04d}_{min(s+20,args.reps):04d}.csv.gz").exists()];started=time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i,f in enumerate(as_completed([ex.submit(worker,j) for j in jobs]),1):print(json.dumps({**f.result(),'batches_done':i,'batches_total':len(jobs),'elapsed':time.time()-started}),flush=True)
    (out/'execution.json').write_text(json.dumps({'complete':True,'elapsed':time.time()-started,'entropy':entropy,'workers':args.workers,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()
