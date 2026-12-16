"""Fresh frozen validation; private latent-label counts never enter a fitter."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv,gzip,time,hashlib,itertools
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage9/code'));import audit_recovery as ar
sys.path.insert(0,str(R/'stage8/code'));import run_stage8 as prev
pool=ar.pool;old=pool.base.old
METHODS=['observational_BIC','observational_finite','audit_zero_uniform','audit_BIC_uniform','audit_target_uniform','audit_target_adaptive','audit_target_uniform_finite','audit_target_adaptive_finite']

def draw_private(n,laws,rng):
    blocks=[];private=[]
    for nn,law in zip(rng.multinomial(n,np.ones(len(laws))/len(laws)),laws):
        pp=np.r_[(law['full']-law['selected']).ravel(),law['selected'].ravel()]
        raw=rng.multinomial(int(nn),pp);mis=raw[:192].reshape(16,3,2,2);sel=raw[192:].reshape(16,3,2,2)
        mm=mis.sum(1);blocks.append(dict(full=mm+sel.sum(1),sel=sel,missing=mm,n=int(nn),m=int(sel.sum())));private.append(mis)
    return blocks,private

def merge(blocks):return [{key:sum(b[k][key] for b in blocks) for key in blocks[0][k]} for k in range(len(blocks[0]))]
def audit(private,pi,rng,which=0):
    pp=pi[:,:,None,:,None] if which==0 else pi[:,:,None,None,:]
    return list(rng.binomial(np.stack(private),np.broadcast_to(pp,np.stack(private).shape)))
def coupled_audit(private,pi,rng,which=0):
    pp=pi[:,:,None,:,None] if which==0 else pi[:,:,None,None,:];pp=np.broadcast_to(pp,np.stack(private).shape)
    nn=np.stack(private);low=np.minimum(.02,pp);high=np.maximum(.02,pp)
    common=rng.binomial(nn,low);extra=rng.binomial(nn-common,(high-low)/(1-low))
    return list(common+extra*(.02>pp)),list(common+extra*(pp>.02))

def rich_rep(cell,rep,seed):
    K=int(cell['strata']);ci=int(cell['cell_id'][1:]);n=int(cell['n']);nw=int(cell['n_weight']);laws=[prev.law_for(cell,k) for k in range(K)]
    sizes=[nw,n//3,n//3,n-2*(n//3),n//2,n-n//2,n]
    rngs=[np.random.default_rng(np.random.SeedSequence([seed,91,ci,rep,i])) for i in range(14)]
    raw=[draw_private(nn,laws,rngs[i]) for i,nn in enumerate(sizes)]
    w,j0,j1,j2,h0,h1,e=[x[0] for x in raw];j=merge([j0,j1,j2]);h=merge([h0,h1])
    ad1=list(rngs[7].binomial(np.stack(raw[2][1]),.05));ad2=list(rngs[8].binomial(np.stack(raw[3][1]),.05));pilot=int(np.stack(ad1).sum()+np.stack(ad2).sum())
    common=dict(cell_id=cell['cell_id'],rep=rep,n=n,n_weight=nw,strata=K,stress=cell.get('stress',''),records_total=sum(sizes),original_labels=sum(d['m'] for b in [w,j,h,e] for d in b))
    rows=[]
    for which in [0]+([1] if cell['panel']=='channel_compression' else []):
        suffix='_compressed' if which else '';fitted=None
        for meth in METHODS[:2]:
            try:
                if fitted is None:fitted=pool.fit(w,j,h,e,'selected',which)
                rr=pool.regular(fitted,meth) if meth=='observational_BIC' else pool.finite_bound(fitted,j,h,e,which)
            except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as ex:
                rr=pool.assess([pool.THETA] if meth.endswith('finite') else [(-np.inf,np.inf)],meth);rr.update(failed=1,reason=str(ex))
            rows.append({**common,**rr,'method':meth+suffix,'pilot_audits':0,'evaluation_audits':0,'new_labels':0,'selected_pair':''})
        try:
            alpha=pool.directions(j0,which);cand=ar.candidate_predictions(w,j1,ad1,alpha,which)
            pairs,un,ada,details=ar.select(cand,j1,ad1,j2,ad2,alpha,which)
            bic=pool.choose(j0,which)[0];bkey='channel_'+bic
            if bkey not in cand:bkey='zero'
            au,aa=coupled_audit(raw[6][1],pairs[ada][1],rngs[9+which],which)
            selections=[('zero|uniform',au), (bkey+'|uniform',au),(un,au),(ada,aa)]
            for z,(name,ad) in enumerate(selections):
                q,pi=pairs[name]
                reg,fin,meta=ar.fit(h0,h1,e,ad,q,pi,alpha,which)
                extra=dict(**meta,pilot_audits=pilot,evaluation_audits=meta['audit_count'],new_labels=pilot+meta['audit_count'],selected_pair=name,validation_risk=next(d['risk'] for d in details if d['pair']==name),validation_radius=next(d['radius'] for d in details if d['pair']==name))
                for isfinite in [False]+([True] if z>=2 else []):
                    meth=METHODS[2+z]+('_finite' if isfinite else '')+suffix;cs=fin if isfinite else reg
                    rr=pool.assess(cs,meth,full_space=int(cs==[pool.THETA]),**extra);rows.append({**common,**rr})
        except (ValueError,RuntimeError,np.linalg.LinAlgError,FloatingPointError) as ex:
            done={r['method'] for r in rows}
            for meth in METHODS[2:]:
                name=meth+suffix
                if name in done:continue
                cs=[pool.THETA] if meth.endswith('finite') else [(-np.inf,np.inf)]
                rr=pool.assess(cs,name,pilot_audits=pilot,evaluation_audits=np.nan,new_labels=np.nan,selected_pair='',full_space=int(cs==[pool.THETA]));rr.update(failed=1,reason=str(ex));rows.append({**common,**rr})
    assert len(rows)==len(METHODS)*(2 if cell['panel']=='channel_compression' else 1)
    return rows

def frontier_components(k,g,r,b,tau):
    law=prev.pr.population(k,g,r,tau);f1=law['sel'];f0=law['full']-f1
    prob=np.r_[f1.ravel(),(b*f0).ravel(),((1-b)*f0.sum(1)).ravel()]
    a=prev.pr.V[:,0][:,None,None];y=prev.pr.Y[None,:,None];hv=(2*np.arange(2)-1)[None,None,:]
    t1=np.broadcast_to(-g*a*hv/2,f1.shape);t2=np.broadcast_to(a*y,f0.shape)
    vals=np.r_[t1.ravel(),t2.ravel(),np.zeros(8)]
    return prob,vals

def frontier_rep(cell,rep,seed):
    n=int(cell['n']);k,g,r,b,tau=[float(cell[x]) for x in ['kappa','gamma','rho','beta','tau']];ci=int(cell['cell_id'][1:]);rng=np.random.default_rng(np.random.SeedSequence([seed,92,ci,rep]))
    prob,t=frontier_components(k,g,r,b,tau);ct=rng.multinomial(n,prob);mean=float(ct@t/n);scov=max(0.,float(ct@(t*t)/n)-mean**2)*n/(n-1);den=k*(r*g*g+b);rows=[]
    for method in ['known_frontier_Gaussian','known_frontier_finite']:
        if den==0:cs=[ar.THETA]
        else:
            rad=norm.ppf(.975)*np.sqrt(scov/n)
            if method.endswith('finite'):
                log=np.log(4/.05);ran=2. if b>0 else g;rad=np.sqrt(2*scov*log/n)+7*ran*log/(3*(n-1))
            lo=max(ar.THETA[0],(mean-rad)/den);hi=min(ar.THETA[1],(mean+rad)/den);cs=[(lo,hi)] if lo<=hi else []
        rows.append(dict(cell_id=cell['cell_id'],rep=rep,method=method,n=n,kappa=k,gamma=g,rho=r,beta=b,tau=tau,cover=int(old.weak.contains(cs,tau)),finite_width=sum(hi-lo for lo,hi in cs),full_space=int(cs==[ar.THETA]),failed=0,original_labels=int(ct[:24].sum()),new_labels=int(ct[24:48].sum()),root=mean/den if den else np.nan,set_json=json.dumps(cs),information_scale=n*k*k*(r*g*g+b)))
    return rows

def worker(job):
    kind,cell,start,stop,seed,out=job;rows=[];tm=time.time()
    for rep in range(start,stop):rows.extend((rich_rep if kind=='rich' else frontier_rep)(cell,rep,seed))
    keys=sorted(set().union(*(r.keys() for r in rows)));p=Path(out)/f"{cell['cell_id']}_{start:04d}_{stop:04d}.csv.gz";tmp=p.with_suffix('.tmp')
    with gzip.open(tmp,'wt',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    tmp.replace(p);return dict(kind=kind,cell=cell['cell_id'],start=start,stop=stop,rows=len(rows),seconds=time.time()-tm)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['rich','frontier']);p.add_argument('--diagnostic',action='store_true');p.add_argument('--reps',type=int);p.add_argument('--cells',default='');p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    protocol=json.loads((R/'stage9/protocols/protocol.json').read_text())
    if not a.diagnostic:
        freeze=json.loads((R/'stage9/protocols/implementation_freeze.json').read_text())
        for name,h in freeze['hashes'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
        assert a.reps is None and not a.cells
    cells=list(csv.DictReader((R/'stage9/protocols'/(a.kind+'_cells.csv')).open()))
    if a.cells:cells=[c for c in cells if c['cell_id'] in a.cells.split(',')]
    nrep=a.reps if a.diagnostic and a.reps else protocol['replications'][a.kind];seed=protocol['seeds']['diagnostic' if a.diagnostic else 'confirmatory'];out=R/'stage9/results'/(a.kind+('_diagnostic' if a.diagnostic else ''));out.mkdir(exist_ok=True)
    jobs=[(a.kind,c,s,min(nrep,s+10),seed,str(out)) for c in cells for s in range(0,nrep,10) if not (out/f"{c['cell_id']}_{s:04d}_{min(nrep,s+10):04d}.csv.gz").exists()]
    start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i,ff in enumerate(as_completed([ex.submit(worker,j) for j in jobs]),1):print(json.dumps({**ff.result(),'done':i,'total':len(jobs),'elapsed':time.time()-start}),flush=True)
    (out/'execution.json').write_text(json.dumps(dict(complete=True,replications=nrep,seed=seed,seconds=time.time()-start),indent=2))
if __name__=='__main__':main()
