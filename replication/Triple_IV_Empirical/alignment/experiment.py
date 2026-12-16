"""Paired extension of the archived S7.2 finite-alphabet experiment."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
import sys, json, hashlib
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'archived/code'))
import run_experiment as old
hist=old.historical
N=40000
LAM=.02
SEED=261126376
R=1000
CASES={'aligned':(.4,0.),'mixed':tuple(.4*np.array([1.,3.])/np.sqrt(10))}
GROUPS=('good','weak')
METHODS=('joint','sequential')
BASE=hist.V.copy()
Z=BASE[:,0]
def make_law(gamma):
    full=np.zeros((16,3,2,2))
    selected=full.copy()
    for i,(z,q,c,u) in enumerate(BASE):
        mu=.25*u+.15*c
        for j,(y,py) in enumerate(zip(hist.Y,[(.8-mu)/2,.2,(.8+mu)/2])):
            ph=.5+gamma*y
            for h in (0,1):
                full[i,j,h,h]=py*(ph if h else 1-ph)/16
                selected[i,j,h,h]=full[i,j,h,h]*.1*(1+(.45+.25*z)*y)
    p=full.sum(axis=1)
    missing=p-selected.sum(axis=1)
    obs=np.r_[missing.ravel(),selected.ravel()]
    assert np.isclose(obs.sum(),1) and np.isclose(selected.sum(),.1)
    assert np.allclose(selected,full*(.1*(1+(.45+.25*Z[:,None,None,None])*hist.Y[None,:,None,None])))
    return dict(full=p,sel=selected,missing=missing,n=1.,m=.1),obs
LAWS=[make_law(g) for g in (.4,.025)]
P=np.concatenate([p/2 for _,p in LAWS])
@contextmanager
def treatment(k):
    # Cell indices stay fixed; only the observed numeric treatment in each cell changes.
    hist.V[:,3]=BASE[:,3]+k*Z
    try: yield
    finally: hist.V[:,3]=BASE[:,3]
def population():
    rows=[]; spectra={}; angles={}
    for case,loadings in CASES.items():
        vectors={method:[] for method in METHODS}
        for group,(k,(dat,_)) in enumerate(zip(loadings,LAWS)):
            with treatment(k):
                mat=old.matrices(dat)
                rt,my,ck,d=[mat[v] for v in ('rt','my','ck','d')]
                tsolve=np.linalg.solve(rt.T@rt+LAM*np.eye(8),rt.T@my)
                penalty=my.T@(my-rt@tsolve)
                spectra[GROUPS[group]]={'recovery_singular_values':np.linalg.svd(rt,compute_uv=False).tolist(),'profile_eigenvalues':np.linalg.eigvalsh(penalty).tolist()}
                for method in METHODS:
                    al,be,_=hist.direction_fit(dat,0,LAM,method)
                    independent=np.linalg.solve(ck.T@ck+LAM*np.eye(4)+(penalty if method=='joint' else 0),LAM*d)
                    assert np.allclose(al,independent) and np.allclose(be,tsolve@al)
                    vectors[method].extend(al)
                    rows.append(dict(case=case,group=GROUPS[group],method=method,k=k,intercept=al[0],z=al[1],q=al[2],zq=al[3]))
        j,s=[np.array(vectors[m]) for m in METHODS]
        angle=np.degrees(np.arccos(np.clip(j@s/np.linalg.norm(j)/np.linalg.norm(s),-1,1)))
        angles[case]=dict(degrees=angle,joint_weak_energy=sum(j[4:]**2)/(j@j),sequential_weak_energy=sum(s[4:]**2)/(s@s))
    pd.DataFrame(rows).to_csv(ROOT/'population_directions.csv',index=False)
    result=dict(angles=angles,spectra=spectra)
    (ROOT/'population.json').write_text(json.dumps(result,indent=2))
    print(angles)
def block(rep,b):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep,b]))
    ng=rng.binomial(N,.5)
    data=[]
    for n,(_,p) in zip([ng,N-ng],LAWS):
        a=rng.multinomial(n,p)
        miss=a[:64].reshape(16,2,2); sel=a[64:].reshape(16,3,2,2)
        data.append(dict(full=miss+sel.sum(axis=1),sel=sel,missing=miss,n=n,m=int(sel.sum())))
    return data
def score(fits,counts,k):
    arrays=[]
    for f,loading in zip(fits,k):
        with treatment(loading):
            arrays.append(hist.arrays(f))
    f,v,u,s=np.concatenate(arrays,axis=1)
    mass=counts/counts.sum()
    rho=mass@s
    corr=mass@u/rho
    L=mass@f+corr; J=mass@v
    infl=f-mass@f+s/rho*(u-corr)
    dv=v-J
    cov=np.array([[mass@(infl**2),mass@(infl*dv)],[mass@(infl*dv),mass@(dv**2)]])
    return L,J,cov
def one(rep):
    w,j,h,e=[block(rep,b) for b in range(4)]
    cnt=np.concatenate([np.r_[g['missing'].ravel(),g['sel'].ravel()] for g in e])
    counts={f'{label}_{GROUPS[i]}_{key}':g[key] for label,part in zip(['W','J','H','E'],[w,j,h,e]) for i,g in enumerate(part) for key in ['m','n']}
    rows=[]
    for case,k in CASES.items():
        common=[]; failed=''
        try:
            for i,loading in enumerate(k):
                with treatment(loading):common.append(old.fit_common(w[i],h[i],LAM))
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc: failed=str(exc)
        for method in METHODS:
            row=dict(rep=rep,case=case,method=method,**counts)
            try:
                if failed:raise ValueError(failed)
                fits=[]
                for i,loading in enumerate(k):
                    with treatment(loading): fits.append(old.fit_direction(j[i],common[i],LAM,method))
                # On base support, U-(hd-kZ) equals the observed treatment D-hd.
                adj=[dict(f,hd=f['hd']-loading*Z) for f,loading in zip(fits,k)]
                inv=old.invert_fitted(adj,e)
                cs=inv['confidence_set']
            except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
                row.update(failed=1,reason=str(exc))
                cs=[(-np.inf,np.inf)]
            else:
                L,J,cov=score(fits,cnt,k)
                assert np.allclose([L,J],[inv['L'],inv['J']],atol=1e-13)
                assert np.allclose(cov,inv['covariance'],atol=1e-13)
                popL,popJ,popcov=score(fits,P,k)
                row.update(failed=0,reason='',L=L,J=J,root=L/J if J else np.nan,popJ=popJ,pop_drift=popL,pop_variance=popcov[0,0],std_drift=np.sqrt(N)*popL/np.sqrt(popcov[0,0]))
                for i,fit in enumerate(fits):
                    for coef,val in zip(['const','Z','Q','ZQ'],fit['alpha']):row[f'a_{GROUPS[i]}_{coef}']=val
            geom=old.set_diagnostics(cs)
            # Historical default is tau=.4. Geometry is target-independent.
            geom.pop('reject_08');geom['cover']=int(hist.weak.contains(cs,0.))
            row.update(geom);rows.append(row)
    return rows
if __name__=='__main__':
    if sys.argv[1]=='population':population()
    elif sys.argv[1]=='run':
        for ln in (ROOT/'freeze.sha256').read_text().splitlines():
            digest,path=ln.split(maxsplit=1)
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
        with ProcessPoolExecutor(max_workers=3) as pool:
            rows=[r for batch in pool.map(one,range(R),chunksize=10) for r in batch]
        pd.DataFrame(rows).to_csv(ROOT/'replications.csv.gz',index=False,compression={'method':'gzip','mtime':0})
