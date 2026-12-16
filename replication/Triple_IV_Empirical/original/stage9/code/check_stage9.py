"""Independent identity, derivative, information and budget checks before freeze."""
from pathlib import Path
import sys,json,csv
import numpy as np
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'stage9/code'))
import run_stage9 as run
ar=run.ar;pool=ar.pool;checks=[]
def ck(name,error,tol=1e-8):
    assert np.isfinite(error) and error<tol,(name,error,tol)
    checks.append(dict(name=name,error=float(error),tolerance=tol))
def expected(law,n=1e6):
    sel=n*law['selected'];mi=n*(law['full']-law['selected']);m=mi.sum(1)
    return dict(sel=sel,missing=m,full=m+sel.sum(1),n=n,m=sel.sum()),mi
cells=list(csv.DictReader((R/'stage9/protocols/rich_cells.csv').open()))
for cell in cells:
    K=int(cell['strata']);bb=[];pr=[]
    for k in range(K):
        b,p=expected(run.prev.law_for(cell,k),1e6/K);bb.append(b);pr.append(p)
    # Exact non-normalized relevance direction avoids the zero-relevance case.
    alpha=[np.array([0.,1.,0.,1.])/np.sqrt(2) for _ in range(K)]
    ac,qs,ph=ar.projection(bb,alpha);av=np.einsum('vj,kj->kv',ar.P,ac)
    for which in [0,1]:
        q=np.broadcast_to(np.linspace(-.9,.9,32).reshape(1,16,2),(K,16,2));pi=np.broadcast_to(np.linspace(.01,.1,32).reshape(1,16,2),q.shape)
        pp=pi[:,:,None,:,None] if which==0 else pi[:,:,None,None,:]
        ad=list(np.stack(pr)*pp)
        mean,scov,xx,ran,n=ar.evaluation(bb,ad,q,pi,av,which)
        full=np.stack([run.prev.law_for(cell,k)['full'] for k in range(K)])/K
        truth=np.sum(full*av[:,:,None,None,None]*ar.Y[None,None,:,None,None])
        ck(cell['cell_id']+f' audit identity view{which}',abs(mean[0]-truth))
        ck(cell['cell_id']+f' causal moment view{which}',abs(mean[0]-.4*mean[1]))
        # Independent total-variance formula for the two-dimensional statistic.
        y=ar.Y[None,None,:,None,None];d=ar.V[:,3][None,:,None,None,None];aa=av[:,:,None,None,None]
        x=np.stack(np.broadcast_arrays(aa*y,aa*d),axis=-1)
        known=np.einsum('kvyhb,kvyhbi,kvyhbj->ij',full,x,x)-np.outer(mean,mean)
        qraw=q[:,:,None,:,None] if which==0 else q[:,:,None,None,:]
        risk=np.sum(np.stack(pr)/1e6*aa**2*(1-pp)/pp*(y-qraw)**2);known[0,0]+=risk
        ck(cell['cell_id']+f' variance identity view{which}',np.max(abs(scov*(n-1)/n-known)))
        # E support range is a uniform bound at interior targets as well.
        for t in [-1.5,.4,1.5]:
            vals=np.r_[(aa*(y-t*d)).ravel(),(aa*(qraw-t*d)).ravel(),(aa*(qraw+(y-qraw)/pp-t*d)).ravel()]
            ck(cell['cell_id']+f' range {which},{t}',max(0.,float(vals.max()-vals.min()-ran)))
    # Numerical directional derivative of both moments w.r.t. H0 probabilities.
    sel,mi=ar.view(bb);prob=ph.copy();direction=np.random.default_rng(90+int(cell['cell_id'][1:])).normal(size=ph.shape);direction-=direction.mean();direction*=.001
    def mom(p):
        out=np.zeros(2)
        for k,row in enumerate(p):
            Q=ar.P.T@(row[:,None]*ar.Z)/row.sum();ac=alpha[k]-Q@np.linalg.solve(Q.T@Q,Q.T@alpha[k]);out+=ac@xx[k]
        return out
    analytic=np.zeros(2)
    for k,(Q,al,acoef) in enumerate(zip(qs,alpha,ac)):
        rr=np.linalg.solve(Q.T@Q,Q.T@al)
        for z in range(2):
            u=np.linalg.solve(Q.T@Q,Q.T@xx[k,:,z]);px=xx[k,:,z]-Q@u;dq=-np.outer(px,rr)-np.outer(acoef,u)
            grad=(np.einsum('ij,vi,vj->v',dq,ar.P,ar.Z)-np.sum(dq*Q))/ph[k].sum();analytic[z]+=direction[k]@grad
    eps=1e-4;numeric=(mom(ph+eps*direction)-mom(ph-eps*direction))/(2*eps)
    ck(cell['cell_id']+' H0 influence derivative',np.max(abs(analytic-numeric)),1e-7)
    # Target pilot risk matches the true extra evaluation variance, with arbitrary q.
    audpilot=list(.05*np.stack(pr));adview=ar.audit_view(audpilot)
    q=np.zeros((K,16,2));pi=np.full_like(q,.02);ap=np.stack([ar.P@al for al in alpha])[:,:,None]
    loss=ap[:,:,None,:]**2*(1-pi[:,:,None,:])/pi[:,:,None,:]*ar.Y[None,None,:,None]**2/.05
    observed=np.sum(adview*loss)/1e6;actual=np.sum(np.stack(pr)/1e6*ap[:,:,None,:,None]**2*49*ar.Y[None,None,:,None,None]**2)
    ck(cell['cell_id']+' target loss unbiasedness',abs(observed-actual))
    pi=ar.policy(q,bb,audpilot,alpha);_,mi=ar.view(bb)
    ck(cell['cell_id']+' empirical allocation budget',abs(np.sum(mi*pi)/mi.sum()-.02))
# Exact mean, second moment, Fisher coarsening identity and positive increment.
for cell in csv.DictReader((R/'stage9/protocols/frontier_cells.csv').open()):
    k,g,r,b,t=[float(cell[x]) for x in ['kappa','gamma','rho','beta','tau']];prob,vals=run.frontier_components(k,g,r,b,t)
    ck(cell['cell_id']+' frontier mean',abs(prob@vals-k*t*(r*g*g+b)))
    ck(cell['cell_id']+' frontier second moment',abs(prob@(vals*vals)-(r*g*g/4+2*b*(1-r)/3)))
    ep=1e-5;d=(run.frontier_components(k,g,r,b,t+ep)[0]-run.frontier_components(k,g,r,b,t-ep)[0])/(2*ep)
    information=np.sum(d[prob>0]**2/prob[prob>0]);p0,_=run.frontier_components(k,g,r,0,t);d0=(run.frontier_components(k,g,r,0,t+ep)[0]-run.frontier_components(k,g,r,0,t-ep)[0])/(2*ep)
    i0=np.sum(d0[p0>0]**2/p0[p0>0]);p1,_=run.frontier_components(k,g,r,1,t);d1=(run.frontier_components(k,g,r,1,t+ep)[0]-run.frontier_components(k,g,r,1,t-ep)[0])/(2*ep);i1=np.sum(d1[p1>0]**2/p1[p1>0])
    ck(cell['cell_id']+' exact FI increment',abs(information-(i0+b*(i1-i0))),1e-9)
    ck(cell['cell_id']+' FI monotonicity',max(0.,i0-i1))
# Independent dense acceptance comparison for finite piecewise-quadratic inversion.
rng=np.random.default_rng(999)
for i in range(30):
    l,j=rng.normal(size=2);B=rng.normal(size=(2,2));cov=B@B.T;bias=float(rng.uniform(0,.5));n=100
    cs=pool.base.old.weak.invert_score(l,j,cov,n,3.,bias0=bias,theta=ar.THETA)
    grid=np.linspace(-1.5,1.5,2001);v=np.array([np.array([1,-t])@cov@np.array([1,-t]) for t in grid]);good=abs(l-grid*j)<=bias+3*np.sqrt(v/n)
    got=np.array([pool.base.old.weak.contains(cs,t) for t in grid]);ck(f'inversion grid {i}',float(np.sum(good!=got)))
(R/'stage9/audit/preconfirmatory_checks.json').write_text(json.dumps(dict(status='pass',checks=len(checks),results=checks,scope='Finite-support identities, analytic derivatives, policy budget, Fisher information, and exact-inversion membership. Not a formal proof checker.'),indent=2))
print('PASS',len(checks),'checks')
