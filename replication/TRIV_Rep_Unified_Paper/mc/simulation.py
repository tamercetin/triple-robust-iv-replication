"""Prespecified Gaussian nuisance-union diagnostic; see protocol.json.

All feasible fits use only their independent training blocks. The Gaussian
aggregate shortcut is exact for this experiment; it is not a real-log shortcut.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys, json, math, csv, time, hashlib, gzip
import numpy as np
from numpy.polynomial.hermite import hermgauss
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from triv_sieve import quadratic_set
ROOT=Path(__file__).resolve().parent
PROTOCOL=json.loads((ROOT/'protocol.json').read_text())
TAU=PROTOCOL['tau'];ZCRIT=1.959963984540054
GHX,GHW=hermgauss(64)
REGIMES={'MQ':(False,True,True,False), 'MH':(True,False,True,False),
         'MA':(True,False,False,True),'intersection':(True,True,True,True),
         'outside':(False,False,False,False)}


def population(cell):
    p=PROTOCOL['normal_primitive'];g=p['gamma'];bet=p['beta']
    kap=cell['strength']*math.sqrt(1+g*g)/math.sqrt(cell['labels'])
    tr=np.zeros((5,6))
    tr[0,:2]=[g,1];tr[1,[0,2]]=[1,1];tr[2,[0,3]]=[1,cell['proxy_noise']]
    tr[3]=kap*tr[0];tr[3,0]+=bet;tr[3,4]=1
    tr[4]=TAU*tr[3];tr[4,0]+=p['b'];tr[4,4]+=p['omega'];tr[4,5]=1
    cov=tr@tr.T
    return tr,cov,kap


def sample_records(rng,n,tr,rho,eta):
    data=rng.normal(size=(n,6))@tr.T
    x,y=data[:,:4],data[:,4]
    p=rho*(1+eta*np.tanh(x[:,2]))
    s=rng.binomial(1,p)
    missing=y.copy();missing[s==0]=np.nan
    return x,s,missing


def gaussian_aggregate(rng,size,cov):
    """Exact mean and raw second moment of size iid N(0,cov) rows."""
    dim=len(cov);ch=np.linalg.cholesky(cov)
    A=np.zeros((dim,dim));ii=np.tril_indices(dim,-1);A[ii]=rng.normal(size=len(ii[0]))
    A[np.diag_indices(dim)]=np.sqrt(rng.chisquare(size-1-np.arange(dim)))
    R=ch@A;mean=ch@rng.normal(size=dim)/math.sqrt(size)
    centered=R@R.T/size
    raw=centered+np.outer(mean,mean)
    return np.r_[mean,raw.ravel()],mean,centered


def gaussian_moment_cov(mean,cov):
    """Covariance of (X, vec(XX')) by Gaussian third/fourth moment identities."""
    d=len(mean);pairs=[(i,j) for i in range(d) for j in range(d)]
    ans=np.zeros((d+d*d,d+d*d));ans[:d,:d]=cov
    for z,(j,k) in enumerate(pairs):
        ans[:d,d+z]=mean[j]*cov[:,k]+mean[k]*cov[:,j]
    ans[d:,:d]=ans[:d,d:].T
    for a,(i,j) in enumerate(pairs):
        for b,(k,l) in enumerate(pairs):
            ans[d+a,d+b]=(cov[i,k]*cov[j,l]+cov[i,l]*cov[j,k]
                +mean[i]*mean[k]*cov[j,l]+mean[i]*mean[l]*cov[j,k]
                +mean[j]*mean[k]*cov[i,l]+mean[j]*mean[l]*cov[i,k])
    return ans


def moment_matrices(s):
    m=s[:4];r=s[4:].reshape(4,4)
    B=np.array([[1,m[0],m[1]],[m[0],r[0,0],r[0,1]],[m[1],r[1,0],r[1,1]]])
    G=np.array([[1,m[2]],[m[0],r[0,2]],[m[1],r[1,2]]])
    td=np.array([m[3],r[0,3],r[1,3]])
    return B,G,td

_ZERO=moment_matrices(np.zeros(20))
_DERIV=[tuple(v-u for v,u in zip(moment_matrices(e),_ZERO)) for e in np.eye(20)]
DB=np.stack([v[0] for v in _DERIV]);DG=np.stack([v[1] for v in _DERIV]);DT=np.stack([v[2] for v in _DERIV])


def map_log_moments(s,mu,coherent,learned,jacobian=True):
    B,G,td=moment_matrices(s);Binv=np.linalg.inv(B);W=Binv@G;H=G.T@W;Hi=np.linalg.inv(H)
    T=Hi@G.T@Binv;anchor=np.array([0.,1.,0.]);z=Hi@G.T@anchor
    theta=anchor-W@z if learned else anchor
    hd=T@td if coherent else np.zeros(2);hy=T@mu if coherent else np.zeros(2)
    params=np.r_[theta,hd,hy]
    if not jacobian:return params,T
    dW=np.einsum('ij,kjl->kil',Binv,DG-np.einsum('kij,jl->kil',DB,W))
    dH=np.einsum('kji,jl->kil',DG,W)+np.einsum('ij,kjl->kil',G.T,dW)
    dT=(-np.einsum('ij,kjl,lm->kim',Hi,dH,T)
        +np.einsum('ij,kjl,lm->kim',Hi,DG.transpose(0,2,1),Binv)
        -np.einsum('ij,jl,klm,mn->kin',Hi,G.T@Binv,DB,Binv))
    dz=np.einsum('ij,kj->ki',Hi,np.einsum('kji,j->ki',DG,anchor)-np.einsum('kij,j->ki',dH,z))
    dtheta=-np.einsum('kij,j->ki',dW,z)-np.einsum('ij,kj->ki',W,dz) if learned else np.zeros((20,3))
    dhd=np.einsum('kij,j->ki',dT,td)+DT@T.T if coherent else np.zeros((20,2))
    dhy=np.einsum('kij,j->ki',dT,mu) if coherent else np.zeros((20,2))
    jac=np.column_stack([dtheta,dhd,dhy]).T
    return params,T,jac


def features(x,pcorrect,qcorrect):
    n=len(x);b=np.column_stack([np.ones(n),x[:,:2]]);c=np.column_stack([np.ones(n),x[:,2]])
    f=np.column_stack([np.ones(n),np.tanh(x[:,2])]) if pcorrect else np.ones((n,1))
    xq=np.column_stack([np.ones(n),x]) if qcorrect else np.ones((n,1))
    return b,c,f,xq


def nuisance_arrays(x,s,y,alpha,beta,rho,pcorrect,qcorrect):
    b,c,f,xq=features(x,pcorrect,qcorrect);rel=f@alpha
    active=(rel>.10)&(rel<1.90);p=rho*np.clip(rel,.10,1.90);q=xq@beta
    observed=s==1;res=np.zeros(len(x));res[observed]=y[observed]-q[observed]
    aug=q+res/p
    dbeta=(1-s/p)[:,None]*xq
    dalpha=(-rho*res/(p*p)*active)[:,None]*f
    return b,c,f,xq,p,q,res,aug,dbeta,dalpha,float(np.mean(~active))


def fit_nuisance(x,s,y,rho,pcorrect,qcorrect):
    b,c,f,xq=features(x,pcorrect,qcorrect);L=len(x);sel=s==1
    Fp=f.T@f/L;alpha=np.linalg.solve(Fp,f.T@(s/rho)/L)
    Fq=xq[sel].T@xq[sel]/(L*rho)
    beta=np.linalg.solve(Fq,xq[sel].T@y[sel]/(L*rho))
    vals=nuisance_arrays(x,s,y,alpha,beta,rho,pcorrect,qcorrect)
    b,c,f,xq,p,q,res,aug,dbeta,dalpha,clipping=vals
    IFa=(f@np.linalg.inv(Fp))*(s/rho-f@alpha)[:,None]
    IFb=(xq@np.linalg.inv(Fq))*(res/rho)[:,None]
    mu=np.mean(b*aug[:,None],axis=0)
    Jb=b.T@dbeta/L;Ja=b.T@dalpha/L
    IFmu=b*aug[:,None]-mu+IFa@Ja.T+IFb@Jb.T
    return alpha,beta,mu,IFa,IFb,IFmu,clipping


def eval_score(x,s,y,rho,flags,alpha,beta,params):
    pc,qc,coh,learned=flags
    b,c,f,xq,p,q,res,aug,dbeta,dalpha,clip=nuisance_arrays(x,s,y,alpha,beta,rho,pc,qc)
    a=b@params[:3];hd=c@params[3:5];hy=c@params[5:7];n=len(x)
    coef=np.column_stack([a*(aug-hy),a*(x[:,3]-hd)])
    gc=np.mean(a[:,None]*c,axis=0)
    Gua=b.T@(aug-hy)/n;Gva=b.T@(x[:,3]-hd)/n
    grad=np.stack([np.r_[Gua,np.zeros(2),-gc],np.r_[Gva,-gc,np.zeros(2)]])
    gua=np.mean(a[:,None]*dalpha,axis=0);gub=np.mean(a[:,None]*dbeta,axis=0)
    return coef,grad,gc,gua,gub,clip


def population_nuisances(cell,cov):
    pc,qc,coh,learned=REGIMES[cell['regime']]
    alpha=np.array([1.,cell['selection']]) if pc else np.ones(1)
    beta=np.r_[0.,np.linalg.solve(cov[:4,:4],cov[:4,4])] if qc else np.array([
        cell['selection']*cov[4,2]/cov[2,2]*np.sum(GHW*(np.sqrt(2*cov[2,2])*GHX)*np.tanh(np.sqrt(2*cov[2,2])*GHX))/math.sqrt(math.pi)])
    moments=np.r_[np.zeros(4),cov[:4,:4].ravel()];mu=np.r_[0.,cov[:2,4]]
    params,T=map_log_moments(moments,mu,coh,learned,jacobian=False)
    return alpha,beta,params


def evaluate(mean,cov,tau,shift):
    z2=ZCRIT**2
    polynomial=np.array([mean[1]**2-z2*cov[1,1],-2*mean[0]*mean[1]+2*z2*cov[0,1],mean[0]**2-z2*cov[0,0]])
    cs=quadratic_set(*polynomial)
    kind=cs['kind'];length=(cs['intervals'][0][1]-cs['intervals'][0][0]) if kind in ['interval','point'] else np.nan
    root=mean[0]/mean[1] if mean[1]!=0 else np.nan
    return {'cover':int(np.polyval(polynomial,tau)<=0),'reject_false':int(np.polyval(polynomial,tau+shift)>0),
            'kind':kind,'bounded':int(kind in ['interval','point']),'bounded_length':length,
            'root':root,'absolute_error':abs(root-tau) if np.isfinite(root) else np.nan}


def one_rep(cell,rep,seed=PROTOCOL['seed']):
    rng=np.random.default_rng(np.random.SeedSequence([seed,int(cell['cell_id'][1:]),rep]))
    flags=REGIMES[cell['regime']];pc,qc,coh,learned=flags
    n,L,M=cell['n'],cell['L'],cell['M'];rho=cell['labels']/n
    tr,popcov,kap=population(cell)
    logs,mmean,mcov=gaussian_aggregate(rng,M,popcov[:4,:4])
    xL,sL,yL=sample_records(rng,L,tr,rho,cell['selection'])
    xE,sE,yE=sample_records(rng,n,tr,rho,cell['selection'])
    oa,ob,op=population_nuisances(cell,popcov)
    oracle=eval_score(xE,sE,yE,rho,flags,oa,ob,op)[0]
    out=[]
    base={'cell_id':cell['cell_id'],'rep':rep,'labels_training':int(sL.sum()),'labels_evaluation':int(sE.sum()),
          'nuisance_clipping':np.nan,'evaluation_clipping':np.nan,'training_share':np.nan,'label_training_share':np.nan,'log_training_share':np.nan}
    ores=evaluate(oracle.mean(0),np.cov(oracle.T,ddof=1)/n,TAU,PROTOCOL['false_null_shift'])
    out.append(dict(base,method='population_nuisance_diagnostic',failure=0,failure_reason='',**ores))
    try:
        alpha,beta,mu,IFa,IFb,IFmu,clip=fit_nuisance(xL,sL,yL,rho,pc,qc)
        params,T,jac=map_log_moments(logs,mu,coh,learned)
        coef,grad,gc,gua,gub,eclip=eval_score(xE,sE,yE,rho,flags,alpha,beta,params)
        influence=IFa@gua+IFb@gub
        if coh:influence-=IFmu@(T.T@gc)
        VL=np.zeros((2,2));VL[0,0]=np.var(influence,ddof=1)/L
        J=grad@jac;Omega=gaussian_moment_cov(mmean,mcov)
        VM=J@Omega@J.T/M
        VE=np.cov(coef.T,ddof=1)/n;total=VE+VL+VM;mean=coef.mean(0)
        if not np.isfinite(total).all() or not np.isfinite(mean).all():raise FloatingPointError('Nonfinite score or variance')
        direction=np.array([1.,-TAU]);vt=direction@total@direction
        if vt<=0:raise FloatingPointError('Nonpositive score variance')
        detail=dict(base,nuisance_clipping=clip,evaluation_clipping=eclip,
                    training_share=float(direction@(VL+VM)@direction/vt),
                    label_training_share=float(direction@VL@direction/vt),
                    log_training_share=float(direction@VM@direction/vt))
        for method,variance in [('evaluation_only',VE),('joint_training_variance',total)]:
            out.append(dict(detail,method=method,failure=0,failure_reason='',**evaluate(mean,variance,TAU,PROTOCOL['false_null_shift'])))
    except (np.linalg.LinAlgError,FloatingPointError,ValueError) as e:
        for method in ['evaluation_only','joint_training_variance']:
            out.append(dict(base,method=method,failure=1,failure_reason=type(e).__name__+': '+str(e),
                            cover=1,reject_false=0,kind='all',bounded=0,bounded_length=np.nan,root=np.nan,absolute_error=np.nan))
    return out


def run_cell(cell):
    start=time.perf_counter();records=[]
    for rep in range(PROTOCOL['replications']):records.extend(one_rep(cell,rep))
    path=ROOT/'cells'/(cell['cell_id']+'.csv');path.parent.mkdir(exist_ok=True)
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    temp.replace(path)
    return cell['cell_id'],time.perf_counter()-start,sum(r['failure'] for r in records)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    text=(ROOT/'protocol.json').read_bytes();expected=(ROOT/'protocol.sha256').read_text().split()[0]
    assert hashlib.sha256(text).hexdigest()==expected,'Frozen protocol changed'
    tasks=[c for c in PROTOCOL['cells'] if not(args.resume and (ROOT/'cells'/(c['cell_id']+'.csv')).exists())]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run_cell,c) for c in tasks]
        for f in as_completed(futures):
            cid,elapsed,failures=f.result();print(f'{cid}: completed in {elapsed:.1f}s; failed method-replicates={failures}',flush=True)
    paths=[ROOT/'cells'/(c['cell_id']+'.csv') for c in PROTOCOL['cells']]
    assert all(p.exists() for p in paths)
    with gzip.open(ROOT/'replications.csv.gz','wt',newline='') as out:
        for i,path in enumerate(paths):
            with path.open() as src:
                if i:next(src)
                for line in src:out.write(line)
    metadata={'protocol_sha256':expected,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'replications_per_cell':PROTOCOL['replications'],'cells':len(paths),'method_replicates':len(paths)*PROTOCOL['replications']*3,
              'elapsed_seconds_this_execution':time.perf_counter()-start,'workers':args.workers,
              'numpy_version':np.__version__,'scope':PROTOCOL['scope']}
    (ROOT/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(metadata),flush=True)
