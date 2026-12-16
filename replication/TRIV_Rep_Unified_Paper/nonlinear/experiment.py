"""Nonlinear sparse-outcome benchmark. No unseen outcome enters a feasible fit.

Known logging probabilities are part of each method's common information set.
q-training is independent of bridge and evaluation samples; inference conditions
on q, whose augmentation remains unbiased for every fitted q.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import sys, json, hashlib, time, gzip, csv
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.linalg import cho_factor, cho_solve
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from triv_sieve import quadratic_set
ROOT=Path(__file__).resolve().parent
Z2=1.959963984540054**2
TAU=1.5

def solve(a,b):
    return cho_solve(cho_factor((a+a.T)/2,lower=True,check_finite=False),b,check_finite=False)

def schema(J,P=None):
    P=J if P is None else P
    pairs=[(j,(j+1)%J) for j in range(P)]
    b=[()]+[(j,) for j in range(2*J)]
    for j,k in pairs:
        b += [(j,k),(j,J+k),(J+j,k),(J+j,J+k)]
    c=[()]+[(j,) for j in range(J)]+[(j,k) for j,k in pairs]
    return b,c

def feature(x,terms):
    out=np.ones((len(x),len(terms)))
    for j,term in enumerate(terms):
        if len(term)==1:out[:,j]=x[:,term[0]]
        elif len(term)==2:out[:,j]=x[:,term[0]]*x[:,term[1]]
    return out

@lru_cache(None)
def geometry(J,design,rc):
    rq=1. if design=='iv' else .7
    rc=1. if design=='iv' else rc
    rz=.4; bs,cs=schema(J)
    def moment(b1,b2=(),c1=()):
        parity={}
        for ch,terms in [(0,b1),(0,b2),(2,c1)]:
            for idx in terms:
                key=(idx%J,idx//J if ch==0 else 2)
                parity[key]=1-parity.get(key,0)
        latent={}; ans=1.
        for (j,ch),odd in parity.items():
            if odd:latent[j]=1-latent.get(j,0);ans*=[rq,rz,rc][ch]
        return 0. if any(latent.values()) else ans
    B=np.array([[moment(a,b) for b in bs] for a in bs])
    G=np.array([[moment(a,c1=c) for c in cs] for a in bs])
    H=G.T@solve(B,G)
    v=np.zeros(len(bs));v[1+J:1+2*J]=.3/np.sqrt(J)
    v[1+2*J+3::4]=np.sqrt(1-.3**2)/np.sqrt(J)
    projected=v-solve(B,G)@solve(H,G.T@v)
    norm=np.sqrt(projected@B@projected)
    return B,G,v,projected/norm,norm

def draw(rng,n,cell,outcome=True):
    J=cell['J'];rq=1. if cell['design']=='iv' else .7
    rc=1. if cell['design']=='iv' else cell.get('proxy_reliability',.6)
    u=2*rng.integers(0,2,size=(n,J))-1
    def noise(rel):return 2*(rng.random((n,J))<(1+rel)/2)-1
    q=u*noise(rq);z=u*noise(.4);c=u*noise(rc)
    raw=np.column_stack([q,z]);bs,cs=schema(J)
    b=feature(raw,bs);cf=feature(c,cs)
    B,G,v,kunit,knorm=geometry(J,cell['design'],rc)
    kap=cell['strength']/np.sqrt(cell['labels'])/knorm
    signs=np.where(np.arange(J)%2==0,1.,-1.)/np.sqrt(J)
    up=u*np.roll(u,-1,axis=1)
    f=.55*(u@signs)+.35*(up@signs)
    h=.55*(u@signs)+.55*(up@signs)
    nu=rng.uniform(-np.sqrt(3),np.sqrt(3),n)
    d=kap*(b@v)+f+nu
    rho=cell['labels']/cell['n']
    p=rho*(1+cell.get('selection',.6)*cf[:,1])
    s=rng.binomial(1,p) if outcome else np.zeros(n,dtype=int)
    y=np.full(n,np.nan)
    if outcome:
        yfull=TAU*d+h+.5*nu+rng.uniform(-np.sqrt(3),np.sqrt(3),n)
        if cell['design']=='exclusion_failure':yfull+=.5*z[:,0]
        y[s==1]=yfull[s==1]
    return {'b':b,'c':cf,'d':d,'p':p,'s':s,'y':y}

def qfeatures(data):
    return np.column_stack([data['b'],data['c'][:,1:],data['d']])

def fit_q(data,design,ridge=.1):
    # Ridge accommodates duplicated C columns in the ordinary-IV design.
    x=qfeatures(data);sel=data['s']==1
    if sel.sum()<2:raise np.linalg.LinAlgError('Too few nuisance labels')
    penalty=np.eye(x.shape[1])*ridge;penalty[0,0]=0
    gram=x[sel].T@x[sel]/sel.sum()+penalty
    return solve(gram,x[sel].T@data['y'][sel]/sel.sum())

def augmented(data,beta,ipw=False):
    q=np.zeros(len(data['d'])) if ipw else qfeatures(data)@beta
    sel=data['s']==1;aug=q.copy()
    aug[sel]+=(data['y'][sel]-q[sel])/data['p'][sel]
    return aug

def fit_logs(data,lam,weights=None):
    b,c,d=data['b'],data['c'],data['d'];M=len(d)
    weights=np.ones(M) if weights is None else np.asarray(weights)
    mass=weights.sum();wb=weights[:,None]*b;wc=weights[:,None]*c
    B=b.T@wb/mass;G=b.T@wc/mass;C=c.T@wc/mass;t=b.T@(weights*d)/mass
    W=solve(B,G);H=G.T@W
    # The condition gate is numerical, fixed in advance, and failures are retained.
    if min(np.linalg.eigvalsh(B)[0],np.linalg.eigvalsh(C)[0],np.linalg.eigvalsh(H)[0])<1e-8:
        raise np.linalg.LinAlgError('Gram condition gate')
    T=solve(H,W.T);hd=T@t
    Q=B+G@solve(C,G.T)/lam
    soft=solve(Q,t);hard=solve(B,t-G@hd);pred=solve(B,t)
    return dict(B=B,G=G,C=C,t=t,W=W,H=H,T=T,hd=hd,Q=Q,
                soft=soft,hard=hard,pred=pred,lam=lam)

def beta_influence(logs,fit,y,beta,gradient,is_t=False):
    b,c,d=logs['b'],logs['c'],logs['d']
    v=solve(fit['B'],y-fit['G']@beta)
    ell=solve(fit['H'],gradient);w=fit['W']@ell
    bv=b@v;bw=b@w
    ans=bv*(c@ell)-bw*(c@beta)-bw*bv
    if is_t:ans+=bw*d
    return ans

def instrument_influence(logs,fit,theta,gradient,mode):
    b,c,d=logs['b'],logs['c'],logs['d'];B,G,C=fit['B'],fit['G'],fit['C']
    a=b@theta
    if mode=='soft':
        w=solve(fit['Q'],gradient)
        gamma=solve(C,G.T@theta);ell=solve(C,G.T@w)
        bw=b@w;cg=c@gamma;cl=c@ell
        return bw*(d-a)-(bw*cg+a*cl-cl*cg)/fit['lam']
    w=solve(B,gradient);bw=b@w
    if mode=='pred':return bw*(d-a)
    if mode=='hard':
        ans=bw*(d-c@fit['hd']-a)
        return ans+beta_influence(logs,fit,fit['t'],fit['hd'],-G.T@w,is_t=True)
    raise ValueError(mode)

def subset(data,J,P):
    return dict(data,b=data['b'][:,:1+2*J+4*P],c=data['c'][:,:1+J+P])

def evaluate(mean,cov):
    co=np.array([mean[1]**2-Z2*cov[1,1],-2*mean[0]*mean[1]+2*Z2*cov[0,1],mean[0]**2-Z2*cov[0,0]])
    cs=quadratic_set(*co);kind=cs['kind']
    bounded=kind in ['interval','point']
    root=mean[0]/mean[1] if mean[1]!=0 else np.nan
    return {'cover':int(np.polyval(co,TAU)<=0),'reject_false':int(np.polyval(co,TAU+1)>0),
            'kind':kind,'bounded':int(bounded),'bounded_length':cs['intervals'][0][1]-cs['intervals'][0][0] if bounded else np.nan,
            'root':root,'absolute_error':abs(root-TAU)}

def score_method(logs,bridge,ev,fullfit,instfit,beta,cell,mode='soft',P=None,ipw=False,cue=False,details=False):
    J=cell['J'];P=J if P is None else P
    lm=subset(logs,J,P);ee=subset(ev,J,P)
    augL=augmented(bridge,beta,ipw);augE=augmented(ev,beta,ipw)
    mu=bridge['b'].T@augL/len(augL);hy=fullfit['T']@mu;hd=fullfit['hd']
    if cue:
        anchor=np.zeros(logs['b'].shape[1]);anchor[1+J:1+2*J]=1/np.sqrt(J)
        cue_beta=solve(fullfit['C'],fullfit['G'].T@anchor)
        # In the IV design, C features are exact columns of b.
        theta=anchor.copy();indices=[0]+list(range(1,1+J))+list(range(1+2*J,1+6*J,4))
        theta[indices]-=cue_beta
    else:theta=instfit[mode]
    a=ee['b']@theta;gc=ev['c'].T@a/len(a)
    U=a*(augE-ev['c']@hy);V=a*(ev['d']-ev['c']@hd)
    coef=np.column_stack([U,V]);mean=coef.mean(0)
    gu=ee['b'].T@(augE-ev['c']@hy)/len(a)
    gv=ee['b'].T@(ev['d']-ev['c']@hd)/len(a)
    if cue:
        residual=logs['b']@anchor-logs['c']@cue_beta
        def cueif(g):return -residual*(logs['c']@solve(fullfit['C'],g[indices]))
        iu=cueif(gu);iv=cueif(gv)
    else:
        iu=instrument_influence(lm,instfit,theta,gu,mode)
        iv=instrument_influence(lm,instfit,theta,gv,mode)
    iu+=beta_influence(logs,fullfit,mu,hy,-gc)
    iv+=beta_influence(logs,fullfit,fullfit['t'],hd,-gc,is_t=True)
    im=np.column_stack([iu,iv])
    il=-(bridge['b']@(fullfit['T'].T@gc))*augL
    ve=np.cov(coef.T,ddof=1)/len(a);vm=np.cov(im.T,ddof=1)/len(iu)
    vl=np.zeros((2,2));vl[0,0]=np.var(il,ddof=1)/len(il)
    total=ve+vm+vl
    if not np.isfinite(total).all():raise FloatingPointError('nonfinite variance')
    direction=np.array([1.,-TAU]);den=direction@total@direction
    if den<=0:raise FloatingPointError('nonpositive variance')
    popB,popG,_,kunit,_=geometry(J,cell['design'],cell.get('proxy_reliability',.6))
    th=np.zeros(len(popB));th[:len(theta)]=theta
    norm=np.sqrt(th@popB@th)
    alignment=(th@popB@kunit/norm)**2 if norm>0 else np.nan
    leakage=np.linalg.norm(popG.T@th)/norm if norm>0 else np.nan
    diagnostic={'alignment':alignment,'leakage':leakage,
                'training_variance_share':direction@(vm+vl)@direction/den,
                'log_variance_share':direction@vm@direction/den}
    if details:return mean,ve,total,diagnostic,im,il
    return mean,ve,total,diagnostic

def methods_for(cell):
    out=['task_joint','task_eval','hard_smd','linear_task','half_task','prediction','task_ipw']
    if cell['design']=='iv':out+=['dml_cue']
    return out

def one_rep(cell,rep,seed):
    started=time.perf_counter();rng=np.random.default_rng(np.random.SeedSequence([seed,int(cell['cell_id'][1:]),rep]))
    names=methods_for(cell)
    base={'cell_id':cell['cell_id'],'rep':rep}
    try:
        logs=draw(rng,cell['M'],cell,outcome=False)
        qdata=draw(rng,cell['Lq'],cell);bridge=draw(rng,cell['Lh'],cell);ev=draw(rng,cell['n'],cell)
        beta=fit_q(qdata,cell['design']);lam=.005*np.sqrt(5000/cell['M'])
        ff=fit_logs(logs,lam);lf=fit_logs(subset(logs,cell['J'],0),lam)
        hf=fit_logs(subset(logs,cell['J'],cell['J']//2),lam)
        base.update(labels_q=int(qdata['s'].sum()),labels_bridge=int(bridge['s'].sum()),labels_evaluation=int(ev['s'].sum()),
                    d=logs['b'].shape[1],r=logs['c'].shape[1],regularization=lam)
        out=[]
        for name in names:
            if name=='task_eval':
                mean,ve,total,diag=primary
            else:
                opts={};inst=ff
                if name=='hard_smd':opts['mode']='hard'
                elif name=='prediction':opts['mode']='pred'
                elif name=='linear_task':opts['P']=0;inst=lf
                elif name=='half_task':opts['P']=cell['J']//2;inst=hf
                elif name=='task_ipw':opts['ipw']=True
                elif name=='dml_cue':opts['cue']=True
                mean,ve,total,diag=score_method(logs,bridge,ev,ff,inst,beta,cell,**opts)
                if name=='task_joint':primary=(mean,ve,total,diag)
            res=evaluate(mean,ve if name=='task_eval' else total)
            out.append(dict(base,method=name,failure=0,failure_reason='',**diag,**res))
        elapsed=time.perf_counter()-started
        for row in out:row['seconds_all_methods']=elapsed
        return out
    except (np.linalg.LinAlgError,FloatingPointError,ValueError) as e:
        return [dict(base,method=name,failure=1,failure_reason=str(e),cover=1,reject_false=0,kind='all',bounded=0,
                     bounded_length=np.nan,root=np.nan,absolute_error=np.nan,alignment=np.nan,leakage=np.nan,
                     training_variance_share=np.nan,log_variance_share=np.nan,seconds_all_methods=time.perf_counter()-started) for name in names]

def run_cell(task):
    cell,reps,seed=task;rows=[]
    for rep in range(reps):rows+=one_rep(cell,rep,seed)
    import pandas as pd
    path=ROOT/'cells'/f"{cell['cell_id']}.csv.gz";path.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False,compression='gzip')
    return cell['cell_id'],len(rows),sum(row['failure'] for row in rows)

if __name__=='__main__':
    import argparse,pandas as pd
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    raw=(ROOT/'protocol.json').read_bytes();sha=hashlib.sha256(raw).hexdigest()
    assert sha==(ROOT/'protocol.sha256').read_text().split()[0]
    pro=json.loads(raw);start=time.perf_counter()
    jobs=[(c,pro['replications'],pro['seed']) for c in pro['cells'] if not(args.resume and (ROOT/'cells'/f"{c['cell_id']}.csv.gz").exists())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending=[pool.submit(run_cell,job) for job in jobs]
        for future in as_completed(pending):print(json.dumps({'completed':future.result()}),flush=True)
    frames=[pd.read_csv(ROOT/'cells'/f"{c['cell_id']}.csv.gz") for c in pro['cells']]
    data=pd.concat(frames,ignore_index=True);data.to_csv(ROOT/'replications.csv.gz',index=False,compression='gzip')
    meta={'protocol_sha256':sha,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'cells':len(frames),
          'replications_per_cell':pro['replications'],'method_replicates':len(data),'failures':int(data.failure.sum()),
          'elapsed_seconds_this_execution':time.perf_counter()-start,'workers':args.workers,'numpy_version':np.__version__}
    (ROOT/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta),flush=True)
