"""Frozen 42-cell MAR study: observed-data adapters, no oracle information in feasible fits."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,json,csv,time,traceback,hashlib,gzip
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import numpy as np
from scipy.stats import norm
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'historical/growing/code'))
import regularized_triv as ref
METHODS=['raw','dual_only','direct_anchor','full_system','full_covariate','oracle_anchor']
TAU=1.5;Z2=norm.ppf(.975)**2

def solve(a,b):
    return np.linalg.solve(a,b)

def safe_set(mean,cov,n):
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(cov)):raise ValueError('nonfinite moment/covariance')
    val,vec=np.linalg.eigh((cov+cov.T)/2);scale=max(np.max(np.abs(val)),1e-300)
    if val.min() < -1e-12*scale:raise ValueError('covariance PSD violation')
    psd=int(val.min()<0)
    if psd:cov=(vec*np.maximum(val,0))@vec.T
    vartau=float(np.array([1,-TAU])@cov@np.array([1,-TAU]))
    if vartau<=0:raise ValueError('zero variance at truth')
    co=np.array([n*mean[1]**2-Z2*cov[1,1],-2*n*mean[0]*mean[1]+2*Z2*cov[0,1],n*mean[0]**2-Z2*cov[0,0]])
    sc=np.max(np.abs(co))
    if sc:co=co/sc;co[np.abs(co)<1e-12]=0
    ss=ref.quadratic_set(co)
    return ss,cov,psd,vartau

def _summarize_score(score):
    n=len(score);m=score.mean(0);cov=np.cov(score,rowvar=False,ddof=1)
    ss,cov,psd,vt=safe_set(m,cov,n)
    contains=lambda t:any(lo<=t<=hi for lo,hi in ss)
    if not ss:geom='empty'
    elif len(ss)>1:geom='disconnected'
    elif np.isneginf(ss[0][0]) and np.isposinf(ss[0][1]):geom='whole_line'
    elif not np.all(np.isfinite(ss[0])):geom='half_line'
    elif ss[0][0]==ss[0][1]:geom='singleton'
    else:geom='interval'
    bounded=bool(ss) and all(np.isfinite(lo) and np.isfinite(hi) for lo,hi in ss)
    return dict(cover=int(contains(TAU)),reject_2=int(not contains(2.)),reject_25=int(not contains(2.5)),geometry=geom,
      finite_width=sum(hi-lo for lo,hi in ss) if bounded else np.nan,unbounded=int(any(not np.isfinite(lo) or not np.isfinite(hi) for lo,hi in ss)),
      root=m[0]/m[1] if m[1]!=0 else np.nan,mean0=m[0],mean1=m[1],moment_true=m[0]-TAU*m[1],
      variance_true=vt,standardized_moment=np.sqrt(n)*(m[0]-TAU*m[1])/np.sqrt(vt),
      covariance00=cov[0,0],covariance01=cov[0,1],covariance11=cov[1,1],
      near_degenerate=int(vt<1e-10*max(np.trace(cov),1e-300)),psd_adjustment=psd,failed=0,reason='',set_json=json.dumps(ss))

def failed(reason):
    keys=['finite_width','root','mean0','mean1','moment_true','variance_true','standardized_moment','covariance00','covariance01','covariance11']
    return {**{k:np.nan for k in keys},'cover':1,'reject_2':0,'reject_25':0,'geometry':'whole_line','unbounded':1,'near_degenerate':0,'psd_adjustment':0,'failed':1,'reason':str(reason),'set_json':'[[-Infinity, Infinity]]'}

def summarize_score(score):
    try:return _summarize_score(score)
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e:return failed(e)

def fit_fast(data,a,K,ridge):
    n=len(data.h);s,f,c,b=ref.features(data,K)
    def ls(F,y,w):return solve(F.T@(w[:,None]*F)+ridge*np.eye(F.shape[1]),F.T@(w*y))
    mass=np.full(n,1/n);beta=ls(s,data.s/a,mass)
    rad=abs(beta[2])+np.sqrt(2)*np.sum(np.abs(beta[3:]));lo=beta[0]+min(0,beta[1])-rad;hi=beta[0]+max(0,beta[1])+rad
    if lo<=.1 or hi>=1.2 or a*hi>1:raise ValueError('label-domain check failed')
    v=s@beta;obs=data.s.astype(bool);gamma=ls(f[obs],data.y[obs],mass[obs]/(a*v[obs]))
    alpha=ls(c,data.z,mass);delta=ls(b,data.d,mass)
    mu=f@gamma;aug=mu.copy();aug[obs]+=(data.y[obs]-mu[obs])/(a*v[obs])
    xi=ls(b,aug,mass)
    return np.r_[beta,gamma,alpha,delta,xi]

def derivative_targets(data,theta,dual,a,K):
    s,f,c,b=ref.features(data,K);ib,ig,ip,id_,il=ref.blocks(K)
    v=s@theta[ib];mu=f@theta[ig];pi=c@theta[ip];dc=b@theta[id_];lc=b@theta[il]
    w=data.s/(a*v);res=np.where(data.s,data.y,0)-mu;aug=mu+w*res;zr=data.z-pi;dr=data.d-dc;ar=aug-lc
    muq=theta[ig][3];bq=np.zeros_like(b);bq[:,2]=200*(data.q-.4);dq=bq@theta[id_];lq=bq@theta[il];augq=(1-w)*muq
    direct=np.column_stack([zr*(augq-lq),-zr*dq])
    gdual=(w*res)[:,None]*dual[ig][3]-(w*muq)[:,None]*(f@dual[ig])
    gdual+=dr[:,None]*(bq@dual[id_])-dq[:,None]*(b@dual[id_])
    gdual+=ar[:,None]*(bq@dual[il])+(augq-lq)[:,None]*(b@dual[il])
    return direct,direct-gdual

def fit_derivatives(data,theta,dual,a,K,bins):
    direct,full=derivative_targets(data,theta,dual,a,K);ids=ref.cell_ids(data,bins);cnt=np.bincount(ids,minlength=bins**3)
    if np.any(cnt==0):raise ValueError('empty derivative cell')
    clip=1e4*np.sqrt(1+K)
    def avg(target):return np.clip(np.column_stack([np.bincount(ids,weights=target[:,j],minlength=bins**3)/cnt for j in range(2)]),-clip,clip)
    return avg(direct),avg(full)

def combine(data):
    # Only observed data; q is irrelevant to this comparator.
    return ref.Data(**{k:np.concatenate([getattr(d,k) for d in data]) for k in ['h','v','t','z','d','s','y','q']})

def full_covariate(data,anchor,ev,a,K):
    tr=combine(data);allobs=combine([anchor,tr]);n=len(tr.h)
    T=ref.series(tr.t,K);one=np.ones(n)
    xp=np.column_stack([one,tr.z,tr.h,tr.v**2,T]);xy=np.column_stack([one,tr.d,tr.z,tr.h,tr.h**3,tr.v,T])
    xc=np.column_stack([one,tr.h,tr.h**2,tr.h**3,tr.v,tr.v**2,T])
    def ls(F,y,pen):return solve(F.T@F/len(F)+pen*np.eye(F.shape[1]),F.T@y/len(F))
    labpen=.01*np.sqrt((1+K)/(n*a));recpen=.01*np.sqrt((1+K)/len(allobs.h))
    be=ls(xp,tr.s/a,labpen)
    rad=abs(be[2])+np.sqrt(2)*np.sum(np.abs(be[4:]));lo=be[0]+min(0,be[1])+min(0,be[3])-rad;hi=be[0]+max(0,be[1])+max(0,be[3])+rad
    if lo<=.1 or hi>=1.2 or a*hi>1:raise ValueError('full-covariate label-domain check failed')
    obs=tr.s.astype(bool)
    if obs.sum()<xy.shape[1]:raise ValueError('full-covariate insufficient outcome labels')
    gm=ls(xy[obs],tr.y[obs],labpen);mu=xy@gm;aug=mu.copy();aug[obs]+=(tr.y[obs]-mu[obs])/(a*(xp@be)[obs])
    lc=ls(xc,aug,labpen)
    Ta=ref.series(allobs.t,K);oa=np.ones(len(allobs.h))
    xa=np.column_stack([oa,allobs.h,allobs.v,Ta]);xd=np.column_stack([oa,allobs.h,allobs.h**2,allobs.h**3,allobs.v,allobs.v**2,Ta])
    pi=ls(xa,allobs.z,recpen);de=ls(xd,allobs.d,recpen)
    Te=ref.series(ev.t,K);oe=np.ones(len(ev.h));pF=np.column_stack([oe,ev.z,ev.h,ev.v**2,Te]);yF=np.column_stack([oe,ev.d,ev.z,ev.h,ev.h**3,ev.v,Te]);cF=np.column_stack([oe,ev.h,ev.h**2,ev.h**3,ev.v,ev.v**2,Te]);aF=np.column_stack([oe,ev.h,ev.v,Te])
    mu=yF@gm;ae=mu.copy();ob=ev.s.astype(bool);ae[ob]+=(ev.y[ob]-mu[ob])/(a*(pF@be)[ob]);z=ev.z-aF@pi
    return np.column_stack([z*(ae-cF@lc),z*(ev.d-cF@de)])

def run_rep(cell,rep,entropy):
    ci=int(cell['cell_id'][1:]);n=int(cell['n_each_labeled_block']);a=float(cell['rho']);K=int(cell['K']);M=int(cell['M_outcome_free']);bins=int(cell['derivative_bins']);ridge=float(cell['ridge']);gamma=float(cell['dual_penalty'])
    ds=[ref.sample(sz,cell['regime'],float(cell['treatment_loading']),a,np.random.default_rng(np.random.SeedSequence([entropy,ci,rep,j]))) for j,sz in enumerate([M,n,n,n,n])]
    # Guard is supplied only X,Z. Feasible fitters never see the generator's q0.
    trueq=[d.q.copy() for d in ds];anchor=replace(ds[0],s=np.zeros(M,dtype=bool),y=np.full(M,np.nan),q=np.full(M,np.nan))
    gd=ref.guard_fit(anchor);raw=[replace(d,q=np.full(len(d.h),np.nan)) for d in ds[1:]];fitted=[ref.apply_guard(d,gd) for d in raw]
    info={'cell_id':cell['cell_id'],'rep':rep,'regime':cell['regime'],'panel':cell['panel'],'N_scale':float(cell['N_scale']),'M':M,'n':n,'K':K,
      'labels_nuisance':int(raw[0].s.sum()),'labels_dual':int(raw[1].s.sum()),'labels_derivative':int(raw[2].s.sum()),'labels_evaluation':int(raw[3].s.sum()),'anchor_labels_acquired':0,'records_total':M+4*n}
    info['labels_total']=sum(info[k] for k in ['labels_nuisance','labels_dual','labels_derivative','labels_evaluation'])
    res={}
    try:
        th=fit_fast(fitted[0],a,K,ridge);ge,se=ref.equations(fitted[3],th,a,K);res['raw']=summarize_score(se)
        try:
            cal=ref.evaluate(fitted[1],th,a,K);du=ref.dual_fit(cal,gamma);sc=se-ge@du;res['dual_only']=summarize_score(sc)
            try:
                dr,fu=fit_derivatives(fitted[2],th,du,a,K,bins);idx=ref.cell_ids(fitted[3],bins);zr=(fitted[3].z-fitted[3].q)[:,None]
                res['direct_anchor']=summarize_score(sc+dr[idx]*zr);res['full_system']=summarize_score(sc+fu[idx]*zr)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e:
                for m in ['direct_anchor','full_system']:res[m]=failed(e)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e:
            for m in ['dual_only','direct_anchor','full_system']:res[m]=failed(e)
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e:
        for m in METHODS[:4]:res[m]=failed(e)
    try:res['full_covariate']=summarize_score(full_covariate(raw[:3],anchor,raw[3],a,K))
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e:res['full_covariate']=failed(e)
    try:
        od=[replace(d,q=q) for d,q in zip(raw,trueq[1:])];th=fit_fast(od[0],a,K,ridge);du=ref.dual_fit(ref.evaluate(od[1],th,a,K),gamma);g,s=ref.equations(od[3],th,a,K);res['oracle_anchor']=summarize_score(s-g@du)
    except (ValueError,np.linalg.LinAlgError,FloatingPointError) as e:res['oracle_anchor']=failed(e)
    return [{**info,'method':m,**res[m]} for m in METHODS]

def worker(arg):
    cell,start,stop,entropy,out=arg;rows=[];t=time.time()
    for rep in range(start,stop):rows.extend(run_rep(cell,rep,entropy))
    path=Path(out)/f"{cell['cell_id']}_{start:04d}_{stop:04d}.csv.gz";tmp=path.with_suffix('.tmp')
    with gzip.open(tmp,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)
    return dict(cell=cell['cell_id'],start=start,stop=stop,rows=len(rows),seconds=time.time()-t)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=7);p.add_argument('--reps',type=int,default=1000);p.add_argument('--diagnostic',action='store_true');p.add_argument('--cells',default='');args=p.parse_args()
    prot=json.loads((ROOT/'next_study/protocol.json').read_text());cells=list(csv.DictReader((ROOT/'next_study/cells.csv').open()))
    if args.cells:cells=[c for c in cells if c['cell_id'] in args.cells.split(',')]
    entropy=prot['seeds']['implementation_diagnostic_entropy' if args.diagnostic else 'confirmatory_entropy']
    if not args.diagnostic:assert args.reps==1000 and (ROOT/'stage6/protocols/MAR_implementation_freeze.json').exists()
    out=ROOT/'stage6/results'/('mar_diagnostic' if args.diagnostic else 'mar');out.mkdir(exist_ok=True)
    jobs=[(c,s,min(s+20,args.reps),entropy,str(out)) for c in cells for s in range(0,args.reps,20) if not (out/f"{c['cell_id']}_{s:04d}_{min(s+20,args.reps):04d}.csv.gz").exists()]
    t=time.time();done=0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for f in as_completed([ex.submit(worker,j) for j in jobs]):
            d=f.result();done+=1;print(json.dumps({**d,'batches_done':done,'batches_total':len(jobs),'elapsed':time.time()-t}),flush=True)
    (out/'execution.json').write_text(json.dumps({'completed':True,'new_batches':done,'elapsed_seconds':time.time()-t,'entropy':entropy,'workers':args.workers,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()
