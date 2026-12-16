"""Frozen Criteo conditional masking experiment. See protocol and implementation spec.

Raw covariates/labels and evaluation-level predictions stay in a private cache,
not the distributable package. Model code cannot read evaluation outcomes.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse, csv, gzip, hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import qr, cho_factor, cho_solve
ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/'protocol.json').read_text())
CONT=[0,2,7,10]; CAT=[1,3,4,5,6,8,9,11]
Z95=1.959963984540054

def save(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def solve(a,b):
    return cho_solve(cho_factor((a+a.T)/2,lower=True,check_finite=True),b)
def log(message):print(message,flush=True)
def peak():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
def chunks(n,size=20000):
    for i in range(0,n,size):yield slice(i,min(i+size,n))

def prepare(data,cache):
    started=time.perf_counter(); cache.mkdir(parents=True,exist_ok=True)
    assert sha(data)==P['data']['sha256'],'Data checksum mismatch'
    n=P['data']['expected_rows']; perm=np.random.default_rng(P['split']['seed']).permutation(n)
    blocks=[('calibration',100000),('logs',2000000),('q',500000),('bridge',500000),('evaluation',1000000)]
    total=sum(v for _,v in blocks)
    inverse=np.full(n,-1,dtype=np.int32);inverse[perm[:total]]=np.arange(total,dtype=np.int32)
    split_hash=hashlib.sha256(perm[:total].astype('<i8').tobytes()).hexdigest()
    del perm
    x=np.lib.format.open_memmap(cache/'covariates.npy',mode='w+',dtype='float64',shape=(total,14))
    y=np.lib.format.open_memmap(cache/'labels_private.npy',mode='w+',dtype='float64',shape=(total,2));y[:]=np.nan
    seeds=np.random.SeedSequence(2026100554).spawn(2)
    masks={name:np.random.default_rng(seed).random(500000)<.02 for name,seed in zip(['q','bridge'],seeds)}
    offsets={};at=0
    for name,size in blocks:offsets[name]={'start':at,'n':size};at+=size
    seen=0
    for frame in pd.read_csv(data,chunksize=200000):
        dest=inverse[seen:seen+len(frame)];use=dest>=0;idx=dest[use]
        vals=frame.loc[use,[f'f{j}' for j in range(12)]+['treatment','exposure']].to_numpy(dtype=float)
        x[idx]=vals
        # Only observed training labels are retained. Evaluation labels remain private.
        permit=idx>=offsets['evaluation']['start']
        for name in ['q','bridge']:
            start=offsets[name]['start'];inside=(idx>=start)&(idx<start+500000)
            permit[inside]=masks[name][idx[inside]-start]
        y[idx[permit]]=frame.loc[use,['conversion','visit']].to_numpy(dtype=float)[permit]
        seen+=len(frame)
    assert seen==n
    x.flush();y.flush()
    for name,mask in masks.items():np.save(cache/(name+'_mask.npy'),mask)
    meta=dict(data_sha256=P['data']['sha256'],split_sha256=split_hash,blocks=offsets,
              selected_training_labels={k:int(v.sum()) for k,v in masks.items()},
              seconds=time.perf_counter()-started,peak_rss_mib=peak())
    save(cache/'split_metadata.json',meta);save(ROOT/'split_metadata.json',meta)
    log({'prepare':meta})

class Features:
    def __init__(self,calibration=None,state=None):
        self.lookup={j:{} for j in CAT}
        if state is not None:self.state=state;return
        self.state={'mean':calibration[:,CONT].mean(0).tolist(),
                    'sd':calibration[:,CONT].std(0).tolist()}
        raw=self.raw(calibration);self.state['selections']={}
        for kind,r in [('linear',69),('nested',79)]:
            c0=raw[:,:r];ci=self.select(c0);c=c0[:,ci]
            b0=np.column_stack([c,calibration[:,12,None]*c]);bi=self.select(b0)
            self.state['selections'][kind]={'c':ci.tolist(),'b':bi.tolist(),
                'dim_c':len(ci),'dim_b':len(bi)}
    @staticmethod
    def select(x):
        _,r,p=qr(x,mode='economic',pivoting=True,check_finite=True)
        retained=p[np.abs(np.diag(r))>1e-10*abs(r[0,0])]
        return np.sort(retained)
    def raw(self,x):
        n=len(x);out=np.zeros((n,79));out[:,0]=1
        sd=np.array(self.state['sd']);scaled=(x[:,CONT]-self.state['mean'])/np.where(sd>0,sd,1)
        scaled[:,sd==0]=0;u=np.tanh(scaled);out[:,1:5]=u
        for field in CAT:
            vals,inverse=np.unique(x[:,field],return_inverse=True)
            bins=[];signs=[];lookup=self.lookup[field]
            for v in vals:
                key=float(v)
                if key not in lookup:
                    digest=hashlib.sha256(f'2026100552|f{field}|{key:.17g}'.encode()).digest()
                    lookup[key]=(int.from_bytes(digest[:8],'big')%64,1 if digest[8]%2==0 else -1)
                b,s=lookup[key];bins.append(b);signs.append(s)
            out[np.arange(n),5+np.array(bins)[inverse]]+=np.array(signs)[inverse]/np.sqrt(8)
        out[:,69:73]=u*u;idx=73
        for j in range(4):
            for k in range(j+1,4):out[:,idx]=u[:,j]*u[:,k];idx+=1
        return out
    def transform(self,x,kind='nested',raw=None):
        raw=self.raw(x) if raw is None else raw
        sel=self.state['selections'][kind];c=raw[:,sel['c']]
        b=np.column_stack([c,x[:,12,None]*c])[:,sel['b']]
        return b,c
    def qdesign(self,x):
        b,c=self.transform(x)
        return np.column_stack([b,c[:,1:],x[:,13]])

def matrices(x,features,M):
    stats={}
    for kind in ['linear','nested']:
        s=features.state['selections'][kind];d,r=s['dim_b'],s['dim_c']
        stats[kind]={'B':np.zeros((d,d)),'C':np.zeros((r,r)),'G':np.zeros((d,r)),'t':np.zeros(d)}
    for sl in chunks(M):
        raw=features.raw(x[sl])
        for kind,s in stats.items():
            b,c=features.transform(x[sl],kind,raw);s['B']+=b.T@b;s['C']+=c.T@c
            s['G']+=b.T@c;s['t']+=b.T@x[sl,13]
    for s in stats.values():
        for k in s:s[k]/=M
    return stats

def geometry(s):
    B,C,G,t=[s[k] for k in ['B','C','G','t']]
    eigB=float(np.linalg.eigvalsh(B)[0]);eigC=float(np.linalg.eigvalsh(C)[0])
    if min(eigB,eigC)<1e-8:raise np.linalg.LinAlgError(f'Gram gate B={eigB}, C={eigC}')
    W=solve(B,G);H=G.T@W;eigH=float(np.linalg.eigvalsh(H)[0])
    if eigH<1e-8:raise np.linalg.LinAlgError(f'Gram gate H={eigH}')
    return W,H,dict(min_eigen_B=eigB,min_eigen_C=eigC,min_eigen_H=eigH)

def fit(cache):
    started=time.perf_counter();meta=json.loads((cache/'split_metadata.json').read_text())
    x=np.load(cache/'covariates.npy',mmap_mode='r'); ytrain=np.load(cache/'labels_private.npy',mmap_mode='r')
    def block(name):
        v=meta['blocks'][name];return slice(v['start'],v['start']+v['n'])
    features=Features(x[block('calibration')]);save(ROOT/'feature_state.json',features.state)
    qmask=np.load(cache/'q_mask.npy');qx=x[block('q')][qmask];qy=ytrain[block('q')][qmask]
    # No evaluation Y is indexed in this function.
    design=features.qdesign(qx);penalty=.1*np.eye(design.shape[1]);penalty[0,0]=0
    assert features.state['selections']['nested']['b'][0]==0,'Intercept not retained first'
    qbeta=solve(design.T@design/len(design)+penalty,design.T@qy/len(design))
    bx=x[block('bridge')];bmask=np.load(cache/'bridge_mask.npy');by=ytrain[block('bridge')]
    dimb=features.state['selections']['nested']['dim_b'];mu=np.zeros((dimb,2))
    for sl in chunks(len(bx)):
        b,c=features.transform(bx[sl]);q=np.clip(features.qdesign(bx[sl])@qbeta,0,1)
        selected=bmask[sl];aug=q.copy();aug[selected]+=(by[sl][selected]-q[selected])/.02
        mu+=b.T@aug/len(bx)
    coefficients={'qbeta':qbeta};fits=[];failures=[];diagnostics=[]
    for M in P['training']['M']:
        stats=matrices(x[block('logs')],features,M);lam=.005*np.sqrt(200000/M)
        try:
            full=stats['nested'];W,H,gate=geometry(full)
            T=solve(H+1e-6*np.eye(len(H)),W.T);hy=T@mu;hd=T@full['t']
            coefficients[f'hy_{M}']=hy;coefficients[f'hd_{M}']=hd
        except (np.linalg.LinAlgError,ValueError) as e:
            failures.extend(dict(M=M,method=m,reason=str(e)) for m in P['training']['methods']);continue
        for method in P['training']['methods']:
            kind='linear' if method=='task_soft_linear' else 'nested';s=stats[kind]
            try:
                W,H,gate=geometry(s);B,C,G,t=[s[k] for k in ['B','C','G','t']]
                if method.startswith('task_soft'):
                    Q=B+G@solve(C,G.T)/lam;theta=solve(Q,t);residual=float(np.linalg.norm(Q@theta-t))
                elif method=='hard_smd_nested':
                    theta=solve(B,t-G@solve(H,W.T@t));residual=float(np.linalg.norm(G.T@theta))
                else:theta=solve(B,t);residual=float(np.linalg.norm(B@theta-t))
                key=f'{method}_{M}';coefficients[key]=theta
                fits.append(dict(key=key,M=M,method=method,kind=kind))
                diagnostics.append(dict(key=key,**gate,lambda_value=lam,solver_or_constraint_residual=residual,
                    rms_direction=float(np.sqrt(theta@B@theta)),empirical_leakage=float(np.linalg.norm(G.T@theta)),
                    train_treatment_moment=float(theta@t)))
            except (np.linalg.LinAlgError,ValueError) as e:failures.append(dict(M=M,method=method,reason=str(e)))
        log({'M':M,'completed_fits':len(fits),'failures':failures})
    np.savez(ROOT/'fit_coefficients.npz',**coefficients)
    save(ROOT/'fit_diagnostics.json',dict(fits=diagnostics,failures=failures,
        q_training_labels=int(qmask.sum()),q_training_positives=qy.sum(0).astype(int).tolist(),
        bridge_training_labels=int(bmask.sum()),bridge_training_positives=by[bmask].sum(0).astype(int).tolist()))
    ev=x[block('evaluation')];n=len(ev)
    arr={name:np.lib.format.open_memmap(cache/(name+'.npy'),mode='w+',dtype='float64',shape=shape)
         for name,shape in [('a',(n,len(fits))),('qpred',(n,2)),('hy',(n,len(fits),2)),('hd',(n,len(fits))),('x0',(n,))]}
    for sl in chunks(n):
        raw=features.raw(ev[sl]);bn,cn=features.transform(ev[sl],raw=raw);bl,cl=features.transform(ev[sl],'linear',raw)
        arr['qpred'][sl]=np.clip(np.column_stack([bn,cn[:,1:],ev[sl,13]])@qbeta,0,1)
        arr['x0'][sl]=raw[:,1]
        for j,f in enumerate(fits):
            arr['a'][sl,j]=(bl if f['kind']=='linear' else bn)@coefficients[f['key']]
            arr['hy'][sl,j]=cn@coefficients[f"hy_{f['M']}"]
            arr['hd'][sl,j]=cn@coefficients[f"hd_{f['M']}"]
    for a in arr.values():a.flush()
    # This record is written before auditor/evaluation code opens evaluation Y.
    record=dict(fits=fits,failures=failures,seconds=time.perf_counter()-started,peak_rss_mib=peak(),
        scope='All fits frozen; no evaluation outcome has been indexed by fit().',
        hashes={p.name:sha(p) for p in [ROOT/'protocol.json',ROOT/'implementation_specification.json',
                ROOT/'run_criteo.py',ROOT/'feature_state.json',ROOT/'fit_coefficients.npz']})
    save(ROOT/'fit_freeze.json',record);log({'fit_freeze':record})

def sparse_sums(a,q,selected,y_observed,p,n):
    """Only selected labels are arguments. Returns augmentation sum and variance."""
    residual=a[selected]*(y_observed-q[selected]);ps=p[selected]
    return (residual/ps[:,None]).sum(0)/n,((1-ps)/ps**2)@(residual*residual)/n**2

def evaluate(cache,reps=1000):
    started=time.perf_counter();freeze=json.loads((ROOT/'fit_freeze.json').read_text())
    for name,h in freeze['hashes'].items():assert sha(ROOT/name)==h,f'Post-freeze change: {name}'
    assert reps==P['evaluation_masks']['replications']
    meta=json.loads((cache/'split_metadata.json').read_text());v=meta['blocks']['evaluation'];n=v['n'];sl=slice(v['start'],v['start']+n)
    # First access to full evaluation labels, by auditor after fit freeze.
    y=np.load(cache/'labels_private.npy',mmap_mode='r')[sl];d=np.load(cache/'covariates.npy',mmap_mode='r')[sl,13]
    aa=np.load(cache/'a.npy',mmap_mode='r');qpred=np.load(cache/'qpred.npy',mmap_mode='r')
    hy=np.load(cache/'hy.npy',mmap_mode='r');hd=np.load(cache/'hd.npy',mmap_mode='r');x0=np.load(cache/'x0.npy',mmap_mode='r')
    configurations=[];ac=[];qc=[];hc=[];slope=[];ref=[];outcols=[]
    for j,f in enumerate(freeze['fits']):
        for out,outcome in enumerate(P['variables']['Y']):
            root_intercept=float(np.mean(aa[:,j]*(y[:,out]-hy[:,j,out])))
            slope_j=float(np.mean(aa[:,j]*(d-hd[:,j])))
            for aug in ['learned','zero']:
                configurations.append(dict(**f,outcome=outcome,augmentation=aug))
                ac.append(aa[:,j]);qc.append(qpred[:,out] if aug=='learned' else np.zeros(n));hc.append(hy[:,j,out])
                slope.append(slope_j);ref.append(root_intercept);outcols.append(out)
    if not configurations:
        save(ROOT/'evaluation_metadata.json',dict(status='No fitted methods passed frozen gates',failures=freeze['failures']));return
    a=np.array(ac).T.copy();q=np.array(qc).T.copy();h=np.array(hc).T.copy();del ac,qc,hc
    slope=np.array(slope);ref=np.array(ref);outcols=np.array(outcols);k=len(slope)
    base=np.mean(a*(q-h),axis=0);del h
    # Full-label residuals below are auditor diagnostics only, never passed to sparse_sums.
    eref=a*(y[:,outcols]-q)
    constants=[];diagnostic=[];x=np.log(40);boundc=abs(a)*np.maximum(q,1-q)
    for eta in P['evaluation_masks']['eta']:
        r=1+eta*x0;r=r/r.mean()
        for labels in P['evaluation_masks']['expected_labels']:
            p=labels/n*r
            if np.any((p<=0)|(p>1)):raise ValueError('Frozen probability setting invalid')
            vu=((1-p)/p)@(boundc*boundc)/n**2
            bp=np.max(boundc*np.maximum(1,(1-p)/p)[:,None]/n,axis=0)
            radius=bp*x/3+np.sqrt((bp*x/3)**2+2*vu*x)
            exactv=((1-p)/p)@(eref*eref)/n**2
            lyap=(((1-p)**3/p**2+(1-p))@np.abs(eref)**3)/n**3/np.where(exactv>0,exactv**1.5,np.nan)
            vr=(((1-p)**3/p**3)@(eref**4))/n**4/np.where(exactv>0,exactv**2,np.nan)
            constants.append(dict(eta=eta,labels=labels,p=p,radius=radius))
            for j,cfg in enumerate(configurations):
                diagnostic.append(dict(**cfg,eta=eta,expected_labels=labels,reference_intercept=ref[j],slope=slope[j],
                    reference_root=None if slope[j]==0 else ref[j]/slope[j],
                    reference_geometry='point' if slope[j]!=0 else ('all' if ref[j]==0 else 'empty'),
                    exact_mask_variance=exactv[j],lyapunov_ratio=lyap[j],variance_ratio=vr[j],
                    variance_upper=vu[j],summand_bound=bp[j],bernstein_radius=radius[j],
                    bernstein_width=None if slope[j]==0 else 2*radius[j]/abs(slope[j]),
                    p_min=float(p.min()),p_max=float(p.max())))
    pd.DataFrame(diagnostic).to_csv(ROOT/'reference_diagnostics.csv',index=False)
    del eref,boundc
    rng=np.random.default_rng(P['evaluation_masks']['seed']);rows=0;checks=[]
    fields=['rep','M','method','outcome','augmentation','eta','expected_labels','labels','positives',
            'intercept','slope','root','bernstein_cover','gaussian_cover','bernstein_kind','gaussian_kind',
            'bernstein_width','gaussian_width','mask_variance_hat','gaussian_fallback']
    with gzip.open(ROOT/'replications.csv.gz','wt',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for rep in range(reps):
            u=rng.random(n)
            for setting in constants:
                p=setting['p'];selected=np.flatnonzero(u<p)
                # Only selected outcomes enter the feasible inference path.
                observed=y[selected][:,outcols]
                delta,varhat=sparse_sums(a,q,selected,observed,p,n);intercept=base+delta
                error=intercept-ref;rb=setting['radius'];fallback=varhat<=0
                rg=Z95*np.sqrt(np.maximum(varhat,0));rg[fallback]=np.inf
                if rep==0:
                    from mask_inference import mask_inference
                    for j in [0,k-1]:
                        cfg=configurations[j];fj=next(z for z,f in enumerate(freeze['fits']) if f['key']==cfg['key'])
                        out=outcols[j];s=np.zeros(n);s[selected]=1;yo=np.full(n,np.nan);yo[selected]=observed[:,j]
                        direct=mask_inference(a[:,j],d,hy[:,fj,out],hd[:,fj],q[:,j],s,yo,p)
                        err=max(abs(direct['intercept']-intercept[j]),abs(direct['mask_variance_hat']-varhat[j]),abs(direct['bernstein_radius']-rb[j]))
                        assert err<1e-10,(setting['eta'],setting['labels'],err)
                        checks.append(dict(eta=setting['eta'],labels=setting['labels'],config=j,max_error=err))
                for j,cfg in enumerate(configurations):
                    def kind(rad):
                        if np.isinf(rad):return 'all'
                        if slope[j]==0:return 'all' if abs(intercept[j])<=rad else 'empty'
                        return 'point' if rad==0 else 'interval'
                    kb,kg=kind(rb[j]),kind(rg[j])
                    # If no reference root exists, coverage is undefined, not a success.
                    cb='' if slope[j]==0 and ref[j]!=0 else int(abs(error[j])<=rb[j])
                    cg='' if slope[j]==0 and ref[j]!=0 else int(abs(error[j])<=rg[j])
                    writer.writerow(dict(rep=rep,M=cfg['M'],method=cfg['method'],outcome=cfg['outcome'],augmentation=cfg['augmentation'],
                        eta=setting['eta'],expected_labels=setting['labels'],labels=len(selected),positives=int(observed[:,j].sum()),
                        intercept=intercept[j],slope=slope[j],root='' if slope[j]==0 else intercept[j]/slope[j],
                        bernstein_cover=cb,gaussian_cover=cg,bernstein_kind=kb,gaussian_kind=kg,
                        bernstein_width=2*rb[j]/abs(slope[j]) if slope[j]!=0 else (np.inf if kb=='all' else 0),
                        gaussian_width=2*rg[j]/abs(slope[j]) if slope[j]!=0 else (np.inf if kg=='all' else 0),
                        mask_variance_hat=varhat[j],gaussian_fallback=int(fallback[j])))
                    rows+=1
            if (rep+1)%50==0:log({'replications':rep+1,'seconds':time.perf_counter()-started,'peak_rss_mib':peak()})
    save(ROOT/'evaluation_metadata.json',dict(replications=reps,method_evaluations=rows,seconds=time.perf_counter()-started,
        peak_rss_mib=peak(),direct_inference_checks=checks,code_sha256=sha(__file__),
        finite_sample_scope='Conditional on fixed release and all fitted functions; mask randomness only.',
        failures=freeze['failures']))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','fit','evaluate']);ap.add_argument('--data',type=Path);ap.add_argument('--cache',type=Path,required=True)
    args=ap.parse_args()
    if args.stage=='prepare':prepare(args.data,args.cache)
    elif args.stage=='fit':fit(args.cache)
    else:evaluate(args.cache)
