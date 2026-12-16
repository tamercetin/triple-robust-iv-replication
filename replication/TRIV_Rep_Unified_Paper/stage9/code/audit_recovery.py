"""Independent randomized-audit recovery. Fitters see only disclosed labels.

Established inverse-probability augmentation is used explicitly. This module
makes no claim of recovery from unaudited arbitrary MNAR data.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys
import numpy as np
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage8/code'));import pooled_recovery as pool
P,Z,V,Y=pool.P,pool.Z,pool.V,pool.Y
THETA=pool.THETA

def view(block,which=0):
    # Input contains selected outcomes and collapsed missing counts only.
    sel=np.stack([b['sel'] for b in block]).sum(4 if which==0 else 3)
    miss=np.stack([b['missing'] for b in block]).sum(3 if which==0 else 2)
    return sel,miss

def audit_view(aud,which=0):return np.stack(aud).sum(4 if which==0 else 3)

def vcounts(block):
    s,m=view(block);return s.sum((2,3))+m.sum(2)

def shrink_mean(num,den,prior=0.,strength=20.):return (num+strength*prior)/(den+strength)

def candidate_predictions(w,j1,aud1,alpha,which=0):
    sel,miss=view(w,which);K=len(w);den=sel.sum(2);num=(sel*Y[None,None,:,None]).sum(2)
    out={'zero':np.zeros((K,16,2)), 'selected_cell':shrink_mean(num,den)}
    _,pw=pool.base.observed(w,which)
    for name in ['constant','interaction','A','V']+(['KV'] if K>1 else []):
        try:
            _,_,_,_,b,s=pool.ols(pw,pool.dictionary(K,name))
            if np.min(abs(s))<1e-10:continue
            out['channel_'+name]=np.clip((np.arange(2)[None,None,:]-b[:,:,None])/s[:,:,None],-1,1)
        except np.linalg.LinAlgError:continue
    ad=audit_view(aud1,which);den=ad.sum(2);num=(ad*Y[None,None,:,None]).sum(2)
    mean=float(num.sum()/max(den.sum(),1))
    out['audit_cell']=shrink_mean(num,den,mean)
    return out

def policy(q,j1,aud1,alpha,which=0,budget=.02,floor=.01,cap=.10):
    _,miss=view(j1,which);ad=audit_view(aud1,which)
    sq=(Y[None,None,:,None]-q[:,:,None,:])**2
    num=(ad*sq).sum(2);den=ad.sum(2);glob=float(num.sum()/max(den.sum(),1))
    risk=shrink_mean(num,den,glob)
    ap=np.stack([P@al for al in alpha])[:,:,None]
    weight=abs(ap)*np.sqrt(np.maximum(risk,0))
    if miss.sum()==0 or weight.max()<1e-12:return np.full_like(q,budget)
    def avg(c):return float(np.sum(miss*np.clip(c*weight,floor,cap))/miss.sum())
    lo=0.;hi=1.
    for _ in range(60):
        if avg(hi)>=budget:break
        hi*=2
    for _ in range(60):
        mid=(lo+hi)/2
        if avg(mid)<budget:lo=mid
        else:hi=mid
    return np.clip((lo+hi)/2*weight,floor,cap)

def select(candidates,j1,aud1,j2,aud2,alpha,which=0,eta=.05):
    ad=audit_view(aud2,which);n=sum(b['n'] for b in j2)
    ap=np.stack([P@al for al in alpha])[:,:,None];rows=[];pairs={}
    for name,q in candidates.items():
        for pol,pi in [('uniform',np.full_like(q,.02)),('adaptive',policy(q,j1,aud1,alpha,which))]:
            val=ap[:,:,None,:]**2*(1-pi[:,:,None,:])/pi[:,:,None,:]*(Y[None,None,:,None]-q[:,:,None,:])**2/eta
            mu=float(np.sum(ad*val)/n);ss=max(0.,float(np.sum(ad*val**2)/n)-mu**2)*n/(n-1)
            pairs[name+'|'+pol]=(q,pi);rows.append((name+'|'+pol,mu,ss,float(val.max())))
    M=len(rows);log=np.log(4*M/.05)
    details=[dict(pair=name,risk=mu,radius=np.sqrt(2*ss*log/n)+7*ran*log/(3*(n-1))) for name,mu,ss,ran in rows]
    un=min((x for x in details if x['pair'].endswith('|uniform')),key=lambda x:x['risk'])
    both=min(details,key=lambda x:x['risk'])
    return pairs,un['pair'],both['pair'],details

def projection(h0,alpha):
    counts=vcounts(h0);n=counts.sum();p=counts/n;Q=[];ac=[]
    for row,al in zip(p,alpha):
        if row.sum()==0:raise ValueError('empty H0 stratum')
        qq=P.T@(row[:,None]*Z)/row.sum();G=qq.T@qq
        if np.linalg.eigvalsh(G).min()<1e-8:raise ValueError('causal projection Gram gate')
        aa=al-qq@np.linalg.solve(G,qq.T@al)
        if np.linalg.norm(aa)<1e-8:raise ValueError('projected direction gate')
        Q.append(qq);ac.append(aa)
    return np.array(ac),np.array(Q),p

def evaluation(e,aud,q,pi,av,which=0):
    sel,miss=view(e,which);ad=audit_view(aud,which);un=miss-ad.sum(2)
    assert np.min(un)>=0
    n=sel.sum()+miss.sum();d=V[:,3][None,:,None,None]
    yy=np.broadcast_to(Y[None,None,:,None],sel.shape)
    yaug=q[:,:,None,:]+(yy-q[:,:,None,:])/pi[:,:,None,:]
    counts=[sel,ad,un[:,:,None,:]];ys=[yy,yaug,q[:,:,None,:]]
    sums=np.zeros(2);second=np.zeros((2,2));xphi=np.zeros((len(e),4,2))
    for cc,y in zip(counts,ys):
        x=np.stack(np.broadcast_arrays(av[:,:,None,None]*y,av[:,:,None,None]*d),axis=-1)
        sums+=np.einsum('kvyh,kvyht->t',cc,x)
        second+=np.einsum('kvyh,kvyht,kvyhu->tu',cc,x,x)
        xphi[:,:,0]+=np.einsum('kvyh,kvyh,vj->kj',cc,np.broadcast_to(y,cc.shape),P)/n
        xphi[:,:,1]+=np.einsum('kvyh,kvyh,vj->kj',cc,np.broadcast_to(d,cc.shape),P)/n
    mean=sums/n;samplecov=(second/n-np.outer(mean,mean))*n/(n-1)
    samplecov=(samplecov+samplecov.T)/2
    # Exact uniform range over the declared support; no observed-range shortcut.
    vals=[]
    for t in THETA:
        for y in [-1.,1.]:
            for yy in [np.full_like(q,y),q,q+(y-q)/pi]:vals.append(av[:,:,None]*(yy-t*V[:,3][None,:,None]))
    ran=float(max(x.max() for x in vals)-min(x.min() for x in vals))
    return mean,samplecov,xphi,ran,int(n)

def fit(h0,h1,e,aud,q,pi,alpha,which=0):
    ac,Qs,ph=projection(h0,alpha);av=np.einsum('vj,kj->kv',P,ac)
    mean,scov,xx,ran,n=evaluation(e,aud,q,pi,av,which)
    gh=np.zeros((len(h0),16,2))
    for k,(Q,al,aa) in enumerate(zip(Qs,alpha,ac)):
        G=Q.T@Q;rr=np.linalg.solve(G,Q.T@al)
        for z in range(2):
            x=xx[k,:,z];u=np.linalg.solve(G,Q.T@x);px=x-Q@u
            dq=-np.outer(px,rr)-np.outer(aa,u)
            gh[k,:,z]=(np.einsum('ij,vi,vj->v',dq,P,Z)-np.sum(dq*Q))/ph[k].sum()
    gh-=np.einsum('kv,kvj->j',ph,gh)
    nh=sum(b['n'] for b in h0)
    cov=scov/n+np.einsum('kv,kvi,kvj->ij',ph,gh,gh)/nh
    cv=vcounts(h1);nc=cv.sum();pc=cv/nc;K=len(h1);log=np.log(4*(2*K)/.01);bh=0.
    for k in range(K):
        gg=av[k,:,None]*Z;mu=pc[k]@gg;ss=(pc[k]@(gg**2)-mu**2)*nc/(nc-1)
        # Includes zero outside the stratum; bound is valid also for K=1.
        rg=np.maximum(gg.max(0),0)-np.minimum(gg.min(0),0)
        rad=np.sqrt(2*np.maximum(ss,0)*log/nc)+7*rg*log/(3*(nc-1))
        bh+=float(np.max(abs(mu)+rad))
    reg=pool.base.old.weak.invert_score(*mean,cov,1,norm.ppf(.975))
    loge=np.log(4/.04);linear=7*ran*loge/(3*(n-1))
    finite=pool.base.old.weak.invert_score(*mean,scov,n,np.sqrt(2*loge),bias0=bh+linear,theta=THETA)
    return reg,finite,dict(L=float(mean[0]),J=float(mean[1]),root=float(mean[0]/mean[1]) if mean[1] else np.nan,bias_projection=bh,range_term=linear,score_range=ran,variance_L=float(cov[0,0]),audit_count=int(np.stack(aud).sum()))
