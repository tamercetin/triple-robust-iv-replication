"""MNAR finite-alphabet empirical study. Fitters receive observed counts only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import sys,itertools,json,csv,gzip,hashlib,time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.stats import norm
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'mnar/development_sources/stage2/code'))
sys.path.insert(0,str(R/'mnar/development_sources/stage4/code'))
import mnar_learners as learn
import stage4_inference as weak
V=np.array(list(itertools.product([-1.,1.],repeat=4)));Y=np.array([-1.,0.,1.]);NV=16;NY=3
PHI=np.column_stack([np.ones(NV),V[:,0],V[:,1],V[:,0]*V[:,1]])
ZETA=np.column_stack([np.ones(NV),V[:,2]])
METHODS=['joint','sequential','MAR_diagnostic','oracle_weight','uncentered_variance']
TAU=.4

@lru_cache(None)
def population(kappa,gamma,rho,selection,violation,compression):
    # Full observable law; latent U is integrated out before any data reach fitters.
    full=np.zeros((16,3,2,2));physical=np.zeros((16,3));selected=np.zeros_like(full)
    for v,(z,q,c,d) in enumerate(V):
        for u in [-1,1]:
            p=.5*(1+.3*u*z)/2*(1+.7*u*q)/2*(1+.6*u*c)/2
            md=.3*u+kappa*(.8*z+.2*(z*q-.21));p*= (1+d*md)/2
            mean=.4*d+.2*u;py=np.array([(.8-mean)/2,.2,(.8+mean)/2])
            for j,y in enumerate(Y):
                hprob=.5+gamma*(1+.2*z*q)*y
                for h in [0,1]:
                    ph=hprob if h else 1-hprob
                    for b in [0,1]:
                        pb=(1+compression)/2 if b==h else (1-compression)/2
                        full[v,j,h,b]+=p*py[j]*ph*pb
    mean_h=float(np.sum(full*np.array([-1.,1.])[None,None,:,None]))
    for v,(_,_,_,d) in enumerate(V):
        for j,y in enumerate(Y):
            for h in [0,1]:
                pr=rho*(1+selection*y+.1*d+violation*(2*h-1-mean_h));assert 0<pr<1
                selected[v,j,h,:]=full[v,j,h,:]*pr
    missing=full.sum(axis=1)-selected.sum(axis=1)
    rho_actual=selected.sum();assert abs(full.sum()-1)<1e-12 and abs(rho_actual-rho)<1e-12
    physical=rho_actual*full.sum(axis=(2,3))/selected.sum(axis=(2,3))
    observed=np.r_[missing.ravel(),selected.ravel()]
    assert abs(observed.sum()-1)<1e-12
    return {'full':full,'selected':selected,'missing':missing,'rho':rho_actual,'omega':physical,'observed':observed}

def draw(n,strata,law,rng):
    ns=rng.multinomial(n,np.full(strata,1/strata));result=[]
    for nn in ns:
        raw=rng.multinomial(int(nn),law['observed'])
        miss=raw[:64].reshape(16,2,2);sel=raw[64:].reshape(16,3,2,2)
        result.append({'full':miss+sel.sum(axis=1),'sel':sel,'missing':miss,'n':int(nn),'m':int(sel.sum())})
    return result

def channel_counts(data,view):
    # H marginal (view=0), B marginal (view=1).
    return (data['full'].sum(axis=2 if view==0 else 1),data['sel'].sum(axis=3 if view==0 else 2))

def eta(view):
    vv,h,b=np.meshgrid(np.arange(16),np.arange(2),np.arange(2),indexing='ij');ch=h if view==0 else b
    return np.concatenate([PHI[vv],PHI[vv]*ch[...,None]],axis=-1)
ETA=[eta(0),eta(1)]

def components(data,view):
    f,s=channel_counts(data,view);n=data['n'];m=data['m']
    if n==0 or m==0:raise ValueError('empty stratum or selected block')
    pf=f/n;ps=s/m;pV=pf.sum(axis=1);pVY=ps.sum(axis=2)
    wc=learn.inverse_sqrt(ZETA.T@(pV[:,None]*ZETA),1e-8)
    ck=wc@(ZETA.T@(pV[:,None]*PHI));d=PHI.T@(pV*V[:,3])
    return pf,ps,pV,pVY,ck,d

def weight_fit(data,view,lam):
    pf,ps,pV,pVY,ck,d=components(data,view)
    gu=32*pf.ravel()
    if gu.min()<1e-8:raise ValueError('calibration critic Gram gate')
    aw=np.zeros((32,48))
    for v in range(16):
        for h in range(2):aw[2*v+h,3*v:3*v+3]=np.sqrt(32*48)*ps[v,:,h]/np.sqrt(gu[2*v+h])
    bw=np.sqrt(32)*pf.ravel()/np.sqrt(gu)
    w=learn.fit_weights(aw,bw,lam,0.,4/np.sqrt(48))
    if not w.success or w.objective_gap_certificate>1e-6:raise ValueError('weight optimization certificate')
    return (np.sqrt(48)*w.coefficients).reshape(16,3),w.objective_gap_certificate

def direction_fit(data,view,lam,mode):
    pf,ps,pV,pVY,ck,d=components(data,view);gr=48*pVY.ravel()
    if gr.min()<1e-8:raise ValueError('recovery critic Gram gate')
    en=np.concatenate([np.repeat(PHI[:,None,:],2,axis=1),PHI[:,None,:]*np.arange(2)[None,:,None]],axis=2)
    rt=np.einsum('vyh,vhk->vyk',ps,en).reshape(48,8)*np.sqrt(48)/np.sqrt(gr)[:,None]
    my=(pVY[:,:,None]*Y[None,:,None]*PHI[:,None,:]).reshape(48,4)*np.sqrt(48)/np.sqrt(gr)[:,None]
    F=np.block([[ck,np.zeros((2,8))],[-my,rt]]);ell=np.r_[d,np.zeros(8)]
    if mode=='joint':
        fit=learn.fit_joint(F,ell,lam);al,be=fit.coefficients[:4],fit.coefficients[4:];gap=fit.objective_gap_certificate
    else:
        al=np.linalg.solve(ck.T@ck+lam*np.eye(4),lam*d);be=np.linalg.solve(rt.T@rt+lam*np.eye(8),rt.T@my@al);gap=0.
    return al,be,{'joint_gap':gap,'causal_emp_residual':float(np.linalg.norm(ck@al)),'recovery_emp_residual':float(np.linalg.norm(rt@be-my@al))}

def heads(data,omega,lam):
    pV=data['full'].sum(axis=(1,2))/data['n'];sel=data['sel'].sum(axis=(2,3))/data['m']
    Q=PHI.T@(pV[:,None]*ZETA);yy=PHI.T@(np.sum(sel*omega*Y[None,:],axis=1));dd=PHI.T@(pV*V[:,3])
    return learn.fit_heads(Q,yy,dd,lam)

def fit_mnar(w,j,h,view,mode,oracle=None):
    out=[]
    for ww,jj,hh in zip(w,j,h):
        if min(ww['m'],jj['m'],hh['m'])==0:raise ValueError('empty required labels')
        lam=.02*np.sqrt(2000/jj['m'])
        om,gap=weight_fit(ww,view,lam) if oracle is None else (oracle,0.)
        al,be,diag=direction_fit(jj,view,lam,mode);hy,hd=heads(hh,om,lam)
        out.append({'a':PHI@al,'g':ETA[view]@be,'hy':ZETA@hy,'hd':ZETA@hd,'omega':om,'weight_gap':gap,**diag})
    return out

def fit_mar(w,j,h):
    out=[]
    for ww,jj,hh in zip(w,j,h):
        lam=.02*np.sqrt(2000/max(jj['m'],1));pf,ps,pV,pVY,ck,d=components(jj,0)
        al=np.linalg.solve(ck.T@ck+lam*np.eye(4),lam*d)
        # Outcome and observation fits use all observed measurement cells, H and B.
        cnt=ww['sel'].sum(axis=1);ph=(cnt+.5)/(ww['full']+1);qh=np.einsum('vyhb,y->vhb',ww['sel'],Y)/(cnt+.5)
        hy_moment=hh['full']*qh+np.einsum('vyhb,vyhb->vhb',hh['sel'],(Y[None,:,None,None]-qh[:,None,:,:])/ph[:,None,:,:])
        p=hh['full'].sum(axis=(1,2))/hh['n'];Q=PHI.T@(p[:,None]*ZETA)
        hy,hd=learn.fit_heads(Q,PHI.T@(hy_moment.sum(axis=(1,2))/hh['n']),PHI.T@(p*V[:,3]),lam)
        out.append({'a':PHI@al,'q':qh,'p':ph,'hy':ZETA@hy,'hd':ZETA@hd})
    return out

def arrays(fit,mode='mnar'):
    # Values on the fixed observable state alphabet: missing (V,H,B), selected (V,Y,H,B).
    a=fit['a'][:,None,None];v=np.broadcast_to((fit['a']*(V[:,3]-fit['hd']))[:,None,None],(16,2,2))
    f=a*((fit['q'] if mode=='mar' else fit['g'])-fit['hy'][:,None,None]) if mode=='mar' else fit['g']-a*fit['hy'][:,None,None]
    if mode=='mar':u=a[:,None,:,:]*(Y[None,:,None,None]-fit['q'][:,None,:,:])/fit['p'][:,None,:,:]
    else:u=fit['omega'][:,:,None,None]*(a[:,None,:,:]*Y[None,:,None,None]-fit['g'][:,None,:,:])
    fv=np.r_[f.ravel(),np.broadcast_to(f[:,None,:,:],(16,3,2,2)).ravel()]
    vv=np.r_[v.ravel(),np.broadcast_to(v[:,None,:,:],(16,3,2,2)).ravel()]
    uv=np.r_[np.zeros(64),u.ravel()];sel=np.r_[np.zeros(64),np.ones(192)]
    return fv,vv,uv,sel

def moment_values(fits,counts,law,mode='mnar',uncentered=False):
    n=sum(d['n'] for d in counts);m=sum(d['m'] for d in counts)
    if m==0:raise ValueError('zero evaluation labels')
    fr=[];vr=[];ur=[];sr=[];cr=[]
    for fit,dat in zip(fits,counts):
        f,v,u,s=arrays(fit,mode);fr.append(f);vr.append(v);ur.append(u);sr.append(s);cr.append(np.r_[dat['missing'].ravel(),dat['sel'].ravel()])
    f,v,u,s,cnt=map(np.concatenate,(fr,vr,ur,sr,cr));pw=cnt/n;rh=m/n
    if mode=='mar':
        lhs=f+u;L=pw@lhs;J=pw@v;q=lhs-L;r=v-J
    else:
        cc=(cnt@u)/m;L=pw@f+cc;J=pw@v
        q=f-pw@f+s/rh*(u-cc) if not uncentered else f+s/rh*u-L
        r=v-J
    cv=np.array([[pw@(q*q),pw@(q*r)],[pw@(q*r),pw@(r*r)]])
    vt=float(np.array([1,-TAU])@cv@np.array([1,-TAU]))
    if vt<=0 or not np.isfinite(cv).all():raise ValueError('zero/nonfinite variance')
    cs=weak.invert_score(L,J,cv,n,norm.ppf(.975));pop=np.tile(law['observed']/len(fits),len(fits));rho=law['rho']
    if mode=='mar':
        popL=pop@(f+u);popJ=pop@v;chi=f+u-TAU*v-(popL-TAU*popJ)
    else:
        pc=pop@u/rho;popL=pop@f+pc;popJ=pop@v;chi=f-TAU*v-pop@(f-TAU*v)+s/rho*(u-pc)
    drift=popL-TAU*popJ;varpop=pop@(chi*chi);rK=eH=rT=eW=np.nan
    if mode=='mnar':
        kk=[];ee=[];tt=[];ww=[]
        fV=law['full'].sum(axis=(1,2,3));p1=law['selected']/rho
        for fit in fits:
            a=fit['a'];err=fit['hy']-TAU*fit['hd']-(.2/.6)*V[:,2]
            kval=[]
            for cvv in [-1,1]:
                ix=V[:,2]==cvv;pcv=fV[ix].sum();kval.append((fV[ix]@a[ix])**2/pcv)
            kk.append(sum(kval));ee.append(fV@(err*err))
            pc=p1.sum(axis=(2,3));tg=np.sum(p1*fit['g'][:,None,:,:],axis=(2,3))/pc
            tt.append(np.sum(pc*(a[:,None]*Y[None,:]-tg)**2));ww.append(np.sum(pc*(fit['omega']-law['omega'])**2))
        rK=np.sqrt(np.mean(kk));eH=np.sqrt(np.mean(ee));rT=np.sqrt(np.mean(tt));eW=np.sqrt(np.mean(ww))
    if not cs:geom='empty'
    elif len(cs)>1:geom='disconnected'
    elif cs[0]==(-np.inf,np.inf):geom='whole_line'
    elif not np.all(np.isfinite(cs[0])):geom='half_line'
    elif cs[0][0]==cs[0][1]:geom='singleton'
    else:geom='interval'
    bounded=bool(cs) and all(np.isfinite(lo) and np.isfinite(hi) for lo,hi in cs)
    return dict(cover=int(weak.contains(cs,TAU)),reject_08=int(not weak.contains(cs,.8)),geometry=geom,
      unbounded=int(any(not np.isfinite(lo) or not np.isfinite(hi) for lo,hi in cs)),finite_width=sum(hi-lo for lo,hi in cs) if bounded else np.nan,
      root=L/J if J!=0 else np.nan,L=L,J=J,score_drift=drift,population_variance=varpop,estimated_variance_true=vt,
      standardized_population_drift=np.sqrt(n)*drift/np.sqrt(varpop) if varpop>0 else np.nan,
      causal_leakage=rK,bridge_error=eH,recovery_residual=rT,true_weight_error=eW,
      max_weight_gap=max(x.get('weight_gap',0) for x in fits),max_joint_gap=max(x.get('joint_gap',0) for x in fits),
      failed=0,reason='',set_json=json.dumps(cs))

def failure(e):
    vals=['finite_width','root','L','J','score_drift','population_variance','estimated_variance_true','standardized_population_drift','causal_leakage','bridge_error','recovery_residual','true_weight_error','max_weight_gap','max_joint_gap']
    return {**{k:np.nan for k in vals},'cover':1,'reject_08':0,'geometry':'whole_line','unbounded':1,'failed':1,'reason':str(e),'set_json':'[[-Infinity, Infinity]]'}

def one_rep(cell,rep,entropy):
    law=population(*[float(cell[x]) for x in ['kappa','gamma','rho','selection','violation','compression']]);ns=[int(cell['n_weight'])]+[int(cell['n'])]*3;K=int(cell['strata']);ci=int(cell['cell_id'][1:])
    w,j,h,e=[draw(n,K,law,np.random.default_rng(np.random.SeedSequence([entropy,1,ci,rep,b]))) for b,n in enumerate(ns)]
    methods=METHODS+(['joint_compressed'] if cell['panel']=='channel_compression' else [])
    common=dict(cell_id=cell['cell_id'],rep=rep,panel=cell['panel'],n=int(cell['n']),strata=K,records_total=sum(ns),labels_weight=sum(x['m'] for x in w),labels_joint=sum(x['m'] for x in j),labels_heads=sum(x['m'] for x in h),labels_evaluation=sum(x['m'] for x in e))
    common['labels_total']=sum(common[k] for k in ['labels_weight','labels_joint','labels_heads','labels_evaluation']);rows=[];joint=None;joint_error=None
    for method in methods:
        try:
            if method=='MAR_diagnostic':fits=fit_mar(w,j,h);mode='mar'
            elif method=='uncentered_variance':
                if joint_error:raise ValueError(joint_error)
                fits=joint;mode='mnar'
            else:
                fits=fit_mnar(w,j,h,1 if method=='joint_compressed' else 0,'sequential' if method=='sequential' else 'joint',law['omega'] if method=='oracle_weight' else None);mode='mnar'
                if method=='joint':joint=fits
            row=moment_values(fits,e,law,mode,method=='uncentered_variance')
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
            row=failure(exc)
            if method=='joint' and joint is None:joint_error=str(exc)
        rows.append({**common,'method':method,**row})
    return rows

def worker(args):
    cell,start,stop,entropy,out=args;t=time.time();rows=[]
    for rep in range(start,stop):rows.extend(one_rep(cell,rep,entropy))
    p=Path(out)/f"{cell['cell_id']}_{start:04d}_{stop:04d}.csv.gz";tmp=p.with_suffix('.tmp')
    with gzip.open(tmp,'wt',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(p);return dict(cell=cell['cell_id'],start=start,stop=stop,rows=len(rows),seconds=time.time()-t)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--reps',type=int,default=1000);p.add_argument('--diagnostic',action='store_true');p.add_argument('--cells',default='');args=p.parse_args()
    pro=json.loads((R/'stage6/protocols/MNAR_protocol.json').read_text());cells=pro['rich_cells']
    if args.cells:cells=[c for c in cells if c['cell_id'] in args.cells.split(',')]
    if not args.diagnostic:assert args.reps==1000 and (R/'stage6/protocols/MNAR_implementation_freeze.json').exists()
    entropy=pro['seed']['diagnostic' if args.diagnostic else 'confirmatory'];out=R/'stage6/results'/('mnar_diagnostic' if args.diagnostic else 'mnar');out.mkdir(exist_ok=True)
    jobs=[(c,s,min(s+20,args.reps),entropy,str(out)) for c in cells for s in range(0,args.reps,20) if not (out/f"{c['cell_id']}_{s:04d}_{min(s+20,args.reps):04d}.csv.gz").exists()]
    started=time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k,f in enumerate(as_completed([ex.submit(worker,j) for j in jobs]),1):print(json.dumps({**f.result(),'batches_done':k,'batches_total':len(jobs),'elapsed':time.time()-started}),flush=True)
    (out/'execution.json').write_text(json.dumps({'complete':True,'elapsed':time.time()-started,'entropy':entropy,'workers':args.workers,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':main()
