"""Disclosed post-diagnostic calibration check. Does not change frozen main cells."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import json,hashlib,csv,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import simulation as s
ROOT=s.ROOT
base=dict(s.PROTOCOL['cells'][17]);base['cell_id']='F00'
large=dict(base,cell_id='F01',n=20000,L=20000,M=200000,labels=2000,strength=20)
known=dict(base,cell_id='F02')
PRO={'seed':2026100520,'replications':2000,
     'trigger':'Main cell C17 had joint coverage 0.923 (MCSE 0.00843).',
     'design':'A disclosed follow-up: repeat C17; increase all three sample sizes fourfold at the same rho and fixed causal coefficient; repeat C17 with known propensities but fitted outcome and instrument nuisances.',
     'cells':[dict(base,known_p=False),dict(large,known_p=False),dict(known,known_p=True)]}

def known_p_fit(x,lab,y,rho,pc,qc):
    b,c,f,xq=s.features(x,pc,qc);L=len(x);sel=lab==1
    alpha=np.array([1.,.6]);Fq=xq[sel].T@xq[sel]/(L*rho)
    beta=np.linalg.solve(Fq,xq[sel].T@y[sel]/(L*rho))
    b,c,f,xq,p,q,res,aug,dbeta,dalpha,clip=s.nuisance_arrays(x,lab,y,alpha,beta,rho,pc,qc)
    IFa=np.zeros_like(f);IFb=(xq@np.linalg.inv(Fq))*(res/rho)[:,None]
    mu=np.mean(b*aug[:,None],axis=0);Jb=b.T@dbeta/L
    IFmu=b*aug[:,None]-mu+IFb@Jb.T
    return alpha,beta,mu,IFa,IFb,IFmu,clip

def run(task):
    cell,start,stop=task
    if cell['known_p']:s.fit_nuisance=known_p_fit
    elif s.fit_nuisance.__name__=='known_p_fit':
        import importlib
        importlib.reload(s)
    rows=[]
    for rep in range(start,stop):rows.extend(s.one_rep(cell,rep,seed=PRO['seed']))
    return rows

if __name__=='__main__':
    path=ROOT/'followup_protocol.json'
    body=json.dumps(PRO,indent=2)+'\n'
    if path.exists():assert path.read_text()==body
    else:path.write_text(body)
    (ROOT/'followup_protocol.sha256').write_text(hashlib.sha256(body.encode()).hexdigest()+'  followup_protocol.json\n')
    print('Follow-up protocol frozen before follow-up outcomes.',flush=True)
    rows=[];started=time.perf_counter()
    tasks=[(cell,i,min(i+500,PRO['replications'])) for cell in PRO['cells'] for i in range(0,PRO['replications'],500)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for done in as_completed([pool.submit(run,t) for t in tasks]):rows.extend(done.result())
    rows.sort(key=lambda r:(r['cell_id'],r['rep'],r['method']))
    import gzip
    with gzip.open(ROOT/'followup_replications.csv.gz','wt',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    import pandas as pd
    df=pd.DataFrame(rows);out=[]
    for (cell,method),g in df.groupby(['cell_id','method']):
        p=g.cover.mean();out.append({'cell_id':cell,'method':method,'coverage':p,'mcse':np.sqrt(p*(1-p)/len(g)),
                                   'replications':len(g),'failures':int(g.failure.sum())})
    pd.DataFrame(out).to_csv(ROOT/'followup_summary.csv',index=False)
    print(pd.DataFrame(out).to_string(index=False),flush=True)
    (ROOT/'followup_metadata.json').write_text(json.dumps({'elapsed_seconds':time.perf_counter()-started,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2)+'\n')
