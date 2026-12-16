"""Independent population and derivative checks, before confirmation."""
from pathlib import Path
import sys,json
import numpy as np
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage8/code'));import pooled_recovery as p
import adaptive_projection as a
import run_stage8 as run
checks=[]
def ck(name,value):
    assert value,name;checks.append(name)
def main():
    rng=np.random.default_rng(202610062000);law=p.base.old.population(.3,.4,.1,.5,0,1)
    blocks=[p.base.old.draw(80000,2,law,rng) for _ in range(4)]
    pp=[p.base.observed(blocks[i])[1] for i in [0,2,3]];alpha=p.directions(blocks[1])
    for name in ['constant','interaction','A','V','KV']:
        f=p.dictionary(2,name);v,grad,meta=p.moments(*pp,alpha,f)
        for b in range(3):
            for ii in range(4):
                dd=rng.normal(size=pp[b].shape);dd-=dd.mean();dd/=np.linalg.norm(dd)
                pert=[x.astype(complex) for x in pp];pert[b]+=1j*1e-24*dd
                num=p.moments(*pert,alpha,f)[0].imag/1e-24
                ana=np.einsum('ko,koj->j',dd,grad[b])
                ck(f'{name}_derivative_{b}_{ii}',np.allclose(num,ana,atol=1e-8,rtol=1e-8))
            ck(f'{name}_center_{b}',np.max(abs(np.einsum('ko,koj->j',pp[b],grad[b])))<1e-10)
    import csv
    cells=list(csv.DictReader((R/'stage8/protocols/rich_cells.csv').open()))
    for cell in [cells[11]]+cells[24:]:
        K=int(cell['strata']);laws=[run.law_for(cell,k) for k in range(K)]
        obs=np.array([np.r_[l['missing'].sum(2).ravel(),l['selected'].sum(3).ravel()] for l in laws])/K
        al=[rng.normal(size=4) for _ in range(K)]
        for model in ['A','V','KV']:
            value,grad,meta=p.moments(obs,obs,obs,al,p.dictionary(K,model))
            drift=value[0]-.4*value[1]
            exact=0.
            for k,law in enumerate(laws):
                full=law['full'].sum(3);q=full[:,:,1]/full.sum(2)
                delta=q-meta['b'][k,:,None]-meta['s'][k,:,None]*p.Y
                exact+=np.sum(full.sum(2)*delta*(meta['avec'][k]/meta['s'][k])[:,None])/K
            ck(f"{cell['cell_id']}_{model}_drift_identity",abs(exact-drift)<2e-11)
            if cell['stress']!='nonlinear' and (model=='KV' or model=='V' and K==1 or model=='A' and not cell['stress']):ck(f"{cell['cell_id']}_{model}_zero",abs(drift)<2e-11)
            ck(f"{cell['cell_id']}_{model}_physical_bound",max(x['omega'].max() for x in laws)<4)
    # Direct targeted-bias inequality at a misspecified population fit.
    cell=cells[25];law=run.law_for(cell);obs=np.r_[law['missing'].sum(2).ravel(),law['selected'].sum(3).ravel()][None,:]
    val,g,meta=p.moments(obs,obs,obs,[np.array([0.,1.,-.4,0.])],p.dictionary(1,'A'))
    q=law['full'].sum(3)[:,:,1]/law['full'].sum((2,3))
    delta=q-meta['b'][0,:,None]-meta['s'][0,:,None]*p.Y
    B=4/law['rho']*np.sum(law['selected'].sum((2,3))*abs(delta)*abs(meta['avec'][0]/meta['s'][0])[:,None])
    ck('misspecified_population_bias_bound',abs(val[0]-.4*val[1])<=B)
    ck('nonlinear_stress_has_nonzero_target_bias',abs(val[0]-.4*val[1])>1e-4)
    law=run.pr.population(.2,.125,.1);n=320000
    tr=rng.multinomial(n//2,law['observed']);te=rng.multinomial(n//2,law['observed']);raw=tr+te
    fixed=p.cp.project(raw,tr,'UL');ad=a.project(raw,tr)
    ck('adaptive_truth',ad['intervals'][0][0]<=.8<=ad['intervals'][0][1])
    ck('adaptive_two_certificates',len(ad['certificates'])==2)
    ck('adaptive_not_wider',ad['intervals'][0][0]>=fixed['intervals'][0][0]-1e-7 and ad['intervals'][0][1]<=fixed['intervals'][0][1]+1e-7)
    G,g,E,e,ab,t,bb=p.cp.construct(raw,tr,'UL')
    x=np.zeros(len(ab));x[:32]=law['observed'];x[78:]=np.log(law['observed'][te>0])
    rows,rhs=a.cut_rows(law['observed']*.85,te,len(ab),ab)
    ck('new_tangents_contain_true_log',np.max(rows@x-rhs)<=1e-10)
    report=dict(passed=True,count=len(checks),checks=checks,projection_diagnostic=ad,scope='Numerical identities and containment checks, not formal proof verification.')
    (R/'stage8/audit/verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(passed=True,count=len(checks),projection=ad['intervals'],rounds=ad['rounds'],gaps=ad['gaps'])))
if __name__=='__main__':main()
