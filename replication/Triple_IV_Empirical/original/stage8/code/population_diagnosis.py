"""Post-confirmatory explanation only; no new data or estimator changes."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R/'stage8/code'));import pooled_recovery as p
cells=pd.read_csv(R/'stage8/protocols/rich_cells.csv').set_index('cell_id');out=[]
for cid in ['R03','R09','R11']:
    cell=cells.loc[cid];law=p.base.old.population(*[float(cell[x]) for x in ['kappa','gamma','rho','selection','violation','compression']])
    obs=np.r_[law['missing'].sum(2).ravel(),law['selected'].sum(3).ravel()][None,:]
    Q=p.P[p.VI].T@(obs[0,:,None]*p.Z[p.VI]);a=p.P[p.VI].T@(obs[0]*p.V[p.VI,3]);a-=Q@np.linalg.solve(Q.T@Q,Q.T@a);a/=np.linalg.norm(a)
    for model in ['constant','interaction','A']:
        val,g,meta=p.moments(obs,obs,obs,[a],p.dictionary(1,model))
        out.append(dict(cell_id=cid,model=model,L=val[0],J=val[1],population_drift=val[0]-.4*val[1],population_root=val[0]/val[1]))
(R/'stage8/audit/postconfirmation_population_drift.json').write_text(json.dumps(dict(scope='Post-confirmatory population diagnosis, no new datasets or estimator changes',rows=out),indent=2))
