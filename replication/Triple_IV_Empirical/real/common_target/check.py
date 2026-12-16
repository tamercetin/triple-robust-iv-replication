"""Check whether the three JTPA rules differ after common-population standardization."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'jtpa'))
from compare import RULES, SEEDS, prepare, split, fit, choose, estimate

def check(archive,out):
    cohort,masked,sealed=prepare(archive)
    original=pd.read_csv(Path(__file__).resolve().parents[1]/"jtpa"/"estimates.csv").set_index(["seed","rule"])
    rows=[]
    for seed in SEEDS:
        train=split(cohort,seed)
        test=~train
        df=cohort.loc[test].reset_index(drop=True)
        share=df.site.value_counts(normalize=True).sort_index()
        policy=choose(cohort,train)
        m,p,_=fit(cohort,masked,train)
        q=m[test].copy()
        s=df.S.to_numpy(bool)
        q[s]+=(masked[test][s]-q[s])/p[test][s]
        for name in RULES:
            mass=policy[name]*share
            mass/=mass.sum()
            row=dict(seed=seed,rule=name,n_eval=len(df),n_visible=s.sum(),zero_mass_sites=int((mass<=0).sum()),
                     min_site_mass=mass.min(),total_variation_from_target=float(abs(mass-share).sum()/2))
            if (mass<=0).any():
                row['status']='support_failure'
            else:
                correction=share/mass
                weight=mass*correction
                row['max_mass_difference_after']=abs(weight-share).max()
                row['status']='restandardized'
                input_arrays={'early_first_stage':df.D.to_numpy(),'offer_itt':q}
                for quantity,v in input_arrays.items():
                    theta,se=estimate(df,v,weight)
                    row.update({quantity:theta,quantity+'_se':se,quantity+'_lo':theta-1.96*se,quantity+'_hi':theta+1.96*se})
                # Held-out full Y enters only after training, selection and masked contrasts above.
                ref=sealed[test]
                for quantity,v in [('full_ui_ref',ref),('own_ref_gap',q-ref)]:
                    theta,se=estimate(df,v,weight)
                    row.update({quantity:theta,quantity+'_se':se,quantity+'_lo':theta-1.96*se,quantity+'_hi':theta+1.96*se})
                for field in ('early_first_stage','offer_itt','offer_itt_se','full_ui_ref','own_ref_gap','own_ref_gap_se'):
                    np.testing.assert_allclose(row[field],original.loc[(seed,'fixed'),field],rtol=1e-9,atol=1e-8)
            rows.append(row)
    out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out,index=False,float_format='%.12g')
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,default=Path(__file__).with_name('results.csv'))
    a=p.parse_args()
    check(a.archive,a.out)
