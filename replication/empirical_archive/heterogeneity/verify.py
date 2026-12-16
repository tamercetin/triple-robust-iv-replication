"""Independent finite-law, saved-results and two-block derivative checks."""
import csv
import itertools
import json
from fractions import Fraction as F

import numpy as np

import run


def exact_targets():
    masses = {}
    for u,z,q,c,d in itertools.product((-1,1), repeat=5):
        m = F(3,10)*u + F(1,2)*(F(4,5)*z+F(1,5)*(z*q-F(21,100)))
        p = F(1,2)*(1+F(3,10)*z*u)*(1+F(7,10)*q*u)*(1+F(3,5)*c*u)*(1+d*m)/16
        masses[u,z,q,c,d] = p
    assert sum(masses.values()) == 1
    result = {}
    for name in ("linear","interaction"):
        slope = effect_contrast = baseline = F(0)
        for (u,z,q,c,d),p in masses.items():
            a = z - F(3,7)*q if name == "linear" else z*q-F(21,100)
            at = a*F(1+d,2)
            slope += p*at
            effect_contrast += p*at*c
            baseline += p*a*F(1,5)*u
        assert baseline == 0 and slope != 0
        result[name] = {
            "slope":str(slope), "signed_modifier_contrast":str(effect_contrast/slope),
            "roots":[str(F(2,5)+eta*effect_contrast/slope) for eta in (F(0),F(1,10),F(1,5))]
        }
    return result


def check_rows(exact):
    def read(name):
        with (run.OUT / name).open(newline="") as f:
            return list(csv.DictReader(f))
    all_rows=read("replications.csv")
    assert len({(int(x["rep"]),x["dictionary"],x["eta"]) for x in all_rows})==12000
    summary=read("summary.csv")
    target_rows=read("population_targets.csv")
    for row in summary:
        label,eta = row["dictionary"], float(row["eta"])
        ix=run.ETAS.index(eta)
        r = [x for x in all_rows if x["dictionary"]==label and float(x["eta"])==eta]
        assert len(r)==2000
        assert abs(float(F(exact[label]["roots"][ix]))-float(row["root"]))<1.e-12
        est=np.array([float(x["estimate"]) for x in r])
        for key,observed in (("root_coverage","contains_root"),("ate_inclusion","contains_ate")):
            assert abs(float(row[key])-np.mean([int(x[observed]) for x in r]))<1.e-12
        assert abs(np.median(est)-float(row["median"]))<1.e-12
    assert len(summary)==len(target_rows)==6


def check_derivative():
    prob, ptrain, tv, ev, ipw=run.population()
    eps=1.e-6
    worst=0.
    for label in ("linear","interaction"):
        tr=run.features(tv,label)
        b, _, t=run.features(ev,label)
        theta, h, scores=run.training_system(ptrain,tr,1./run.M)
        # Check every basis-mass tangent via a centered finite difference
        # of the fixed-evaluation moment (all three Y laws at t=.4).
        db=b.T@(prob[:,None]*(ipw-.4*t[:,None]))
        influence=scores @ np.linalg.solve(h.T,np.vstack((db,np.zeros((2,3)))))
        for j in range(len(ptrain)):
            delta=-ptrain.copy()
            delta[j]+=1.
            th_plus,_,_=run.training_system(ptrain+eps*delta,tr,1./run.M)
            th_minus,_,_=run.training_system(ptrain-eps*delta,tr,1./run.M)
            numeric=(th_plus-th_minus)@db/(2.*eps)
            worst=max(worst,float(np.max(np.abs(numeric-influence[j]))))
        btr,ctr,ttr=tr
        B=btr.T@(ptrain[:,None]*btr)
        G=btr.T@(ptrain[:,None]*ctr)
        C=ctr.T@(ptrain[:,None]*ctr)
        direct=np.linalg.solve(B+run.M*G@np.linalg.solve(C,G.T),btr.T@(ptrain*ttr))
        assert np.max(np.abs(direct-theta))<1.e-10
    assert worst<1.e-8
    return worst


if __name__=="__main__":
    truth=exact_targets()
    check_rows(truth)
    print(json.dumps({"rational_enumeration":truth,
                      "max_training_derivative_absolute_error":check_derivative(),
                      "saved_summaries_verified":6, "unique_replication_rows":12000},indent=2))
