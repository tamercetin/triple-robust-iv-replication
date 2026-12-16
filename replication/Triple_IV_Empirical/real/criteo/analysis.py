"""Frozen 4-stratum instrument-choice comparison conditional on the Criteo v2.1 release."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "frozen"))
import run_criteo as prior

ETA = (0.8, 0.0)
OUTCOMES = ("conversion", "visit")
Z95 = 1.959963984540054


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group(f0, cuts):
    return np.searchsorted(cuts, f0, side="right")


def totals(groups, values, k):
    return np.bincount(groups, weights=values, minlength=k)


def dump(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


def q_predictions(features, coefficients, x):
    q = np.empty((len(x), 2))
    for ix in prior.chunks(len(x), size=10_000):
        q[ix] = np.clip(features.qdesign(x[ix]) @ coefficients, 0, 1)
    return q


def relative(x, features, eta):
    mean = features.state["mean"][0]
    sd = features.state["sd"][0]
    return 1 + eta * np.tanh((x - mean) / sd)


def effect_set(intercept, slope, radius):
    if not np.isfinite(radius):
        return ["all", -np.inf, np.inf, np.inf]
    if slope == 0:
        if abs(intercept) <= radius:
            return ["all", -np.inf, np.inf, np.inf]
        return ["empty", np.nan, np.nan, 0]
    root = intercept / slope
    halfwidth = radius / abs(slope)
    return ["point" if halfwidth == 0 else "interval", root-halfwidth, root+halfwidth, 2*halfwidth]


def stamp(frame, path):
    pd.DataFrame(frame).to_csv(path, index=False, float_format="%.15g")


def inputs(cache):
    split = json.loads((cache / "split_metadata.json").read_text())
    known = json.loads((ROOT / "frozen/split_metadata.json").read_text())
    assert all(split[k] == known[k] for k in ("data_sha256", "split_sha256", "blocks", "selected_training_labels"))
    x = np.load(cache / "covariates.npy", mmap_mode="r")
    y = np.load(cache / "labels_private.npy", mmap_mode="r")
    features = prior.Features(state=json.loads((ROOT / "frozen/feature_state.json").read_text()))
    coefficients = np.load(ROOT / "frozen/fit_coefficients.npz")["qbeta"]
    blocks = {name: slice(v["start"], v["start"]+v["n"]) for name,v in split["blocks"].items()}
    return blocks, x, y, features, coefficients


def fit(cache, out):
    blocks, x, private, features, coefficients = inputs(cache)
    logs, bx = x[blocks["logs"]], x[blocks["bridge"]]
    cal = x[blocks["calibration"],0]
    cuts = np.unique(np.quantile(cal, [.25,.5,.75]))
    # Right-tied groups: a cut at the observed minimum creates a spurious empty first bin.
    cuts = cuts[cuts > cal.min()]
    g = group(logs[:,0], cuts)
    k = len(cuts)+1
    counts = np.bincount(g, minlength=k)
    assert k>=2 and counts.min()>0
    e = totals(g, logs[:,12], k) / counts
    hd = totals(g, logs[:,13], k) / counts
    raw = logs[:,12] - e[g]
    G = totals(g, raw*logs[:,13], k)/len(g)
    B = totals(g, raw**2, k)/len(g)
    assert (B>0).all() and G.max()>0
    bg = group(bx[:,0], cuts)
    braw = bx[:,12] - e[bg]
    br = np.load(cache / "bridge_mask.npy")
    assert br.sum()==9936
    # Only training outcomes admitted to the fit are Bernoulli .02 selected bridge records.
    by = private[blocks["bridge"]][br]
    assert np.isfinite(by).all()
    bq = q_predictions(features, coefficients, bx)
    hy = np.empty((k,2))
    for col in range(2):
        aug = bq[:,col].copy()
        aug[br] += (by[:,col]-bq[br,col])/.02
        hy[:,col] = totals(bg, aug, k)/np.bincount(bg, minlength=k)
    fit_rows = []
    def normed(w):
        return w / np.sqrt(np.dot(B,w*w))
    for eta in ETA:
        pb = .01*relative(bx[:,0],features,eta) / relative(logs[:,0],features,eta).mean()
        assert np.all((pb>0)&(pb<=1))
        for col,name in enumerate(OUTCOMES):
            cost = totals(bg[br], braw[br]**2*(1-pb[br])/pb[br]*(by[:,col]-bq[br,col])**2/.02,k)/len(bx)
            Cs = .95*cost + .05*B*(cost.sum()/B.sum())
            assert np.min(Cs)>0
            for rule,w in [("fixed",np.ones(k)),("sequential",np.maximum(G,0)/B),
                           ("recovery_aware",np.maximum(G,0)/Cs)]:
                w = normed(w)
                for j in range(k):
                    use = br & (bg==j)
                    fit_rows.append(dict(eta=eta,outcome=name,rule=rule,stratum=j,
                        n_instrument=int(counts[j]),n_bridge=int((bg==j).sum()),observed_bridge=int(use.sum()),
                        positives_bridge=int(by[bg[br]==j,col].sum()),e=e[j],hD=hd[j],hY=hy[j,col],B=B[j],G=G[j],
                        cost=cost[j],shrunk_cost=Cs[j],weight=w[j],train_weighted_slope=float(np.dot(w,G))))
    stamp(fit_rows,out/"training.csv")
    dump(out/"fit_freeze.json",dict(protocol_sha256=sha(ROOT/"protocol.md"), code_sha256=sha(ROOT/"analysis.py"),
       source_hashes={p.name:sha(p) for p in sorted((ROOT/"frozen").glob("*")) if p.is_file()},
       training_sha256=sha(out/"training.csv"),cuts=cuts.tolist(),description="No evaluation labels or reference statistics used."))
    print("Fitted and frozen", flush=True)


def evaluate(cache,out):
    freeze = json.loads((out/"fit_freeze.json").read_text())
    assert freeze["training_sha256"]==sha(out/"training.csv") and freeze["code_sha256"]==sha(ROOT/"analysis.py")
    assert freeze["protocol_sha256"]==sha(ROOT/"protocol.md")
    assert all(sha(ROOT/"frozen"/name)==hashval for name,hashval in freeze["source_hashes"].items())
    blocks, x, private, features, coefficients = inputs(cache)
    ev = x[blocks["evaluation"]]
    n = len(ev)
    assert n==1_000_000
    fits = pd.read_csv(out/"training.csv")
    eq = q_predictions(features,coefficients,ev)
    eg = group(ev[:,0], freeze["cuts"])
    uniforms = np.random.default_rng(2026100553).random(n)
    ev_labels = private[blocks["evaluation"]]
    engines = {}
    estimates = []
    intervals = []
    pairs = []
    keep = {}
    for (eta,name,rule), training in fits.groupby(["eta","outcome","rule"],sort=False):
        t = training.sort_values("stratum")
        col=OUTCOMES.index(name)
        rel = relative(ev[:,0], features, eta)
        p = .01 * rel/rel.mean()
        s = np.flatnonzero(uniforms < p)
        a = (ev[:,12] - t.e.to_numpy()[eg]) * t.weight.to_numpy()[eg]
        h_y=t.hY.to_numpy()[eg]
        h_d=t.hD.to_numpy()[eg]
        di=a*(ev[:,13]-h_d)
        slope = np.mean(di)
        # Feasible stage indexes observed outcomes only. No reference or full-evaluation Y in this loop.
        yo = ev_labels[s,col]
        for aug in ["aipw","ipw"]:
            q=eq[:,col] if aug=="aipw" else np.zeros(n)
            r=a[s]*(yo-q[s])
            intercept=np.mean(a*(q-h_y)) + np.sum(r/p[s])/n
            se=np.sqrt(np.dot((1-p[s])/p[s]**2,r*r))/n
            rb=abs(a)*np.maximum(q,1-q)
            vup=np.dot((1-p)/p,rb**2)/n**2
            bound=np.max(rb*np.maximum(1,(1-p)/p))/n
            v=bound*np.log(40)/3
            radius=v+np.sqrt(v*v+2*vup*np.log(40))
            key=(eta,name,rule,aug)
            engines[key]=(a,q,h_y,p)
            keep[key]=(s,r,slope)
            est=intercept/slope if slope!=0 else np.nan
            estimates.append(dict(eta=eta,outcome=name,rule=rule,augmentation=aug,n=n,observed=len(s),positives=int(yo.sum()),
              ipw_ess=float(np.sum(1/p[s])**2/np.sum(1/p[s]**2)),p_min=p.min(),p_max=p.max(),slope=slope,
              slope_row_iid_se=np.std(di,ddof=1)/np.sqrt(n),eval_instrument_rms=np.sqrt(np.mean(a*a)),
              intercept=intercept,estimate=est,mask_moment_se=se,
              mean_a=float(np.mean(a)),max_abs_stratum_mean_a=max(abs(np.mean(a[eg==j])) for j in range(len(t)))))
            for kind,rad in [("gaussian95",Z95*se if se>0 else np.inf),("bernstein95",radius)]:
                geom,lo,hi,width=effect_set(intercept,slope,rad)
                intervals.append(dict(eta=eta,outcome=name,rule=rule,augmentation=aug,procedure=kind,
                                      geometry=geom,lo=lo,hi=hi,width=width))
    stamp(estimates,out/"masked_estimates.csv")
    stamp(intervals,out/"intervals.csv")
    dump(out/"masked_freeze.json",dict(masked_estimates_sha256=sha(out/"masked_estimates.csv"),
        intervals_sha256=sha(out/"intervals.csv"),fit_freeze_sha256=sha(out/"fit_freeze.json"),
        scope="All feasible estimates and uncertainty sets frozen before unveiling the complete evaluation outcomes."))
    print("Masked estimates frozen",flush=True)
    results=[]
    for row in estimates:
        eta,name,rule,aug = (row[k] for k in ["eta","outcome","rule","augmentation"])
        key = (eta,name,rule,aug)
        col=OUTCOMES.index(name)
        a,q,h_y,p=engines[key]
        y=ev_labels[:,col]
        ref=np.mean(a*(y-h_y))
        exact=np.sqrt(np.dot((1-p)/p, (a*(y-q))**2))/n
        slope=row["slope"]
        err=row["intercept"]-ref
        results.append(dict(**row,full_intercept=ref,full_root=ref/slope if slope else np.nan,moment_error=err,
           standardized_moment_error=err/row["mask_moment_se"] if row["mask_moment_se"]>0 else np.nan,
           root_error=err/slope if slope else np.nan,exact_mask_moment_se=exact,
           exact_mask_root_se=exact/abs(slope) if slope else np.inf))
    result=pd.DataFrame(results)
    for (eta,name,aug),frame in result.groupby(["eta","outcome","augmentation"],sort=False):
        f=frame.set_index("rule")
        R=f.loc["recovery_aware"]
        for baseline in ["sequential","fixed"]:
            T=f.loc[baseline]
            s,rc,dc=keep[(eta,name,"recovery_aware",aug)]
            st,rt,dt=keep[(eta,name,baseline,aug)]
            assert np.array_equal(s,st)
            if not dc or not dt:
                continue
            ac,q,_,p=engines[(eta,name,"recovery_aware",aug)]
            at=engines[(eta,name,baseline,aug)][0]
            v=np.dot((1-p[s])/p[s]**2,(rc/dc-rt/dt)**2)/n**2
            pair_err=R.root_error-T.root_error
            exact_v=np.dot((1-p)/p,((ac/dc-at/dt)*(ev_labels[:,OUTCOMES.index(name)]-q))**2)/n**2
            pairs.append(dict(eta=eta,outcome=name,augmentation=aug,comparison="recovery_aware_minus_"+baseline,
                 estimate_difference=R.estimate-T.estimate,full_root_difference=R.full_root-T.full_root,
                 difference_in_root_errors=pair_err,paired_mask_se=np.sqrt(v),paired_exact_mask_se=np.sqrt(exact_v),
                 error_difference_gaussian95_lo=pair_err-Z95*np.sqrt(v),error_difference_gaussian95_hi=pair_err+Z95*np.sqrt(v),
                 exact_mask_root_se_ratio=R.exact_mask_root_se/T.exact_mask_root_se))
    stamp(results,out/"results.csv")
    stamp(pairs,out/"paired.csv")
    print("References completed", flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",required=True,type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"output")
    parser.add_argument("stage",choices=("fit","evaluate","both"))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.stage in ("fit","both"):
        fit(args.cache,args.out)
    if args.stage in ("evaluate","both"):
        evaluate(args.cache,args.out)
