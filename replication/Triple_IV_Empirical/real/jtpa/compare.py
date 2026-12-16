"""JTPA holdout diagnostics. Usage: python compare.py Upjohn.zip [--out directory]."""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize

SEEDS = (416, 510, 521)
RULES = ("fixed", "sequential", "MAR_recovery_aware")
Y_COLS = ["euiq_%03d" % j for j in range(1, 5)]
PRE_UI = ["euiq__%02d" % j for j in range(1, 5)]

def load(z, group, member, cols):
    outer, = [k for k in z.namelist() if k.endswith("_stata.zip") and group in k]
    with ZipFile(io.BytesIO(z.read(outer))) as a:
        tab = pd.read_stata(io.BytesIO(a.read(member+".dta")), columns=cols, convert_categoricals=False)
    tab["recid"] = tab.recid.astype(str).str.strip().str.zfill(6)
    return tab

def prepare(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != "3607617e265ec3eac11436f3f19a25e43e3ecf53ba6de6b98a9dede53cc3a76b":
        raise ValueError("Unrecognized national public-use archive")
    with ZipFile(path) as z:
        base = load(z, "/expbif/", "expbif", ["recid","site","ra_dt","ra_stat","trgt_grp","age"])
        ui = load(z, "UI_and_SSA", "pubedtui", ["recid","reject","ra_dt"]+Y_COLS+PRE_UI).rename(columns={"ra_dt":"ui_ra_dt"})
        survey = load(z, "/expfup1/", "main", ["recid"])
        spells = load(z, "/replacement_files/", "ppd_dat", ["recid","enr","beg"])
    assert base.recid.is_unique and ui.recid.is_unique and survey.recid.is_unique
    cohort = base.merge(ui, validate="1:1", on="recid", how="inner")
    eligible = cohort[Y_COLS].notna().all(axis=1) & cohort.reject.eq(0) & cohort.trgt_grp.eq("2") & ~cohort.site.isin(["JC","OH","MT"])
    c = cohort.loc[eligible].sort_values("recid").reset_index(drop=True)
    assert (c.ra_dt.str.strip() == c.ui_ra_dt.str.strip()).all()
    c["Z"] = c.ra_stat.eq("1").astype(int)
    c["S"] = c.recid.isin(survey.recid).astype(int)
    assignments = c[["recid","ra_dt"]].assign(assign=pd.to_datetime(c.ra_dt.str.strip(), format="%y%m%d"))
    spells = spells.merge(assignments, on="recid", validate="m:1")
    for col in ["beg","enr"]:
        spells[col] = pd.to_datetime(spells[col].astype("Int64").astype(str), format="%y%m%d", errors="coerce")
    cutoff = (spells["assign"].dt.to_period("Q")+1).dt.start_time
    early = (spells["assign"] <= spells.enr) & (spells.enr <= spells.beg) & (spells.beg < cutoff)
    c["D"] = c.recid.isin(spells.loc[early,"recid"]).astype(float)
    assert (len(c),int(c.S.sum()),c.site.nunique()) == (5892,5163,13)
    archive_y = c[Y_COLS].sum(axis=1).to_numpy(float)
    masked_y = np.where(c.S.to_numpy(bool),archive_y,np.nan)
    return c.drop(columns=Y_COLS), masked_y, archive_y

def split(c, seed):
    ranks = c.recid.map(lambda r: hashlib.sha256(f"jtpa-{seed}-{r}".encode()).hexdigest())
    train = np.zeros(len(c),dtype=bool)
    for ix in c.groupby(["site","Z"]).indices.values():
        this = np.array(ix)
        train[this[np.argsort(ranks.iloc[ix].to_numpy())[:len(ix)//2]]] = True
    return train

def fit(c, y, train, tree_seed=None):
    age = pd.to_numeric(c.age, errors="coerce").to_numpy(float)
    numeric = np.column_stack([age,c[PRE_UI].to_numpy(float)])
    dummy = pd.get_dummies(c.site, dtype=float).to_numpy()
    p = np.full(len(c), np.nan)
    m = np.full(len(c), np.nan)
    unclip = np.full(len(c), np.nan)
    for arm in [0,1]:
        tr = train & c.Z.eq(arm).to_numpy()
        te = ~train & c.Z.eq(arm).to_numpy()
        bad = ~np.isfinite(numeric)
        med = np.nan_to_num(np.nanmedian(numeric[tr],axis=0))
        features = np.column_stack([np.where(bad,med,numeric),bad,dummy])
        if tree_seed is not None:
            from sklearn.tree import DecisionTreeClassifier
            tree = DecisionTreeClassifier(max_depth=2,min_samples_leaf=80,random_state=tree_seed)
            tree.fit(features[tr],c.loc[tr,"S"])
            region = tree.apply(features)
            features = np.column_stack([features,region[:,None] == np.unique(region[tr])[None,:]])
        sd = np.std(features[tr],axis=0)
        sd[sd==0] = 1
        x = np.column_stack([np.ones(len(c)),(features-np.mean(features[tr],axis=0))/sd])
        penalty = np.ones(x.shape[1]); penalty[0] = 0
        a, b = x[tr], c.loc[tr,"S"].to_numpy()
        def logloss(beta):
            eta = a @ beta
            return np.sum(np.logaddexp(0,eta)-b*eta)+0.5*np.sum(penalty*beta**2), a.T@(expit(eta)-b)+penalty*beta
        fitted = minimize(logloss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":1000,"ftol":1e-13,"gtol":1e-7})
        if not fitted.success: raise RuntimeError(fitted.message)
        unclip[te] = expit(x[te]@fitted.x)
        p[te] = np.clip(unclip[te],.05,.99)
        obs = tr & np.isfinite(y)
        m[te] = x[te] @ np.linalg.solve(x[obs].T@x[obs]+np.diag(penalty),x[obs].T@y[obs])
    return m,p,unclip

def choose(c, train):
    rows=[]
    for site,g in c.loc[train].groupby("site"):
        arms = [g[g.Z==a] for a in [0,1]]
        e = (len(arms[1])+.5)/(len(g)+1)
        r = [(v.S.sum()+.5)/(len(v)+1) for v in arms]
        d = arms[1].D.mean()-arms[0].D.mean()
        rows.append(dict(site=site,d_train=d,e=e,r0=r[0],r1=r[1],fixed=1.0,
                         sequential=max(0,d)/(1/e+1/(1-e)),
                         MAR_recovery_aware=max(0,d)/(1/(e*r[1])+1/((1-e)*r[0]))))
    return pd.DataFrame(rows).set_index("site")

def estimate(df, values, w):
    """Stratified linear contrast conditional on fitted policy, sites and arm counts."""
    est = 0.; var = 0.
    for (s,z), ix in df.groupby(["site","Z"]).indices.items():
        v = values[ix]; sign = 2*z-1
        est += sign*w[s]*np.mean(v)
        var += w[s]**2*np.var(v,ddof=1)/len(ix)
    return float(est),float(np.sqrt(var))

def analyze(c, masked, benchmark, seed):
    train = split(c,seed)
    directions = choose(c, train)
    m,p,unclip = fit(c,masked,train)
    te = ~train
    df = c.loc[te].reset_index(drop=True)
    m,p,unclip = m[te],p[te],unclip[te]
    s = df.S.to_numpy(bool)
    q = m.copy()
    q[s] += (masked[te][s]-m[s])/p[s]
    assert np.isfinite(q).all()
    mass = df.site.value_counts(normalize=True).sort_index()
    weights = {}
    for rule in RULES:
        w = directions[rule]*mass
        assert w.sum()>0
        weights[rule] = w/w.sum()
        directions[rule+"_eval_mass"] = weights[rule]
    # The only use of the complete endpoint in this analysis follows fitting and selection.
    ref = benchmark[te]
    out,pairs = [],[]
    for rule, w in weights.items():
        rr = {"seed":seed,"rule":rule,"n_eval":len(df),"n_resp":int(s.sum()),"n_train":int(train.sum()),"n_train_resp":int(c.loc[train,"S"].sum())}
        for nm,v in [("offer_itt",q),("full_ui_ref",ref),("own_ref_gap",q-ref),("early_first_stage",df.D.to_numpy())]:
            val,se = estimate(df,v,w)
            rr.update({nm:val,nm+"_se":se,nm+"_lo":val-1.96*se,nm+"_hi":val+1.96*se})
        rr["clip_count"] = int(np.sum(p!=unclip))
        rr["min_p"], rr["max_p"] = p.min(),p.max()
        residual = 0.
        for z in (0,1):
            arm_weights = np.zeros(len(df))
            f = 0.
            for site,ix in df.loc[df.Z==z].groupby("site").groups.items():
                ix = np.asarray(ix)
                arm_weights[ix] = w[site]*s[ix]/(len(ix)*p[ix])
                f += w[site]*np.mean(~s[ix])
                residual += w[site]*(np.mean(s[ix]/p[ix])-1)**2/2
            rr["respondent_ess_"+str(z)] = arm_weights.sum()**2/np.sum(arm_weights**2)
            rr["missing_share_"+str(z)] = f
            rr["missing_mean_shift_to_zero_"+str(z)] = ((-1)**z)*rr["offer_itt"]/f
        rr["rms_response_residual"] = np.sqrt(residual)
        out.append(rr)
    for a,b in [("MAR_recovery_aware","sequential"),("sequential","fixed"),("MAR_recovery_aware","fixed")]:
        diff = weights[a]-weights[b]
        pair = dict(seed=seed,rule=a,comparison=b,mass_total_variation=np.abs(diff).sum()/2)
        for nm,v in [("masked_itt_diff",q),("full_ref_diff",ref),("paired_gap_diff",q-ref)]:
            v,se=estimate(df,v,diff)
            pair.update({nm:v,nm+"_se":se,nm+"_lo":v-1.96*se,nm+"_hi":v+1.96*se})
        pairs.append(pair)
    return out,pairs,directions.reset_index().assign(seed=seed)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--out",default=".")
    args = parser.parse_args()
    c,masked,ref=prepare(args.archive)
    rows,pairs,sites=[],[],[]
    for seed in SEEDS:
        a,b,h=analyze(c,masked,ref,seed)
        rows.extend(a); pairs.extend(b); sites.append(h)
    path=Path(args.out); path.mkdir(parents=True,exist_ok=True)
    for name,frame in [("estimates",pd.DataFrame(rows)),("contrasts",pd.DataFrame(pairs)),("site_weights",pd.concat(sites))]:
        frame.to_csv(path/(name+".csv"), index=False, float_format="%.12g")

if __name__=="__main__": main()
