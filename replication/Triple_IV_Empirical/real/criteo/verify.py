"""Verify hashes, paired counts and score identities on a completed audit without full Y."""
from pathlib import Path
import argparse, csv, json, hashlib
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def run(out):
    r=pd.read_csv(out/"results.csv")
    iv=pd.read_csv(out/"intervals.csv")
    paired=pd.read_csv(out/"paired.csv")
    fit=json.loads((out/"fit_freeze.json").read_text())
    assert digest(root/"protocol.md")==fit["protocol_sha256"]=="1d5e8e439dc17693e05fb59e255aadd5f898670bfad961d796ce505a1b782dc2"
    assert digest(root/"analysis.py")==fit["code_sha256"]
    assert digest(out/"training.csv")==fit["training_sha256"]
    for n,h in fit["source_hashes"].items():
        assert digest(root/"frozen"/n)==h
    mf=json.loads((out/"masked_freeze.json").read_text())
    for n,k in [("masked_estimates.csv","masked_estimates_sha256"),("intervals.csv","intervals_sha256"),("fit_freeze.json","fit_freeze_sha256")]:
        assert digest(out/n)==mf[k]
    assert (len(r),len(iv),len(paired))==(24,48,16)
    assert not r.duplicated(["eta","outcome","rule","augmentation"]).any()
    assert set(iv.geometry)=={"interval"} and np.isfinite(iv[["lo","hi"]]).all().all()
    assert np.allclose(iv.hi-iv.lo,iv.width)
    assert np.allclose(r.estimate*r.slope,r.intercept)
    assert np.allclose(r.full_root*r.slope,r.full_intercept)
    assert np.allclose(r.estimate-r.full_root,r.root_error)
    assert np.allclose(r.root_error*r.slope,r.moment_error)
    assert np.allclose(r.exact_mask_moment_se/abs(r.slope),r.exact_mask_root_se)
    assert np.allclose(paired.estimate_difference-paired.full_root_difference,paired.difference_in_root_errors)
    assert np.allclose(paired.error_difference_gaussian95_hi-paired.error_difference_gaussian95_lo,2*1.959963984540054*paired.paired_mask_se)
    assert r.groupby(["eta","outcome","rule"]).full_root.nunique().max()==1
    # First raw mask of previous application; counts are from original label_counts.csv.gz, rep=0 and expected_labels=10000.
    original={(0,"conversion"):(9919,28),(0,"visit"):(9919,471),(.8,"conversion"):(9952,15),(.8,"visit"):(9952,328)}
    for key,d in r.groupby(["eta","outcome"]):
        assert set(zip(d.observed,d.positives))=={original[key]}
    diag={"status":"passed","estimates":len(r),"intervals":len(iv),"pairwise_rows":len(paired),
          "checkpoints":"Training, analysis, protocol, frozen inputs and masked estimates checksums verified",
          "equations":"Root, error, mask SE, interval widths, and paired contrasts checked; augmentation preserves full root",
          "masks":"Both response counts and both outcome positive counts agree with archived replication 0",
          "geometries":{str(k):int(v) for k,v in iv.geometry.value_counts().items()}}
    (out/"checks.json").write_text(json.dumps(diag,indent=2)+"\n")
    print(json.dumps(diag))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=root/"output")
    run(p.parse_args().out)
