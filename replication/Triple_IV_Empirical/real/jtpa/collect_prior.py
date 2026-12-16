"""Export previous key estimates and split sensitivity, without refitting, from JTPA_Dogrulama.zip."""
import argparse
import csv
import io
from pathlib import Path
from zipfile import ZipFile

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior_archive")
    parser.add_argument("--out",default=".")
    args=parser.parse_args()
    with ZipFile(args.prior_archive) as z:
        for src,dst in [("estimates.csv","prior_core.csv"),("split_estimates.csv","prior_split.csv")]:
            with io.TextIOWrapper(z.open(src),encoding="utf-8") as f:
                reader=csv.DictReader(f); rows=list(reader)
            if src=="estimates.csv":
                rows=[r for r in rows if r["sample"]=="main" and r["group"] in ("women","pooled") and r["model"]=="ridge" and r["seed"]=="416"]
            with (Path(args.out)/dst).open("w",newline="") as f:
                w=csv.DictWriter(f,fieldnames=reader.fieldnames);w.writeheader();w.writerows(rows)
if __name__=="__main__": main()
