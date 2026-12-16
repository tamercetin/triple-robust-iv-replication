"""python audit.py /path/to/Triple_IV_ReStat_Arac_Secimi.zip ; no microdata required."""
import csv
import io
import sys
from pathlib import Path
from zipfile import ZipFile

def table(z, name):
    return list(csv.DictReader(io.StringIO(z.read(name).decode())))

def save(name, rows):
    with Path(__file__).with_name(name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

with ZipFile(sys.argv[1]) as z:
    data = table(z,'criteo/output/results.csv')
    historical = table(z,'criteo/historical/paired_augmentation.csv')
assert len(data)==24 and len(historical)==96
out=[]
for eta in (0.,.8):
    for outcome in ('visit','conversion'):
        group = {(r['rule'],r['augmentation']):r for r in data if float(r['eta'])==eta and r['outcome']==outcome}
        assert len(group)==6 and len({r['observed'] for r in group.values()})==1
        se = {k:float(r['exact_mask_root_se']) for k,r in group.items()}
        for rule in ('fixed','sequential','recovery_aware'):
            assert group[rule,'aipw']['full_root']==group[rule,'ipw']['full_root']
        def change(after,before):
            return 100*(se[after]/se[before]-1)
        out.append(dict(eta=eta,outcome=outcome,**{'SE_'+k[0]+'_'+k[1]:s for k,s in se.items()},
            augmentation_on_sequential_percent=change(('sequential','aipw'),('sequential','ipw')),
            selection_vs_sequential_at_AIPW_percent=change(('recovery_aware','aipw'),('sequential','aipw')),
            selection_vs_fixed_at_AIPW_percent=change(('recovery_aware','aipw'),('fixed','aipw')),
            both_vs_sequential_IPW_percent=change(('recovery_aware','aipw'),('sequential','ipw'))))
save('criteo_factorial.csv',out)
out=[]
for y in ('visit','conversion'):
    g=[r for r in historical if r['outcome']==y]
    changes=[float(r['gaussian_coverage_difference']) for r in g]
    out.append(dict(outcome=y,matched_configurations=len(g),
        narrower_learned_q_among_paired_finite=sum(float(r['gaussian_finite_pair_width_ratio'])<1 for r in g),
        min_change_coverage_pp=100*min(changes),max_change_coverage_pp=100*max(changes)))
save('historical_same_instrument.csv',out)
