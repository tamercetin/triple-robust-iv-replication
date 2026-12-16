"""Verify published numbers against stored evidence. No fitting, sampling or private data."""
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent

def rows(name):
    path = root / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, 'rt', newline='') as f:
        yield from csv.DictReader(f)

def eq(value, target, digits):
    assert round(float(value), digits) == target, (value, target, digits)

def pick(data, **criteria):
    out = [r for r in data if all(r[k] == v for k, v in criteria.items())]
    assert len(out) == 1, criteria
    return out[0]

def sums(name):
    return hashlib.sha256((root / name).read_bytes()).hexdigest()

for row in rows('SOURCE_MEMBERS.csv'):
    expected_hash = row.get('delivered_sha256') or row['sha256']
    assert sums(row['bundle_path']) == expected_hash, row['bundle_path']
for stage in (7,8,9):
    freeze = json.loads((root / f'original/stage{stage}/protocols/implementation_freeze.json').read_text())
    for path,h in freeze['hashes'].items():
        assert sums('original/'+path) == h
print('Source-member hashes and three original implementation freezes verified.')

mar = defaultdict(dict)
for r in rows('original/nonlinear/replications.csv.gz'):
    if r['cell_id'] in ('N09','N21') and r['method'] in ('task_ipw','task_joint'):
        key=(r['cell_id'],r['method'])
        assert r['rep'] not in mar[key]
        mar[key][r['rep']]=r
for cell, expected in [('N09',(120,520)),('N21',(81,301))]:
    p,a = (mar[cell,m] for m in ('task_ipw','task_joint'))
    assert len(p)==1000 and p.keys()==a.keys()
    assert tuple(sum(int(t['reject_false']) for t in d.values()) for d in (p,a))==expected
    for rep in p:
        for k in ('labels_q','labels_bridge','labels_evaluation','alignment','regularization'):
            assert p[rep][k]==a[rep][k]
print('MAR rejection counts: proxy 81/1000 to 301/1000; conditional IV 120/1000 to 520/1000.')

aff = defaultdict(dict)
for r in rows('original/stage7/results/rich_replications.csv.gz'):
    if r['cell_id'] in ('R08','R10','R12') and r['method'] in ('repaired_full','repaired_omit_training'):
        aff[r['cell_id'],r['method']][r['rep']]=r
for cell, counts in [('R08',(439,956)),('R10',(477,961)),('R12',(451,955))]:
    p,a=(aff[cell,m] for m in ('repaired_omit_training','repaired_full'))
    assert len(p)==1000 and p.keys()==a.keys()
    assert tuple(sum(int(r['cover']) for r in d.values()) for d in (p,a))==counts
    assert all(p[i][k]==a[i][k] for i in p for k in ('L','J','failed'))
print('Affine coverage: same archived intercept and slope in each pair, denominator 1000 per cell.')

align=list(rows('alignment/replications.csv.gz'))
assert len(align)==4000 and len({(r['rep'],r['case'],r['method']) for r in align})==4000
loss=[]
for method, target in [('sequential',11.912),('joint',8.327)]:
    g=[r for r in align if r['case']=='mixed' and r['method']==method]
    ok=[r for r in g if r['failed']=='0']
    eq(mean(float(r['std_drift']) for r in ok),target,3)
    assert (len(ok),sum(int(r['cover']) for r in ok),sum(int(r['cover']) for r in g))==(997,0,3)
    assert all(r['whole_line']=='1' and r['cover']=='1' for r in g if r['failed']=='1')
    loss.append({r['rep'] for r in g if r['failed']=='1'})
assert loss[0]==loss[1]
print('Mixed alignment: 11.912 to 8.327; both 0/997 successful, 3/1000 overall, same three full-line returns.')
pool=[r for r in rows('original/stage8/results/rich_replications.csv.gz') if r['method']=='selected_finite']
assert len({(r['cell_id'],r['rep']) for r in pool})==len(pool)==14000
assert all(json.loads(r['set_json'])==[[-1.5,1.5]] for r in pool) and sum(int(r['failed']) for r in pool)==1
audit=pick(rows('original/stage9/results/rich_summary.csv'),cell_id='R09',method='audit_target_adaptive')
eq(audit['coverage'],.964,3); eq(audit['new_labels'],3838,0)
print('Bias allowance: 13,999 full intervals plus one full-interval fallback. R09: 96.4%, mean 3838 new measurements.')

cr=list(rows('real/criteo/output/results.csv'))
iv=list(rows('real/criteo/output/intervals.csv'))
contrast=list(rows('real/criteo/output/paired.csv'))
post=list(rows('recalculation/criteo_factorial.csv'))
rules=('fixed','sequential','recovery_aware')
expected=[
    ('0.8','visit',(.20855,.22078,.20780),(.0515,-.0563,.1593),9952,328),
    ('0.8','conversion',(.05081,.05443,.05076),(-.0474,-.1419,.0471),9952,15),
    ('0','visit',(.14046,.13793,.13638),(.0029,-.0341,.0398),9919,471),
    ('0','conversion',(.03410,.03495,.04488),(.0011,-.0270,.0291),9919,28)]
for eta,y,values,diff,observed,positive in expected:
    key=dict(eta=eta,outcome=y,augmentation='aipw')
    for method,val in zip(rules,values):
        r=pick(cr,rule=method,**key);eq(r['exact_mask_root_se'],val,5)
        assert (int(r['observed']),int(r['positives']))==(observed,positive)
    r=pick(contrast,comparison='recovery_aware_minus_sequential',**key)
    for col,v in zip(('difference_in_root_errors','error_difference_gaussian95_lo','error_difference_gaussian95_hi'),diff):
        eq(r[col],v,4)
    summary=next(r for r in post if float(r['eta'])==float(eta) and r['outcome']==y)
    for m in rules: assert abs(float(summary['SE_'+m+'_aipw'])-float(pick(cr,rule=m,**key)['exact_mask_root_se']))<1e-13
key=dict(eta='0.8',outcome='visit',augmentation='aipw')
for rule, stage,err,gauss,bern in zip(rules,[.01285,.01660,.01229],[.000288,.001293,.000324],[.879,.937,.872],[5.235,5.073,5.313]):
    r=pick(cr,rule=rule,**key)
    eq(r['slope'],stage,5);eq(abs(float(r['moment_error'])),err,6)
    for proc,w in [('gaussian95',gauss),('bernstein95',bern)]:
        eq(pick(iv,rule=rule,procedure=proc,**key)['width'],w,3)
b=[float(pick(iv,rule=m,procedure='bernstein95',**key)['width']) for m in rules]
eq(100*(b[2]/b[1]-1),4.7,1)
r=pick(post,eta='0.8',outcome='visit')
eq(r['selection_vs_sequential_at_AIPW_percent'],-5.9,1);eq(r['selection_vs_fixed_at_AIPW_percent'],-.36,2)
eq(pick(post,eta='0.0',outcome='conversion')['selection_vs_sequential_at_AIPW_percent'],28.4,1)
print('Criteo: both table panels, mask counts, all four paired intervals and reported changes verified.')

prior=list(rows('real/jtpa/prior_core.csv'))
for group,targets in [('women',(265.35,355.18,209.35)),('pooled',(122.42,123.10,116.50))]:
    for m,t in zip(('full','complete','AIPW'),targets):
        eq(pick(prior,group=group,method=m)['estimate'],t,2)
split=[float(r['estimate']) for r in rows('real/jtpa/prior_split.csv') if r['group']=='women' and r['method']=='AIPW']
assert len(split)==12
eq(min(split),139,0);eq(max(split),314,0)
h=list(rows('real/jtpa/estimates.csv'))
for m,a,f in zip(('fixed','sequential','MAR_recovery_aware'),(406.15,398.55,390.91),(356.89,340.90,331.29)):
    r=pick(h,seed='416',rule=m);eq(r['offer_itt'],a,2);eq(r['full_ui_ref'],f,2)
c=list(rows('real/common_target/results.csv'))
assert len(c)==9
for seed in ('416','510','521'):
    fixed=pick(h,seed=seed,rule='fixed')
    for method in ('fixed','sequential','MAR_recovery_aware'):
        r=pick(c,seed=seed,rule=method)
        assert int(r['zero_mass_sites'])==0
        for col in ('offer_itt','offer_itt_se','full_ui_ref','own_ref_gap','own_ref_gap_se'):
            assert abs(float(r[col])-float(fixed[col]))<1e-8
        if seed=='416':
            assert (int(r['n_eval']),int(r['n_visible']))==(2952,2599)
            for col,t in [('own_ref_gap',49.26),('own_ref_gap_lo',-67.74),('own_ref_gap_hi',166.27)]:eq(r[col],t,2)
print('JTPA: earlier cohort, fold sensitivity, primary held-out estimates and common target checked in three splits.')
