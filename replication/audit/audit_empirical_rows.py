"""Independent read of archived replications (does not run any estimator).
Usage: python audit_empirical_rows.py PATH/TO/empirical_archive
"""
import sys,json,zipfile
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(sys.argv[1])
orig=zipfile.ZipFile(root/'original_replication.zip')
base='TRIV_Rep_Unified_Paper/'
def read(name,cols=None):
 return pd.read_csv(orig.open(base+name),compression='gzip' if name.endswith('.gz') else None,usecols=cols)
def ck(actual,expected,tol=1e-12):
 assert abs(float(actual)-expected)<tol,(actual,expected)
def sem(a):return a.std(ddof=1)/np.sqrt(a.count())
r={}
raw=read('nonlinear/replications.csv.gz',['cell_id','rep','method','alignment','leakage','reject_false','failure','d','r'])
r['nonlinear']={}
for c,al,le,sd,re in [('N08',.578890,.082671,.000318,.238),('N09',.933649,.026564,.000103,.520),('N20',.346142,.101936,.000308,.042),('N21',.845085,.033557,.000112,.301),('N26',.204455,.126230,None,.002),('N27',.731850,.044938,None,.143)]:
 x=raw[(raw.cell_id==c)&(raw.method=='task_joint')];assert len(x)==x.rep.nunique()==1000 and x.failure.sum()==0
 ck(x.alignment.mean(),al,5.1e-7);ck(x.leakage.mean(),le,5.1e-7);ck(x.reject_false.mean(),re)
 if sd:ck(sem(x.leakage),sd,5.1e-7)
 r['nonlinear'][c]={'alignment':x.alignment.mean(),'normalized_residual':x.leakage.mean(),'residual_mcse':sem(x.leakage),'false_rejection':re,'instrument_dim':int(x.d.iloc[0]),'test_dim':int(x.r.iloc[0])}
for c,me,v in [('N21','hard_smd',.314),('N09','hard_smd',.518),('N21','linear_task',.029),('N21','half_task',.171)]:
 ck(raw.loc[(raw.cell_id==c)&(raw.method==me),'reject_false'].mean(),v)
code=orig.read(base+'nonlinear/experiment.py').decode()
assert 'leakage=np.linalg.norm(popG.T@th)/norm' in code and 'norm=np.sqrt(th@popB@th)' in code
raw=read('mc/replications.csv.gz',['cell_id','rep','method','cover','bounded'])
for c,aa,bb,mcse in [('C05',.872,.953,.0086),('C08',.858,.946,.0090)]:
 x=raw[raw.cell_id==c].pivot(index='rep',columns='method',values='cover')
 ck(x.evaluation_only.mean(),aa);ck(x.joint_training_variance.mean(),bb);ck(sem(x.joint_training_variance-x.evaluation_only),mcse,.000051)
r['gaussian_check']='C05 & C08 matched within replication'
raw=read('stage6/results/mar_replications.csv.gz',['cell_id','rep','method','cover','failed','finite_width','reject_25','reason'])
s=raw[raw.method=='full_system']
ck(s.groupby('cell_id').failed.mean().max(),.650);assert set(s[s.failed==1].reason)=={'label-domain check failed'}
for c in ['G04','G08']:
 x=raw[(raw.cell_id==c)&(raw.method.isin(['full_system','full_covariate']))]
 print('growing',c,x.groupby('method').agg({'cover':'mean','failed':'mean','finite_width':'median','reject_25':'mean'}).to_dict())
raw=read('stage6/results/mnar_replications.csv.gz',['cell_id','rep','method','cover','failed','standardized_population_drift','population_variance','estimated_variance_true','panel','L','J','n','score_drift'])
x=raw[raw.method=='joint'];p=x[x.panel=='primary'].groupby('cell_id').cover.mean()
ck(p.min(),.576);ck(p.max(),.883)
for c,j,s in [('R11',.785,.591),('R12',.820,.939)]:
 ck(x[x.cell_id==c].cover.mean(),j);ck(raw[(raw.cell_id==c)&(raw.method=='sequential')].cover.mean(),s)
x=x[x.cell_id=='R21'];assert (len(x),x.cover.sum(),x.failed.sum(),x[x.failed==0].cover.sum())==(1000,969,872,97)
x=raw[(raw.method=='joint')&(raw.cell_id=='R12')&(raw.failed==0)]
r['R12_joint_conditional']={'RMS_bias':np.sqrt(np.mean(x.standardized_population_drift**2)),'variance_ratio_mean':np.mean(x.estimated_variance_true/x.population_variance)}
ck(r['R12_joint_conditional']['RMS_bias'],1.04,.005);ck(r['R12_joint_conditional']['variance_ratio_mean'],1.0007,.00005)
ck(((x.L-.4*x.J-x.score_drift)**2 <= 1.959963984540054**2*x.estimated_variance_true/x.n).mean(),.946)
r['R21_joint']={'all':1000,'cover':969,'fail':872,'successful_cover':97,'successful':128}
raw=read('stage7/results/rich_replications.csv.gz',['cell_id','rep','method','cover'])
x=raw[raw.cell_id=='R12'].groupby('method').cover.mean()
ck(x.repaired_full,.955);ck(x.repaired_omit_training,.451)
raw=read('stage8/results/rich_replications.csv.gz',['cell_id','rep','method','cover','failed','finite_width','model'])
for c in ['R09','R12','R25']:
 x=raw[raw.cell_id==c]
 if c=='R09':q=x[x.method=='pooled_selected'];ck(q.cover.mean(),.616);ck(q.failed.sum(),0)
 if c=='R25':
  q=x[x.method=='pooled_selected'];ck(q.failed.mean(),.982)
  # Shared dictionary choice before the regular-inference check; the
  # finite-bias implementation records the choice even when that check fails.
  assert len(x[(x.method=='selected_finite')&(x.model=='V')])==500
 if c=='R12':
  q=x[x.method=='pooled_selected'];ck(q.cover.mean(),.954)
  q=x[x.method=='saturated'];ck(q.cover.mean(),.934)
  q=x.pivot(index='rep',columns='method',values='finite_width')
  v=(q.saturated-q.pooled_selected).dropna();assert len(v)==494
  ck(v.mean(),.1843,.00005);ck(sem(v),.00079,.000005)
  r['R12_pooled_width_difference']={'matched_finite_pairs':len(v),'mean':v.mean(),'mcse':sem(v)}
p=json.loads(orig.read(base+'stage8/audit/postconfirmation_population_drift.json'))
x=next(row for row in p['rows'] if row['cell_id']=='R09' and row['model']=='constant');ck(x['L']/x['J'],.9242,.00005)
raw=read('application/replications.csv.gz',['M','method','outcome','augmentation','eta','expected_labels','rep','positives','bernstein_cover','gaussian_cover'])
keys=['M','method','outcome','augmentation','eta','expected_labels'];agg=raw.groupby(keys)
assert len(agg)==192 and len(raw)==192000 and (agg.rep.nunique()==1000).all()
assert (raw.bernstein_cover==1).all()
g=agg.gaussian_cover.mean()
ck(g.min(),.555);ck(g.max(),.964)
x=raw[(raw.M==2000000)&(raw.method=='task_soft_nested')&(raw.augmentation=='learned')&(raw.outcome=='conversion')]
p=x.groupby(['eta','expected_labels']).agg(g=('gaussian_cover','mean'),positives=('positives','mean'),zero=('positives',lambda v:np.mean(v==0)))
for i,vals in enumerate([(.061,2.740,.842,.944),(.179,1.654,.840,.918)]):
 zero,pos,m,l=vals;ee=p.index.levels[0][i]
 ck(p.loc[(ee,1000),'zero'],zero);ck(p.loc[(ee,1000),'positives'],pos);ck(p.loc[(ee,10000),'g'],m);ck(p.loc[(ee,100000),'g'],l)
r['public_release']={'rows':len(raw),'cells':len(agg),'coverage_range':[g.min(),g.max()],'source_census_rows':json.loads(orig.read(base+'application/data_audit_results.json'))['rows']}
assert r['public_release']['source_census_rows']==13979592
growth=zipfile.ZipFile(root/'growth_experiment.zip')
d=pd.read_csv(growth.open('TRIV_Rep_MNAR_Growth_Experiment/results/summary.csv'))
for c,vals in [('B0',(.758,.911)),('B5',(.947,.947)),('R2',(.941,.955)),('R5',(.960,.962))]:
 x=d[d.cell_id==c].set_index('method')
 ck(x.loc['joint','coverage'],vals[0]);ck(x.loc['sequential','coverage'],vals[1])
 assert int(x.replications.iloc[0])==1000
 r[c]={key:float(x.loc['joint',key]) for key in ['nE','nW','coverage','median_diameter_unconditional','standardized_population_bias_rms']}
print(json.dumps(r,indent=2))
