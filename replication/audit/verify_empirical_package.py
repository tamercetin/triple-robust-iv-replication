#!/usr/bin/env python3
"""Read-only check of submitted empirical records; no simulations are run."""
from pathlib import Path
import csv, gzip, hashlib, io, json, math, zipfile
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'audit'
report={'scope':'Stored-file integrity and selected reaggregation; no simulations rerun and no independent validation of every empirical computation.'}
index=list(csv.DictReader((ROOT/'empirical_archive/Extended_Results_Index.csv').open()))
indexed=[]
for row in index:
 p=ROOT/row['path']; b=p.read_bytes()
 indexed.append({'path':row['path'],'exists':p.is_file(),'bytes_match':len(b)==int(row['bytes']),'sha256_match':hashlib.sha256(b).hexdigest()==row['sha256']})
report['index']={'root':'directory containing empirical_archive/','entries':len(indexed),'checks':indexed,'all_pass':all(r['exists'] and r['bytes_match'] and r['sha256_match'] for r in indexed)}
report['archives']=[]
for name in ['original_replication.zip','growth_experiment.zip','additional_MNAR_figures.zip']:
 p=ROOT/'empirical_archive'/name
 with zipfile.ZipFile(p) as z:
  bad=z.testzip()
  report['archives'].append({'name':name,'members':len(z.infolist()),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'crc_pass':bad is None,'bad_member':bad,'internal_roots':sorted(set(s.split('/')[0] for s in z.namelist()))})
with zipfile.ZipFile(ROOT/'empirical_archive/growth_experiment.zip') as z:
 root='TRIV_Rep_MNAR_Growth_Experiment/'
 summaries=list(csv.DictReader(io.StringIO(z.read(root+'results/summary.csv').decode())))
 data=defaultdict(list)
 files=[n for n in z.namelist() if n.startswith(root+'results/confirmatory/') and n.endswith('.csv.gz')]
 for n in files:
  for row in csv.DictReader(io.StringIO(gzip.decompress(z.read(n)).decode())):
   data[(row['cell_id'],row['method'])].append(row)
 checks=[]; mismatches=[]
 mapping={'cover':'coverage','failed':'failed_frequency','unbounded':'unbounded_frequency','empty':'empty_frequency','whole_line':'whole_line_frequency','reject_08':'rejection_08'}
 for s in summaries:
  key=(s['cell_id'],s['method']); rows=data[key]
  for raw,summary in mapping.items():
   value=sum(float(r[raw]) for r in rows)/len(rows)
   expected=float(s[summary])
   if abs(value-expected)>1e-12:mismatches.append({'cell':key,'field':summary,'recomputed':value,'stored':expected})
  successful=sum(float(r['failed'])==0 for r in rows)
  if successful!=int(s['successful_fits']):mismatches.append({'cell':key,'field':'successful_fits'})
  if len(rows)!=int(s['replications']):mismatches.append({'cell':key,'field':'replications'})
  checks.append({'cell_id':key[0],'method':key[1],'replications':len(rows),'successful_fits':successful,'coverage':sum(float(r['cover']) for r in rows)/len(rows),'failed_frequency':sum(float(r['failed']) for r in rows)/len(rows)})
 report['growth']={'configurations':sorted(set(k[0] for k in data)),'configuration_count':len(set(k[0] for k in data)),'raw_files':len(files),'raw_records':sum(map(len,data.values())),'summary_groups':len(summaries),'comparison_fields':list(mapping.values())+['successful_fits','replications'],'mismatches':mismatches,'checks':checks}
with zipfile.ZipFile(ROOT/'empirical_archive/original_replication.zip') as z:
 root='TRIV_Rep_Unified_Paper/'
 protocol=json.loads(z.read(root+'application/protocol.json'))
 public=list(csv.DictReader(io.StringIO(z.read(root+'application/summary.csv').decode())))
 report['public_data_mapping']={'protocol_path':root+'application/protocol.json','variables':protocol['variables'],'code_path':root+'application/run_criteo.py','code_evidence':{'lines51_58':'Reads f0,...,f11,treatment,exposure; analyzes conversion and visit as separate outcomes.','lines78_107':'Uses column12, unrecoded treatment, in instrument dictionary.','lines111_122':'Uses column13, unrecoded exposure, as D.','audit_lines9_30':'data_audit.py checks treatment/conversion/visit/exposure in {0,1}.'},'binary_encoding':'Retained released 0/1 values.','feature_details':protocol['features'],'summary_group_count':len(public)}
 code=z.read(root+'stage8/code/pooled_recovery.py').decode().splitlines()
 report['pooled_failure_definition']={'source':root+'stage8/code/pooled_recovery.py','lines':{str(i+1):code[i] for i in [105,106,108,111,112,113,114]},'conclusion':'The failure definition includes a recovery slope-to-standard-error strength gate (<4), besides Gram/direction and covariance checks. Numerical failures is too narrow a panel label.'}
report['all_checks_pass']=report['index']['all_pass'] and all(x['crc_pass'] for x in report['archives']) and not report['growth']['mismatches'] and report['growth']['configuration_count']==11
OUT.mkdir(exist_ok=True)
(OUT/'empirical_package_verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k in ['scope','all_checks_pass']}))
print('index',len(indexed),'zip members',[x['members'] for x in report['archives']],'growth',report['growth']['configuration_count'],report['growth']['raw_records'],'public groups',report['public_data_mapping']['summary_group_count'])
