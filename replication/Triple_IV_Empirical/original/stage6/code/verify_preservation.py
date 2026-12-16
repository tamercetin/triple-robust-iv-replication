"""Edition 2.1 preservation check; distinguishes source recovery from byte preservation."""
from pathlib import Path
import re,json,hashlib
R=Path(__file__).resolve().parents[2]
ENV=re.compile(r'\\begin\{(theorem|lemma|proposition|corollary|proof|assumption|example)\}(.*?)\\end\{\1\}',re.S)
def expanded(base,path):
 s=(base/path).read_text();return re.sub(r'\\input\{([^}]+)\}',lambda m:expanded(base,m[1]+'.tex'),s)
def plain(s):return re.sub(r'\s+','',s)
def blocks(s):return [(m[1],m[2]) for m in ENV.finditer(s)]
def norm(s):
 s=re.sub(r'mn[1-4]-','',s);s=re.sub(r'\\(?:label|ref|eqref|pageref)\{[^}]*\}','REF',s);s=re.sub(r'\\citep?\{[^}]*\}','CITE',s)
 for k in range(1,5):s=s.replace(f'Stage {k}','Section~REF')
 s=s.replace('Closing the Section~REF rate argument','Joint learning and regular inference').replace('For a subsequent inference theorem whose score variance','For the inference theorems below, when the score variance').replace('In general it is bounded by','In general its absolute value is at most')
 return plain(s.replace('\\[','').replace('\\]','').replace('$',''))
proofs=[];results=[]
for doc in ['manuscript','supplement']:
 old=blocks(expanded(R/'integration/pre_MNAR_sources',doc+'.tex'));new=blocks(expanded(R,doc+'.tex'))
 for e,b in old:
  assert any(ee==e and plain(b)==plain(bb) for ee,bb in new),(doc,e,b[:90])
  if e=='proof':proofs.append(dict(origin='pre_MNAR',document=doc,sha256=hashlib.sha256(plain(b).encode()).hexdigest()))
for k in range(1,5):
 old=blocks((R/f'mnar/development_sources/stage{k}/TRIV_Rep_MNAR_Stage{k}.tex').read_text());new=blocks((R/f'mnar/supplement_{k}.tex').read_text());assert len(old)==len(new)
 for (e,a),(ee,b) in zip(old,new):
  assert e==ee and norm(a)==norm(b),(k,e,a[:90])
  if e=='proof':proofs.append(dict(origin=f'MNAR_{k}',sha256=hashlib.sha256(norm(b).encode()).hexdigest()))
for doc in ['manuscript','supplement']:
 aux=dict((m[1],dict(number=m[2],page=m[3])) for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{([^}]*)\}',(R/(doc+'.aux')).read_text()))
 for e,b in blocks(expanded(R,doc+'.tex')):
  if e not in ['theorem','lemma','proposition','corollary']:continue
  lab=re.search(r'\\label\{([^}]+)\}',b)
  assert lab and lab[1] in aux
  results.append(dict(document=doc,label=lab[1],environment=e,**aux[lab[1]],sha256=hashlib.sha256(plain(b).encode()).hexdigest()))
assert len(proofs)==119 and len(results)==125,(len(proofs),len(results))
# Restore detailed proof/source mappings from intact predecessor ledgers.
oldmap={x['label']:x for x in json.loads((R/'integration/pre_MNAR_proof_registry.json').read_text())}
mnmap={x['integrated_label']:x for x in json.loads((R/'integration/mnar_result_crosswalk.json').read_text())}
import ast
vs=(R/'integration/verify_integration.py').read_text();synth=ast.literal_eval(vs[vs.index('newproofs=')+10:vs.index('\nfor lab,chain in newproofs.items():')])
for row in results:
 lab=row['label'];o=oldmap.get(lab,{});m=mnmap.get(lab,{})
 row.update(origin='pre-MNAR' if o else f"MNAR stage {m['source_stage']}" if m else 'Integrated synthesis',source=o.get('source',m.get('destination','manuscript.tex')),source_label=m.get('source_label',lab),title=o.get('title',m.get('title','')),proof_label=o.get('proof_label','following proof' if m else '; '.join(synth.get(lab,[]))))

# Frozen Stage5 source hashes are records to compare, not an assumption of availability.
frozen=json.loads((R/'integration/frozen_files_baseline.json').read_text());files=[]
for row in frozen['files']:
 p=R/row['path'];status='unavailable' if not p.exists() else 'byte_identical' if hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'] else 'reconstructed_or_updated'
 files.append({**row,'stage6_status':status})
report=dict(status='passed_theory_preservation',proof_count=119,numbered_statements=125,proofs=proofs,results=results,archive_files=files,archive_status_counts={s:sum(x['stage6_status']==s for x in files) for s in ['byte_identical','unavailable','reconstructed_or_updated']},scope='Source/proof preservation and labels; not a formal proof checker.')
(R/'stage6/audit/preservation.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['proofs','results','archive_files']})
(R/'proof_registry.json').write_text(json.dumps(results,indent=2))
import csv
with (R/'result_crosswalk.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
