"""Final source/reference/PDF checks; visual audit is separately identified."""
from pathlib import Path
import re,json,fitz,hashlib
R=Path(__file__).resolve().parents[2]
def expand(p):
 s=p.read_text();return re.sub(r'\\input\{([^}]+)\}',lambda m:expand(R/(m[1]+'.tex')),s)
texts={k:expand(R/(k+'.tex')) for k in ['manuscript','supplement']};labels={k:set(re.findall(r'\\label\{([^}]+)\}',v)) for k,v in texts.items()};b=(R/'references.bib').read_text();bibkeys=set(re.findall(r'(?m)^@\w+\{([^,]+),',b));allrefs=[]
for doc,s in texts.items():
 labs=re.findall(r'\\label\{([^}]+)\}',s);assert len(labs)==len(set(labs)),doc
 for ref in re.findall(r'\\(?:ref|eqref|pageref)\{([^}]+)\}',s):
  target='supplement' if ref.startswith('s-') else 'manuscript' if ref.startswith('m-') else doc;key=ref[2:] if ref.startswith(('s-','m-')) else ref;assert key in labels[target],(doc,ref);allrefs.append(ref)
 for group in re.findall(r'\\cite\w*(?:\[[^]]*\])*\{([^}]+)\}',s):
  for key in group.split(','):assert key in bibkeys,(doc,key)
 log=(R/(doc+'.log')).read_text();assert not re.search(r'(undefined references|Citation .* undefined|Reference .* undefined|Overfull \\hbox)',log),doc
pages={};outside=[]
for name in ['manuscript','supplement','stage6/Stage6_Report']:
 d=fitz.open(R/(name+'.pdf'));pages[name]=len(d)
 for i,p in enumerate(d):
  assert '??' not in p.get_text(),(name,i,'unresolved printed reference')
  for block in p.get_text('dict')['blocks']:
   if block.get('type')!=0:continue
   x0,y0,x1,y1=block['bbox']
   if x0<-.5 or y0<-.5 or x1>p.rect.width+.5 or y1>p.rect.height+.5:outside.append((name,i+1,block['bbox']))
assert not outside,outside
proof=json.loads((R/'stage6/audit/preservation.json').read_text());assert proof['proof_count']==119 and proof['numbered_statements']==125
counts={f:json.loads((R/f'stage6/results/{f}_integrity.json').read_text()) for f in ['mar','mnar','projection']};assert sum(x['datasets'] for x in counts.values())==73500 and sum(x['method_evaluations'] for x in counts.values())==396500
out=dict(edition='2.1',status='pass',pages=pages,source_references_checked=len(allrefs),all_citations_resolved=True,no_overfull_boxes=True,no_unresolved_printed_references=True,all_text_within_page_canvas=True,statements_retained=125,proofs_retained=119,confirmatory_method_evaluations=396500,visual_audit={'inspected':['main 42','main 44','supplement 120','supplement 131','report 1'],'result':'readable equations, figures and tables; no observed overlap or clipping','scope':'selected new pages, combined with all-page programmatic checks'})
(R/'stage6/audit/document_verification.json').write_text(json.dumps(out,indent=2));(R/'document_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
