"""Verify prior theorem bytes, new result labels, citations, and PDF layout."""
from pathlib import Path
import re,json,hashlib,csv
import fitz
R=Path(__file__).resolve().parents[2]
ENV=re.compile(r'\\begin\{(theorem|lemma|proposition|corollary|proof)\}(.*?)\\end\{\1\}',re.S)
def plain(s):return re.sub(r'\s+','',s)
def expanded(p):
    s=p.read_text();return re.sub(r'\\input\{([^}]+)\}',lambda m:expanded(R/(m[1]+'.tex')),s)
def main():
    old=json.loads((R/'stage8/audit/pre_stage8_proof_registry.json').read_text());oldmap={r['label']:r for r in old}
    results=[];proof_count=0;alltext={}
    for doc in ['manuscript','supplement']:
        ss=expanded(R/(doc+'.tex'));alltext[doc]=ss
        aux=dict((m[1],dict(number=m[2],page=m[3])) for m in re.finditer(r'\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{([^}]*)\}',(R/(doc+'.aux')).read_text()))
        for m in ENV.finditer(ss):
            if m[1]=='proof':proof_count+=1;continue
            lab=re.search(r'\\label\{([^}]+)\}',m[2]);assert lab and lab[1] in aux
            sha=hashlib.sha256(plain(m[2]).encode()).hexdigest()
            if lab[1] in oldmap:assert sha==oldmap[lab[1]]['sha256'],lab[1]
            title=re.match(r'\[([^]]+)\]',m[2])
            rr={**oldmap.get(lab[1],{}),'document':doc,'label':lab[1],'environment':m[1],**aux[lab[1]],'sha256':sha}
            if lab[1] not in oldmap:rr.update(origin='Stage 8',source=('stage8/postconfirmation_analysis.tex' if lab[1]=='mn8-prop:prediction' else 'stage8/theory.tex'),source_label=lab[1],title=title[1] if title else '',proof_label='following proof')
            results.append(rr)
    assert len(results)==142 and proof_count==136,(len(results),proof_count)
    assert set(oldmap).issubset({r['label'] for r in results})
    retained=[];omitted=[]
    for item in json.loads((R/'stage8/audit/preservation_baseline.json').read_text()):
        p=R/item['path']
        if not p.exists() and (('/results/' in item['path'] and p.name.endswith('.csv.gz') and p.parent.name in ['mar','mnar','projection','rich']) or '/rendered/' in item['path']):omitted.append(item['path']);continue
        assert p.exists(),str(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],str(p)
        retained.append(item['path'])
    freeze=json.loads((R/'stage8/protocols/implementation_freeze.json').read_text())
    for name,h in freeze['hashes'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
    pdfs={};refs=0
    for doc in ['manuscript','supplement']:
        log=(R/(doc+'.log')).read_text()
        assert 'undefined references' not in log and 'Citation `' not in log
        assert 'Overfull' not in log,doc+' overfull box'
        assert 'multiply defined' not in log
        allaux=(R/(doc+'.aux')).read_text();other='supplement' if doc=='manuscript' else 'manuscript';prefix='s-' if doc=='manuscript' else 'm-'
        labels=set(re.findall(r'\\newlabel\{([^}]+)\}',allaux));labels.update(prefix+x for x in re.findall(r'\\newlabel\{([^}]+)\}',(R/(other+'.aux')).read_text()))
        for lab in re.findall(r'\\(?:eqref|ref|pageref)\{([^}]+)\}',alltext[doc]):assert lab in labels,(doc,lab);refs+=1
        d=fitz.open(R/(doc+'.pdf'));assert len(d)>=(50 if doc=='manuscript' else 150);text='\n'.join(p.get_text() for p in d)
        assert '??' not in text
        outside=[]
        for i,p in enumerate(d):
            for block in p.get_text('dict')['blocks']:
                if block['type']!=0:continue
                for line in block['lines']:
                    for sp in line['spans']:
                        x0,y0,x1,y1=sp['bbox']
                        if x0<10 or x1>p.rect.width-10 or y0<0 or y1>p.rect.height:outside.append((i+1,sp['text']))
        assert not outside,(doc,outside[:10])
        pdfs[doc]=dict(pages=len(d),resolved_references=True,no_overfull_boxes=True,no_text_outside_page=True)
    (R/'proof_registry.json').write_text(json.dumps(results,indent=2))
    fields=list(dict.fromkeys(k for r in results for k in r))
    with (R/'result_crosswalk.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(results)
    report=dict(status='pass',numbered_statements=len(results),full_proofs=proof_count,prior_statement_hashes_preserved=len(old),new_statements=8,stage6_and_stage7_files_unchanged=len(retained),omitted_duplicate_checkpoints=len(omitted),stage8_frozen_hashes_unchanged=True,reference_checks=refs,pdfs=pdfs,scope='Source, numerical, and rendering audit; not a formal theorem prover.')
    (R/'stage8/audit/integration_verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
