"""Create a complete CRC-tested edition with prior evidence preserved."""
from pathlib import Path
import zipfile,hashlib,json,shutil,datetime
R=Path(__file__).resolve().parents[2];OUT=R.parents[1]/'stage7_deliverables';OUT.mkdir(exist_ok=True)
shutil.copyfile(R/'stage7/Stage7_Report.pdf',R/'TRIV_Rep_Stage7_Repair_and_Validation.pdf')
names=['TRIV_Rep_Stage7_Repair_and_Validation.pdf','TRIV_Rep_Unified_Full_Paper.pdf','TRIV_Rep_Unified_Supplement.pdf']
for n in names:shutil.copyfile(R/n,OUT/n)
def include(p):
    rel=p.relative_to(R);s=str(rel)
    if any(k in rel.parts for k in ['__pycache__','rendered']):return False
    if p.suffix in ['.aux','.log','.out','.toc','.bbl','.blg','.tmp','.pyc']:return False
    if s in ['manuscript.pdf','supplement.pdf','stage7/audit/package_contents.json']:return False
    if len(rel.parts)==4 and rel.parts[0] in ['stage6','stage7'] and rel.parts[1]=='results' and rel.parts[2] in ['mar','mnar','projection','rich'] and p.name.endswith('.csv.gz'):return False
    return True
files=sorted(p for p in R.rglob('*') if p.is_file() and include(p))
manifest={'edition':'2.2','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'new_datasets':27000,'new_method_evaluations':133000,'feasibility_replay_new_independent_datasets':0,'prior_evidence_retained':True,'excluded':'Duplicate restart chunks, render previews, TeX intermediates, and duplicate compiled main/supplement PDFs. Consolidated records, frozen source, stage history, checkpoint hashes and audit reports are retained.','files':[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]}
mp=R/'stage7/audit/package_contents.json';mp.write_text(json.dumps(manifest,indent=2));files.append(mp)
name='TRIV_Rep_Unified_Full_Paper_Package.zip';tmp=OUT/(name+'.tmp')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for p in files:z.write(p,'TRIV_Rep_Unified_Paper/'+str(p.relative_to(R)))
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None;assert len(z.namelist())==len(files)
tmp.replace(OUT/name)
receipt={'archive':str(OUT/name),'bytes':(OUT/name).stat().st_size,'entries':len(files),'sha256':hashlib.sha256((OUT/name).read_bytes()).hexdigest(),'CRC_all_entries':'pass','central_directory':'complete','files':[str(OUT/n) for n in names+[name]]}
(OUT/'package_validation.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
