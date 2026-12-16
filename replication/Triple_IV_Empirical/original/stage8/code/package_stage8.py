"""Atomic, CRC-checked, manifest-complete Stage 8 edition."""
from pathlib import Path
import zipfile,hashlib,json,shutil,datetime,fitz
R=Path(__file__).resolve().parents[2];OUT=R.parents[1]/'stage8_deliverables';OUT.mkdir(exist_ok=True)
shutil.copyfile(R/'stage8/Stage8_Report.pdf',R/'TRIV_Rep_Stage8_Pooled_Recovery_and_Projection.pdf')
names=['TRIV_Rep_Stage8_Pooled_Recovery_and_Projection.pdf','TRIV_Rep_Unified_Full_Paper.pdf','TRIV_Rep_Unified_Supplement.pdf']
for name,pages in zip(names,[2,57,162]):
    assert len(fitz.open(R/name))==pages;shutil.copyfile(R/name,OUT/name)
def include(p):
    rel=p.relative_to(R);s=str(rel)
    if any(k in rel.parts for k in ['__pycache__','rendered']):return False
    if p.suffix in ['.aux','.log','.out','.toc','.bbl','.blg','.tmp','.pyc']:return False
    if s in ['manuscript.pdf','supplement.pdf','stage8/audit/package_contents.json']:return False
    if len(rel.parts)==4 and rel.parts[0] in ['stage6','stage7','stage8'] and rel.parts[1]=='results' and rel.parts[2] in ['mar','mnar','projection','rich'] and p.name.endswith('.csv.gz'):return False
    return True
files=sorted(p for p in R.rglob('*') if p.is_file() and include(p))
manifest=dict(edition='2.3',generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),new_datasets=15500,new_method_evaluations=64500,diagnostic_datasets_excluded=114,prior_evidence_retained=True,excluded='Duplicate restart chunks, rendered previews, TeX intermediates and duplicate compiled PDFs. Consolidated records, frozen source, stage history, checkpoint hashes and audits are retained.',files=[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])
mp=R/'stage8/audit/package_contents.json';mp.write_text(json.dumps(manifest,indent=2));files.append(mp)
name='TRIV_Rep_Unified_Full_Paper_Package.zip';tmp=OUT/(name+'.tmp')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for p in files:z.write(p,'TRIV_Rep_Unified_Paper/'+str(p.relative_to(R)))
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None;assert len(z.namelist())==len(files)
    for rr in manifest['files']:assert hashlib.sha256(z.read('TRIV_Rep_Unified_Paper/'+rr['path'])).hexdigest()==rr['sha256'],rr['path']
tmp.replace(OUT/name)
receipt=dict(archive=str(OUT/name),bytes=(OUT/name).stat().st_size,entries=len(files),sha256=hashlib.sha256((OUT/name).read_bytes()).hexdigest(),CRC_all_entries='pass',per_file_manifest_hashes='pass',central_directory='complete',files=[str(OUT/n) for n in names+[name]])
(OUT/'package_validation.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
