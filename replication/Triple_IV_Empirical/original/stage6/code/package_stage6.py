"""Build an atomic, CRC-tested distribution without duplicate restart batches."""
from pathlib import Path
import zipfile,hashlib,json,shutil,datetime
R=Path(__file__).resolve().parents[2];OUT=R.parents[1]/'stage6_deliverables';OUT.mkdir(exist_ok=True)
shutil.copyfile(R/'stage6/Stage6_Report.pdf',R/'TRIV_Rep_Stage6_Empirical_Validation.pdf')
for n in ['TRIV_Rep_Unified_Full_Paper.pdf','TRIV_Rep_Unified_Supplement.pdf','TRIV_Rep_Stage6_Empirical_Validation.pdf']:shutil.copyfile(R/n,OUT/n)
def include(p):
 rel=p.relative_to(R);s=str(rel)
 if any(k in rel.parts for k in ['__pycache__','rendered']):return False
 if p.suffix in ['.aux','.log','.out','.toc','.bbl','.blg','.tmp','.pyc']:return False
 if s in ['manuscript.pdf','supplement.pdf','stage6/audit/legacy_recomputed/replications.csv.gz','stage6/audit/legacy_recomputed/analyze.py','stage6/audit/legacy_recomputed/protocol.json']:return False
 if len(rel.parts)==4 and rel.parts[:2]==('stage6','results') and rel.parts[2] in ['mar','mnar','projection'] and p.name.endswith('.csv.gz'):return False
 if s=='stage6/audit/package_contents.json':return False
 return True
files=sorted(p for p in R.rglob('*') if p.is_file() and include(p));manifest={'edition':'2.1','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_archive_recovery_disclosed':True,'datasets':73500,'method_evaluations':396500,'excluded':'Duplicate confirmatory restart chunks, TeX intermediates, render previews, duplicate raw reconstruction input. Consolidated records and chunk hashes are retained.','files':[dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]}
mp=R/'stage6/audit/package_contents.json';mp.write_text(json.dumps(manifest,indent=2));files.append(mp)
name='TRIV_Rep_Unified_Full_Paper_Package.zip';tmp=OUT/(name+'.tmp')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
 for p in files:z.write(p,'TRIV_Rep_Unified_Paper/'+str(p.relative_to(R)))
with zipfile.ZipFile(tmp) as z:assert z.testzip() is None;assert len(z.namelist())==len(files)
tmp.replace(OUT/name)
receipt={'archive':str(OUT/name),'bytes':(OUT/name).stat().st_size,'entries':len(files),'sha256':hashlib.sha256((OUT/name).read_bytes()).hexdigest(),'CRC_all_entries':'pass','central_directory':'complete','files':[str(OUT/n) for n in ['TRIV_Rep_Stage6_Empirical_Validation.pdf','TRIV_Rep_Unified_Full_Paper.pdf','TRIV_Rep_Unified_Supplement.pdf',name]]};(OUT/'package_validation.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
