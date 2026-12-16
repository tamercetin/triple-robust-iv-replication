#!/usr/bin/env python3
"""Check vector re-export inputs and every plotted estimate against archived CSVs."""
from pathlib import Path
import json,hashlib,subprocess
import pandas as pd
import fitz
HERE=Path(__file__).resolve().parent
prov=json.loads((HERE/'input_provenance.json').read_text())
for name,record in prov.items():
    assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==record['sha256'],name
m=json.loads((HERE/'figure_provenance.json').read_text())
s=pd.read_csv(HERE/'data/nonlinear_summary.csv')
for r in m['figures']['mar_instrument_alignment']['records']:
    method={33:'linear_task',65:'half_task',97:'task_joint'}[r['dimension']]
    g=s[(s.design==r['design'])&(s.labels==r['labels'])&(s.J==16)&(s.M==r['M'])&
        (s.strength==3)&(s.selection==.6)&(s.proxy_reliability==.6)&(s.method==method)]
    assert len(g)==1
    for key in ['mean_alignment','alignment_mcse']:assert float(g.iloc[0][key])==r[key]
s=pd.read_csv(HERE/'data/application_summary.csv')
for r in m['figures']['public_release_conditional_coverage']['records']:
    g=s[(s.M==2000000)&(s.method=='task_soft_nested')&(s.outcome==r['outcome'])&
        (s.eta==r['eta'])&(s.augmentation==r['augmentation'])&(s.expected_labels==r['expected_labels'])]
    assert len(g)==1
    for key in ['gaussian_coverage','gaussian_wilson_low','gaussian_wilson_high']:assert float(g.iloc[0][key])==r[key]
report={}
for name in m['figures']:
    p=HERE.parent.parent/'figures'/(name+'.pdf');d=fitz.open(p);page=d[0]
    spans=[s for b in page.get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans']]
    assert len(d)==1 and not page.get_images()
    assert all(page.rect.contains(fitz.Rect(s['bbox'])) for s in spans)
    assert min(s['size'] for s in spans)>=9.59
    fonts=subprocess.check_output(['pdffonts',str(p)],text=True)
    assert 'Helvetica' not in fonts
    # Both subset embedding and ToUnicode columns must be present for each font.
    assert all('yes yes yes' in line for line in fonts.splitlines()[2:] if line.strip())
    report[name]={'plotted_records_verified':len(m['figures'][name]['records']),
                  'minimum_final_text_points':min(s['size'] for s in spans)*.96,
                  'vector_only':True,'fonts_embedded':True,'text_within_canvas':True,
                  'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(HERE/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
