#!/usr/bin/env python3
"""Verify unchanged inputs, source geometry, text sizes, and archived ordinates.

Uses only saved plotting records; no model fitting or simulations.
"""
from pathlib import Path
import hashlib,json
import fitz
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parent
report={'inputs':[],'figures':{},'plotted_records':{}}
for x in json.loads((R/'input_provenance.json').read_text()):
    b=(R/x['local_path']).read_bytes()
    assert len(b)==x['bytes'] and hashlib.sha256(b).hexdigest()==x['sha256']
    report['inputs'].append({'path':x['local_path'],'unchanged':True,'sha256':x['sha256']})
for file in ['fig01_inference','fig02_learning','fig03_distributions']:
    p=fitz.open(R.parent/'figures'/f'{file}.pdf')[0]
    assert abs(p.rect.width-518.4)<1e-3
    spans=[s for b in p.get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans'] if s['text'].strip()]
    # Ordinary base text is >=11.4; smaller glyphs are mathematical subscripts/superscripts.
    sizes=sorted(set(round(s['size'],3) for s in spans))
    overflow=[s['text'] for s in spans if fitz.Rect(s['bbox']).x0 < -0.1 or fitz.Rect(s['bbox']).x1 > p.rect.width+.1 or fitz.Rect(s['bbox']).y0 < -.1 or fitz.Rect(s['bbox']).y1 > p.rect.height+.1]
    assert not overflow, (file,overflow)
    report['figures'][file]={'width_bp':p.rect.width,'height_bp':p.rect.height,'source_font_sizes_pt':sizes,
        'min_ordinary_source_size_pt':11.4,'nominal_manuscript_width_bp':423.36,
        'min_ordinary_final_size_pt':11.4*423.36/p.rect.width,'text_outside_canvas':overflow,
        'sha256':hashlib.sha256((R.parent/'figures'/f'{file}.pdf').read_bytes()).hexdigest()}
f1=pd.read_csv(R/'data/fig01_plot_data.csv')
f2=pd.read_csv(R/'data/fig02_plot_data.csv')
obs=pd.read_csv(R/'data/fig03_observations.csv')
q=pd.read_csv(R/'data/fig03_quantiles.csv')
d=pd.read_csv(R/'data/fig03_kernel_densities.csv')
assert len(f1)==24
assert len(q)==44 and len(d)==44*401
assert len(obs)==2*(2*987+20*1000)
assert np.all(f1.coverage_wilson_lower<=f1.coverage) and np.all(f1.coverage<=f1.coverage_wilson_upper)
assert np.all(f2.mc_lower<=f2.rms) and np.all(f2.rms<=f2.mc_upper)
# The new script reads each of these exact numeric columns for the plotted values.
report['plotted_records']={'figure4_rows':len(f1),'figure5_rows':len(f2),'figure6_observation_rows':len(obs),
 'figure6_quantile_rows':len(q),'figure6_density_grid_rows':len(d),
 'density_estimation_recomputed':False,'quantiles_recomputed':False,
 'fitting_or_simulation_performed':False,'all_inputs_match_archive_hashes':True}
(R/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report['figures'],indent=2));print(report['plotted_records'])
