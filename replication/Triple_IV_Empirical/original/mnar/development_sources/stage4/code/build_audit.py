"""Build Stage 4 provenance and proof register in the original workspace."""
from pathlib import Path
import csv
import hashlib
import json
import platform
import re
import numpy
import scipy
import fitz

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
AUDIT = ROOT / 'audit'
AUDIT.mkdir(exist_ok=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (AUDIT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


sources = [
    ('Original paper: writing-style reference', 'upload/Triple_Robust_Instrumental_Variable_Estimation(2).pdf'),
    ('Stage 1: identification and sensitivity', 'mnar_extension_20261006/package/TRIV_Rep_MNAR_Stage1.tex'),
    ('Stage 2: estimator, rates, and vector diagrams', 'mnar_stage2_20261006/package/TRIV_Rep_MNAR_Stage2.tex'),
    ('Stage 3: regular inference and efficiency', 'mnar_stage3_20261006/package/TRIV_Rep_MNAR_Stage3.tex'),
    ('Stage 3: compiled manuscript', 'mnar_stage3_20261006/package/TRIV_Rep_MNAR_Stage3.pdf'),
    ('Preserved main manuscript for Stage 5 integration', 'work_v10/TRIV_Rep_Unified_Paper/manuscript.tex'),
    ('Preserved supplement for Stage 5 integration', 'work_v10/TRIV_Rep_Unified_Paper/supplement.tex'),
]
records = []
for role, relative in sources:
    p = WORKSPACE / relative
    if not p.is_file():
        raise FileNotFoundError(f'Workspace provenance source missing: {p}')
    row = {'role': role, 'workspace_relative_path': relative,
           'sha256': digest(p), 'bytes': p.stat().st_size}
    if p.suffix == '.pdf':
        with fitz.open(p) as doc:
            row['pages'] = len(doc)
    records.append(row)
save('source_record.json', {
    'date_utc': '2026-10-06', 'sources': records,
    'stage3_library_file_id': 'libfile_6f9f03b43e9c8191a4e0727a4c1e124f',
    'stage3_library_read_this_stage': 'Complete current manuscript, pages 1–15',
    'stage3_base': 'Normalized evaluation moment, exact score drift, and conditional inference structure',
    'original_use': 'Compact equation-led theorem-proof writing style; incorrect original claims not inherited',
    'source_identity_note': 'Hashes identify local working sources; Library may retain separately signed PDF bytes.',
    'original_main_and_supplement_modified': False,
})

expected = {
    'protocol.json': 'a87c40782486c7e54518538bb36298a526ae53c64c898e2b629b4fa5116ad177',
    'cells.csv': 'fa3d45386c76482c80a32f3f16efb4b90d7a3183ccb1e15ada108a7edb8ca85c',
    'protocol_hashes.json': '0772d65d948d59f1c1c100233d00409a66b8ab5d1a0d86342416765500181d6f',
}
frozen = WORKSPACE / 'work_v10/TRIV_Rep_Unified_Paper/next_study'
empirical = []
for name, sha in expected.items():
    actual = digest(frozen / name)
    assert actual == sha, name
    empirical.append({'file': name, 'expected_sha256': sha,
                      'actual_sha256': actual, 'unchanged': True})
save('empirical_return.json', {
    'stage': 6, 'planned_MAR_cells': 42,
    'planned_replications_per_cell': 1000, 'planned_methods': 6,
    'planned_method_fits': 252000, 'execution_in_stage4': False,
    'MNAR_protocol_amendment': 'Prespecify after Stage 5 manuscript integration',
    'MNAR_axes': ['causal strength', 'recovery strength', 'label frequency',
                  'causal and shadow-exclusion discrepancies'],
    'frozen_files': empirical,
})

tex = (ROOT / 'TRIV_Rep_MNAR_Stage4.tex').read_text()
statements = re.findall(
    r'\\begin\{(theorem|lemma|proposition|corollary)\}\[([^]]+)\]\\label\{([^}]+)\}', tex)
scopes = {
    'lem:expansion': 'Independent training; iid triangular array; M>0; conditional second moments',
    'thm:uniformAR': 'Uniform standardized score, count, drift-certificate, and fourth-moment conditions',
    'cor:rare': 'Bounded-score rare-label sufficient conditions, including relative variance control',
    'prop:power': 'Centered candidate-specific approximation and stated local separation',
    'cor:cf': 'Fixed folds; common deterministic reference; conditional foldwise relative L2 stability',
    'prop:fieller': 'Algebraic interval geometry; inferential validity requires separate theorem conditions',
    'prop:biasinverse': 'Nonnegative affine absolute-value drift allowance',
    'prop:certificate': 'Exact shadow exclusion; calibrated physical-weight reference; explicit leakage',
    'prop:sensitivity': 'Physical inverse weight with possible shadow and causal discrepancies',
    'thm:finiteband': 'Known valid range lengths; independent training; simultaneous drift certificates',
    'thm:sharp': 'Known finite supports; physical weight and bridge bounds; exact shadow model',
    'prop:senssharp': 'Integrated calibration/causal sensitivity; exact V rows; outer for stronger norm balls',
    'lem:matrixevent': 'Bounded finite-support coefficients; all rho>0; return full space at M=0',
    'thm:projection': 'Finite-support model; simultaneous entire-set coverage; no rank lower bound',
    'cor:binomial': 'Simultaneous primitive exact binomial intervals and linear coefficient propagation',
    'cor:projectioncons': 'Fixed finite alphabets and law; compact declared parameter and nuisance bounds',
    'prop:duality': 'Supplied coefficient system; exact sign and stationarity conditions; outward fallback',
    'lem:lowerlaw': 'Specified finite MNAR subexperiment only',
    'thm:lower': 'Specified observed subexperiment; uniform coverage over its parameter family',
    'prop:benchmark': 'Specified subexperiment with known gamma; not a general adaptive minimax theorem',
}
proofs = len(re.findall(r'\\begin\{proof\}', tex))
assert len(statements) == proofs == 20
with (AUDIT / 'proof_register.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['number', 'type', 'label', 'title', 'proof_status', 'scope'])
    for i, (typ, title, label) in enumerate(statements, 1):
        writer.writerow([i, typ, label, title, 'proof supplied in manuscript', scopes[label]])

verification = json.loads((AUDIT / 'stage4_verification.json').read_text())
assert verification['number_of_checks'] == 105
assert all(x['pass'] for x in verification['checks'])
with fitz.open(ROOT / 'TRIV_Rep_MNAR_Stage4.pdf') as pdf:
    page_count = len(pdf)
    extracted = '\n'.join(page.get_text() for page in pdf)
    (AUDIT / 'compiled_text.txt').write_text(extracted)
log = (ROOT / 'TRIV_Rep_MNAR_Stage4.log').read_text()
warnings = [line for line in log.splitlines()
            if any(s in line for s in ['Overfull', 'Underfull', 'Warning'])]
assert not warnings, warnings
assert '??' not in extracted
save('completion_record.json', {
    'stage': 4, 'status': 'completed for the stated model scopes',
    'pages': page_count, 'numbered_mathematical_results': len(statements),
    'proofs_supplied': proofs, 'numerical_checks_passed': verification['number_of_checks'],
    'latex_warnings': warnings, 'monte_carlo_or_real_data_study_run': False,
    'next_stage': 5, 'empirical_stage': 6,
    'frozen_empirical_protocol_unchanged': True,
    'original_main_and_supplement_modified': False,
    'qualification': 'Proofs and deterministic checks; no journal-acceptance, universal product-rate, or general adaptive-minimax claim',
    'environment': {'python': platform.python_version(), 'numpy': numpy.__version__,
                    'scipy': scipy.__version__},
})
save('literature_record.json', {
    'verified_on': '2026-10-06',
    'primary_sources': [
        {'authors': 'Anderson and Rubin', 'year': 1949,
         'topic': 'Weak-identification moment inversion',
         'url': 'https://doi.org/10.1214/aoms/1177730090'},
        {'authors': 'Fieller', 'year': 1954, 'topic': 'Ratio confidence-set geometry',
         'url': 'https://doi.org/10.1111/j.2517-6161.1954.tb00159.x'},
        {'authors': 'Dufour', 'year': 1997, 'topic': 'Confidence-set impossibility near nonidentification',
         'url': 'https://jeanmariedufour.github.io/Dufour_1994_ImpossibilityTheorems_W.pdf'},
        {'authors': 'Ma', 'year': 2026, 'topic': 'Identification-robust LATE inference with high-dimensional covariates',
         'url': 'https://arxiv.org/abs/2302.09756'},
        {'authors': 'Armstrong and Kolesar', 'year': 2021, 'topic': 'Approximate moment conditions and sensitivity',
         'url': 'https://doi.org/10.3982/QE1609'},
        {'authors': 'Chernozhukov, Chetverikov, and Kato', 'year': 2019,
         'topic': 'Inference with many moment inequalities',
         'url': 'https://arxiv.org/abs/1312.7614'},
        {'authors': 'Li, Miao, and Tchetgen Tchetgen', 'year': 2023,
         'topic': 'MNAR functional recovery without joint-distribution identification',
         'url': 'https://doi.org/10.1093/jrsssb/qkad047'},
        {'authors': 'Chen, Simchi-Levi, and Xiong', 'year': 2026,
         'version': 'v3, 28 August 2026', 'topic': 'Weak shadow variables, LP bounds, and inference',
         'url': 'https://arxiv.org/abs/2602.16061'},
        {'authors': 'Clopper and Pearson', 'year': 1934, 'topic': 'Exact binomial confidence intervals',
         'url': 'https://doi.org/10.1093/biomet/26.4.404'},
    ],
    'interpretation': 'Established methods and direct comparators; no claim of exhaustive uniqueness',
})
print(json.dumps({'pages': page_count, 'results': len(statements), 'proofs': proofs,
                  'checks_passed': verification['number_of_checks'],
                  'frozen_protocol_unchanged': True, 'latex_warnings': warnings}))
