from pathlib import Path
import re, csv, json, hashlib, shutil

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'regenerated'
WORK.mkdir(parents=True, exist_ok=True)
ARC=WORK/'archive'
ARC.mkdir(parents=True, exist_ok=True)
s10=(ROOT/'S10_original.tex').read_text()
s11=(ROOT/'S11_original.tex').read_text()
for name, text in [('S10_original.tex',s10),('S11_original.tex',s11)]:
    (ARC/name).write_text(text)

tables=[]
for m in re.finditer(r'\\begin\{longtable\}', s11):
    end=s11.index(r'\end{longtable}',m.end())+len(r'\end{longtable}')
    raw=s11[m.start():end]
    rows=[]
    for line in raw.splitlines():
        if re.match(r'^(?:[CNGPR]\d\d|200\s*&|2000\s*&)',line):
            assert line.rstrip().endswith('\\\\'),line
            rows.append([v.strip() for v in line.rstrip()[:-2].split('&')])
    assert rows, raw[:100]
    tables.append({'raw':raw,'rows':rows,'line':s11[:m.start()].count('\n')+1})
names=['gaussian_all','nonlinear_all','nonlinear_ablations','public_masks',
       'mar_design','mar_observed_labels','mar_methods','joint_mnar_design',
       'joint_mnar_observed_labels','joint_mnar_methods','projection_design',
       'projection_observed_labels','projection_methods','affine_methods','coherent_projection_methods']
assert len(tables)==len(names),(len(tables),len(names))
columns={
'gaussian_all':['cell','regime','labels','strength','evaluation_only_coverage','joint_coverage_mcse','population_coverage','bounded_percent'],
'nonlinear_all':['cell','design','J','labels','strength','M_over_n','task_coverage_mcse','hard_coverage_mcse','linear_coverage','half_coverage'],
'nonlinear_ablations':['cell','evaluation_only_coverage','prediction_coverage','ipw_coverage','raw_cue_dml_coverage'],
'public_masks':['M_thousands','direction','outcome','eta','expected_labels','bernstein_coverage_q_and_zero_percent','gaussian_coverage_q_percent','gaussian_coverage_zero_percent','gaussian_q_median_width','zero_q_fallback_percent'],
'mar_design':['cell','regime','n','rho','M','K','strength'],
'mar_observed_labels':['cell','records','train1_labels','train2_labels','train3_labels','evaluation_labels','total_labels'],
'mar_methods':['cell','method','coverage_percent','mcse_percentage_points','fallback_percent','unbounded_percent','conditional_finite_median_width','coverage_given_success_percent'],
'joint_mnar_design':['cell','N','N_W','rho','kappa','gamma','strata','panel'],
'joint_mnar_observed_labels':['cell','records','W_labels','J_labels','H_labels','E_labels','total_labels'],
'joint_mnar_methods':['cell','method','coverage_percent','mcse_percentage_points','fallback_percent','unbounded_percent','conditional_finite_median_width','coverage_given_success_percent'],
'projection_design':['cell','N','rho','kappa','gamma'],
'projection_observed_labels':['cell','records','observed_labels'],
'projection_methods':['cell','method','coverage_percent','mcse_percentage_points','fallback_percent','set_coverage_percent','conditional_finite_median_width','full_space_percent'],
'affine_methods':['cell','method','coverage_percent','fallback_percent','coverage_given_success_percent','unbounded_percent','unconditional_median_width'],
'coherent_projection_methods':['cell','method','set_coverage_percent','full_space_percent','mean_width','median_width','failures'],
}
manifest=[]
for name, tab in zip(names,tables):
    (ARC/(name+'.tex')).write_text(tab['raw']+'\n')
    width=len(tab['rows'][0])
    assert all(len(r)==width for r in tab['rows'])
    hdr=columns.get(name,[f'column_{j+1}' for j in range(width)])
    assert len(hdr)==width,(name,hdr,width)
    with (ARC/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f); w.writerow(hdr); w.writerows(tab['rows'])
    with (ARC/(name+'.csv')).open(newline='') as f:
        restored=list(csv.reader(f))[1:]
    assert restored==tab['rows'],name
    manifest.append({'name':name,'source_line':tab['line'],'rows':len(tab['rows']),
                     'columns':hdr,'source_table_sha256':hashlib.sha256(tab['raw'].encode()).hexdigest()})

def pivot(tab, order, display, label, caption, affine=False):
    vals={}; origins=[]
    for r in tab['rows']:
        cell,method=r[:2]
        if affine and method in ('Rc','Ec'):
            cell+='C'; method=method[0]
        key=(cell,method)
        assert key not in vals,key
        vals[key]=(r[2],r[3 if affine else 4])
        origins.append(key)
    assert set(m for c,m in vals)<=set(order)
    cells=sorted({c for c,m in vals},key=lambda x:(int(x[1:3]),len(x)))
    hdr='Cell & '+' & '.join(display)+r'\\'
    out=[r'\begingroup\small\setlength{\tabcolsep}{3pt}',
         r'\begin{longtable}{@{}l'+('r'*len(order))+r'@{}}',
         r'\caption{'+caption+r'}\label{'+label+r'}\\',
         r'\toprule '+hdr+r'\midrule\endfirsthead',
         r'\toprule '+hdr+r'\midrule\endhead',r'\bottomrule\endfoot']
    recovered={}
    for cell in cells:
        parts=[]
        for method in order:
            key=(cell,method)
            if key in vals:
                parts.append('/'.join(vals[key])); recovered[key]=tuple(parts[-1].split('/'))
            else: parts.append('--')
        out.append(cell+' & '+' & '.join(parts)+r'\\')
    assert recovered==vals
    out += [r'\end{longtable}\endgroup']
    return '\n'.join(out)

# Preserve every coverage and fallback entry in separate study-specific matrices.
for idx,order,display,label,caption,aff in [
 (6,['Direct','Dual','Full X','Full','Oracle A','Raw'],['Direct','Dual','Full X','Full','Oracle A','Raw'],
  'tab:mar_all_compact','All 42 growing-system MAR cells and six methods: unconditional coverage / whole-line fit-fallback percentages, 1,000 replications per cell. Oracle A uses additional information. Complete set geometries, conditional finite widths, MCSEs and success-conditional coverage remain in the archived row table.',False),
 (9,['MAR','Joint','Oracle W','Sequential','Uncentered','Compressed'],['MAR','Joint','Oracle W','Sequential','Uncentered','Compressed'],
  'tab:joint_mnar_all_compact','All original joint-MNAR cells and methods: unconditional coverage / whole-line fit-fallback percentages, 1,000 replications per cell. Oracle W is infeasible; compressed fits are evaluated only where shown. All original failures and scientific-violation cells remain included.',False),
 (13,['M','J','S','R','E'],['M','J','S','R','E'],
  'tab:affine_all_compact','Complete affine-comparison study: unconditional coverage / whole-line fit-fallback percentages, 1,000 replications per cell. C marks the compressed view. These replications are distinct from the original joint-learner study; comparisons remain within study. Archived columns retain success-conditional coverage, unbounded frequency and unconditional median width.',True)
]:
    replacement=pivot(tables[idx],order,display,label,caption,aff)
    # Remove existing groups enclosing this longtable, avoiding nested sizing.
    raw=tables[idx]['raw']
    pos=s11.index(raw)
    before=s11[:pos]
    group=re.search(r'\\begingroup\\(?:footnotesize|small)(?:\\setlength\{\\tabcolsep\}\{3pt\})?\s*$',before)
    assert group,(idx,before[-100:])
    e=pos+len(raw)
    tail=re.match(r'\s*\\endgroup',s11[e:]); assert tail,idx
    s11=s11[:group.start()]+replacement+s11[e+tail.end():]

# Detailed realized-count ledgers remain searchable CSVs; design laws stay in PDF.
for idx in [5,8,11]:
    raw=tables[idx]['raw'];pos=s11.index(raw);before=s11[:pos]
    group=re.search(r'\\begingroup\\footnotesize\\setlength\{\\tabcolsep\}\{3pt\}\s*$',before)
    assert group,idx
    e=pos+len(raw); tail=re.match(r'\s*\\endgroup',s11[e:]);assert tail
    s11=s11[:group.start()]+s11[e+tail.end():]

# Coherent projection: all but one of 45 rows are identical. Preserve both mean and median.
tab=tables[14]
exceptions=[r for r in tab['rows'] if r[2:]!=['100.0','100.0','3.000','3.000','0']]
assert exceptions==[['P15','C','100.0','0.0','2.334','2.327','0']]
compact=r'''\begin{table}[!ht]\centering\small
\caption{Complete coherent-projection results, grouping identical rows: 200 replications per cell and method. B, C and U are defined in the text; every original mean, median, containment, full-space and failure entry is retained.}\label{tab:affine_projection_compact}
\begin{tabular}{@{}llrrrrr@{}}\toprule
Cells & Method & Set cover & Full space & Mean width & Median width & Failures\\\midrule
P01--P14 & B, C, U & 100.0 & 100.0 & 3.000 & 3.000 & 0\\
P15 & B, U & 100.0 & 100.0 & 3.000 & 3.000 & 0\\
P15 & C & 100.0 & 0.0 & 2.334 & 2.327 & 0\\\bottomrule
\end{tabular}\end{table}'''
raw=tab['raw']; pos=s11.index(raw);before=s11[:pos]
group=re.search(r'\\begingroup\\small\s*$',before);assert group
e=pos+len(raw);tail=re.match(r'\s*\\endgroup',s11[e:]);assert tail
s11=s11[:group.start()]+compact+s11[e+tail.end():]

def remove_figure(text,label):
    pattern=r'\\begin\{figure\}.*?\\end\{figure\}'
    found=[m for m in re.finditer(pattern,text,re.S) if r'\label{'+label+'}' in m.group()]
    assert len(found)==1,label
    m=found[0];return text[:m.start()]+text[m.end():]

# Duplicated coverage / projection displays; underlying all-cell results remain.
s11=remove_figure(s11,'fig:nonlinear_coverage')
s11=remove_figure(s11,'fig:stage7_projection')
# Retain mean-width figure with MCSE bars: it contains uncertainty absent in the numeric table.

def between(text,start,end,replacement):
    a=text.index(start);b=text.index(end,a);return text[:a]+replacement+'\n\n'+text[b:]

s11=between(s11,r'\paragraph{Reproduction and Provenance}',r'\paragraph{Complete Rich-Law Table}',r'''\paragraph{Reproduction and Provenance}
The \path{stage6/} archive retains all 73,500 datasets and 396,500 method evaluations, frozen protocols, failures, paired contrasts and separate diagnostic logs. Feasible comparisons share observations within each replication. Oracle and post-confirmatory drift-removal diagnostics remain explicitly distinguished.
The historical archive repair recovered 227,500 nonlinear records and deterministically reconstructed the remaining 8,500 from the unchanged generator and seed map; unavailable original timings remain missing. The recovery ledger distinguishes preserved bytes, reconstructions and unavailable metadata. Full commands and recovery records are retained in \path{archive/extended_results/}; no reconstructed file is described as byte-identical.''')
s11=between(s11,r'\paragraph{Reproduction and Interpretation}',r'The pooled construction and its approximation-bias analysis',r'''\paragraph{Reproduction and Interpretation}
The \path{stage7/results/} archive retains all set geometries, widths, failures, coverage and paired uncertainties. A post-confirmatory repair replaced the frozen simulator's reference-effect variance gate by the observable covariance-trace gate in \texttt{repaired\_mnar\_feasible.py}. Replaying all 24,000 original datasets preserved all 124,000 confidence sets, coverage indicators and failures; this equivalence check is not independent empirical evidence. Analytic-derivative, true-law-embedding and endpoint-certificate checks, full commands and frozen hashes remain in the package. Inference conditions and adverse outcomes are unchanged.''')

old='''The full-cell tables below show percentages; finite
width is its median conditional on a bounded nonempty set, while
Cov.$\\mid$OK conditions on successful computation. All other components,
Wilson limits, paired MCSEs, actual-count means, moment variance diagnostics,
root errors, and failure reasons are in the machine-readable summaries.'''
new=r'''The compact matrices retain every cell--method coverage and fit-fallback percentage. The archived full row tables retain MCSEs, unbounded frequencies, success-conditional coverage and secondary widths: original MAR/MNAR finite width is the median conditional on a bounded nonempty set; the separate affine table uses unconditional median width, including infinity. Realized-label ledgers and all original table values are in \path{archive/extended_results/}; replication records, Wilson intervals, paired contrasts and failure reasons remain in the frozen empirical archive. For coverage proportion $\widehat c$ over $R$ replications, $\mathrm{MCSE}=\sqrt{\widehat c(1-\widehat c)/R}$; paired contrasts use paired indicators. No study, adverse cell or failure is dropped.'''
assert old in s11;s11=s11.replace(old,new)

old='''J denotes original joint; S, sequential; M, MAR under the generated
observation law; R, repaired full variance; E, repaired evaluation-only
variance. Rc/Ec use the compressed channel. Percentages use all 1,000
replications except the explicitly conditional success column. Width is
the unconditional median; unbounded sets have infinite width. Zero
successful fits give ``--'', not a coverage estimate.'''
new='''J denotes original joint; S, sequential; M, MAR under the generated
observation law; R, repaired full variance; E, repaired evaluation-only
variance. Append C to the cell identifier for compressed-channel R/E fits.
The archived success-conditional coverage is undefined when no fit succeeds;
unconditional coverage still counts every whole-line fallback.'''
assert old in s11;s11=s11.replace(old,new)

# The selected-public-direction table repeats a subset of the complete table; remove it.
start=r'\begin{center}\small\begin{tabular}{@{}llrrrrr@{}}\toprule'+'\n'+r'Outcome & $\eta$ & Labels & Gauss.'
a=s11.index(start);b=s11.index(r'Figure~\ref{m-fig:application_coverage}',a)
s11=s11[:a]+s11[b:]

# S10: retain every law, proof, protocol, assumption-status table and drift diagnostic.
s10=remove_figure(s10,'fig:coverage')
s10=between(s10,r'\emph{What the completed experiment shows.}',r'\emph{Disclosed follow-up',r'''\emph{Results.}
Table~\ref{tab:mc_all} retains every cell, including protected C17 (92.3\% joint coverage), unprotected C27 (63.1\%), and weak-identification set geometries. Joint coverage ranges from 92.3\% to 97.8\% in protected cells; this is not exact finite-sample calibration. For identical fitted scores, joint versus evaluation-only variance raises coverage by 8.1 percentage points in C05 (paired MCSE .86) and 8.8 points in C08 (MCSE .90). No universal method ranking or monotone finite-sample gain from additional outcome-free records follows.''')
old='''The independent repeat gives 94.85\\% joint coverage, the larger experiment 95.65\\%, and the known-propensity experiment 94.70\\%. No follow-up fit failed. These outcomes do not reproduce the original large shortfall or isolate a propensity-estimation defect. Monte Carlo variability and finite-sample calibration remain relevant; the follow-up does not prove exact coverage. The original frozen grid, the trigger, and every follow-up outcome are retained.'''
new=r'''No follow-up fit failed. These outcomes neither isolate a propensity defect nor prove exact coverage; the original trigger, C17 and all follow-up outcomes remain reported.'''
assert old in s10;s10=s10.replace(old,new)
old='''Optional randomized
audits remain in Section~\\ref{app:O3}, with their additional acquired-label
budgets and separate information model.'''
assert old in s10
s10=s10.replace(old,r'''Optional randomized-outcome acquisition is retained only as a separate archived extension; it is outside the observational experiment analyzed here.''')

# Internal figures removed only when their result table is retained.
redirects={'fig:coverage':'tab:mc_all','fig:nonlinear_coverage':'tab:nonlinear_all','fig:stage7_projection':'tab:affine_projection_compact'}
# The coherent-projection summary has an explicit numbered table destination.
for oldlabel,newlabel in redirects.items():
    for name,text in [('s10',s10),('s11',s11)]:
        text=text.replace(r'Figure~\ref{'+oldlabel+'}',r'Table~\ref{'+newlabel+'}')
        if name=='s10':s10=text
        else:s11=text

(WORK/'S10.tex').write_text(s10)
(WORK/'S11.tex').write_text(s11)
result={'archived_tables':manifest,'archived_rows':sum(len(t['rows']) for t in tables),
        'pivot_verified_method_rows':252+122+124,'coherent_projection_grouped_rows':45,
        'removed_figures':list(redirects),'label_redirects':redirects,
        'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['S10_original.tex','S11_original.tex']}}
(ARC/'reduction_verification.json').write_text(json.dumps(result,indent=2)+'\n')
(ARC/'README.txt').write_text('''EMPIRICAL APPENDIX REDUCTION: LOSSLESS SOURCE / TABLE ARCHIVE

S10_original.tex and S11_original.tex preserve the complete preceding protocols,
interpretation, commands, archive-recovery narrative and all displayed numbers.
Every S11 longtable is separately preserved as a TeX fragment and a CSV. CSV
values are verbatim source cells (including LaTeX markup), not recalculated
statistics. Column names and companion TeX headers identify each metric.
reduction_verification.json identifies source lines, column names, row counts
and source hashes. Every CSV was read back and compared cell-for-cell.

The current appendix pivots 252 MAR, 122 original joint-MNAR and 124 affine-
comparison method rows into separate all-cell coverage/fallback matrices.
Every pair was compared exactly with its original source entry. Distinct
studies retain their own replications and cannot be treated as paired.
MAR/original-MNAR finite widths condition on bounded nonempty sets; affine
widths are unconditional medians, including infinity. Failed fits remain
in unconditional coverage denominators. No simulation or fit was rerun.

Original frozen records and executable empirical code remain in the separately
bundled replication archive at their existing stage6/, stage7/, stage8/,
nonlinear/ and application/ paths. These CSV extracts supplement that archive;
they do not replace replication-level records or their provenance ledgers.
''')
shutil.copyfile(__file__,ARC/'reduce_empirical.py')
(WORK/'S10_S11_changes.txt').write_text(json.dumps(result,indent=2)+'\n\n'+'''S10: preserved exact DGP/protocols, proof environments, geometry, public-mask
guarantee, theorem/implementation table and drift budget. Removed duplicated
Gaussian coverage figure (all cells remain in tab:mc_all), compressed repeated
interpretation and kept disclosed follow-up table. Archived optional-audit
pointer replaces removed section pointer.
S11: lossless CSV+TeX extraction of all longtables; exact coverage/fallback
pivots of 498 method rows; grouped 44 identical coherent-projection rows plus
one exception with both mean/median preserved; removed 81 realized-label ledger
rows from PDF only, source+CSV retained. Removed duplicated nonlinear coverage
and coherent-projection median-width plots. Retained adaptive-projection plot
because its uncertainty bars add information. Removed selected-direction
public table duplicating the complete table. Consolidated reproduction history.
No edits to main.tex, proof chunks, other sections or preamble; no compilation.
''')
print(json.dumps({k:v for k,v in result.items() if k!='archived_tables'},indent=2))
