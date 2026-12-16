#!/usr/bin/env python3
"""Compile the figure atlas and integration-ready LaTeX environments."""
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
FIGURES=[
('fig01_inference','Inference with increasing information',r'''
Hold the correctly specified finite-support MNAR law fixed at
$\tau_0=.4$, $\kappa=.3$, $\gamma=.4$, and $\rho=.1$, with exact shadow
exclusion and fixed approximation spaces. Let $n_E=20{,}000\,4^\ell$,
$\ell=0,\ldots,5$. Each independent training block contains $n_E$ records
under equal allocation and
$\operatorname{round}\{20{,}000(n_E/20{,}000)^{5/4}\}$ under additional
training. The horizontal axis is $.1n_E$. Both methods share all four
blocks within each replication. There are 1,000 replications per distinct
configuration; B0 is the same baseline in both columns.
Panels A--B give unconditional coverage and pointwise $95\%$ Wilson
Monte Carlo intervals; the dotted line marks nominal $95\%$ coverage.
Panels C--D give RMS standardized population-moment bias,
$B=\sqrt{n_E}b_{\widehat\eta}/\sqrt{V_{\widehat\eta}}$, where
$V_{\widehat\eta}$ is the exact conditional evaluation variance.
Bars and light ribbons are pointwise approximate $95\%$ Monte Carlo
intervals based on the delta method. Bias diagnostics use successful fits
(987 at B0; 1,000 elsewhere). Panels E--F give unconditional median
diameter, retaining infinity; no diameter intervals are shown.
There are 13 full-line failure returns per method at B0 and none elsewhere.
The horizontal axes and vertical axes in C--F are logarithmic. Connecting
lines do not imply paired simulations across sample sizes.
'''),
('fig02_learning','Estimation errors under alternative sample allocations',r'''
Report RMS errors across successful fits in the fixed-law MNAR experiment;
all axes are logarithmic. Symbols distinguish estimators and line styles
distinguish allocations. Bars and light ribbons are pointwise approximate
$95\%$ Monte Carlo intervals for the RMS, using the delta method.
Panel A gives $\|\widehat a-a_*\|_2/\|a_*\|_2$, with a distinct
limiting population target $a_*$ for each estimator.
Panels B--C give $\|\mathbb E[\widehat a\mid C]\|_2/\|\widehat a\|_2$
and $\|\widehat aY-T^*\widehat g\|_{L^2(P_1)}/\|\widehat a\|_2$.
Panel D gives $\|T\widehat\omega-1\|_{L^2(\nu)}$;
panel E gives $\|\widehat h_Y-\tau_0\widehat h_D-h_0\|_2$;
panel F gives $\|\widehat\omega-\omega_*\|_{L^2(P_1)}$, where
$\omega_*$ is the exact calibrated weight with minimum Euclidean
coefficient norm in the declared dictionary. This target need not equal
the physical inverse-response weight. The fits in D--F are shared by
the two estimators, so each allocation is plotted once.
All population diagnostics are computed after feasible inference and
do not determine tuning or fallback. B0 is shared; denominators are
987 at B0 and 1,000 elsewhere. These finite-grid results do not establish
an asymptotic rate or superiority across models.
'''),
('fig03_distributions','Distributions of fitted bias and conditional variance accuracy',r'''
The upper dark half of each split violin represents joint estimation;
the lower gray half represents sequential estimation. Panel A shows
$B=\sqrt{n_E}b_{\widehat\eta}/\sqrt{V_{\widehat\eta}}$; panel B shows
$\widehat V/V_{\widehat\eta}$. Reference lines are zero and one.
The variance comparison conditions on the fitted training functions;
it does not assess unconditional repeated-training variance.
Symbols indicate medians; bars span empirical fifth to ninety-fifth
percentiles; small ticks mark every observation outside that interval.
These are distribution summaries, not confidence intervals.
Violin shapes use Gaussian kernel density estimates with Scott's
bandwidth rule. Within each configuration and panel, the two halves
share a common maximum-density scaling. Different configurations
have separate density scaling, so violin heights are not comparable
as absolute density values. Horizontal scales are common across
configurations within a panel and retain all observed tails.
B denotes equal block sizes, R additional training, and B0 the shared
baseline. Shading separates the R configurations. Only successful fits
have these diagnostics: 987 per method at B0 and 1,000 elsewhere.
Failures remain in unconditional coverage and diameter summaries.
'''),
('fig04_paired','Paired comparisons of coverage and confidence-set diameter',r'''
Each point compares joint and sequential estimation using the same
replications. Panel A reports joint-minus-sequential coverage in
percentage points, using all 1,000 pairs. Approximate pointwise $95\%$
Monte Carlo intervals are the paired mean difference plus or minus
$1.96$ paired Monte Carlo standard errors.
Panel B reports the ratio of mean finite confidence-set diameters,
$\overline d_J/\overline d_S$, among pairs for which both sets are
nonempty and bounded (987 at B0; 1,000 elsewhere).
Its intervals use a paired delta-method standard error on the log-ratio
scale and are transformed back to ratios. They are Monte Carlo intervals,
not causal confidence intervals or simultaneous bands. Some intervals
are narrower than their point symbols.
The reference values are zero and one. Values below zero in A indicate
lower joint coverage; values below one in B indicate shorter joint sets.
Shorter sets are not an advantage when coverage is deficient.
B0 is shared, B1--B5 use equal allocations, and R1--R5 use additional
training. The separation between allocation groups is purely visual;
every prespecified configuration is shown.
'''),
('fig05_studentization','Normal-quantile diagnostics for the evaluated moment',r'''
Compare the shared baseline B0, intermediate equal-allocation configuration
B3, and largest additional-training configuration R5.
The upper row plots the actual studentized moment at the simulation truth,
$Z=\sqrt{n_E}\widehat\Psi(\tau_0)/\sqrt{\widehat V}$.
The lower row plots the oracle-centered diagnostic
$Z_c=\sqrt{n_E}\{\widehat\Psi(\tau_0)-b_{\widehat\eta}\}/
\sqrt{V_{\widehat\eta}}$.
Oracle quantities are used only after feasible confidence-set construction;
they never alter reported coverage or the estimator. Every sorted value
is plotted against $\Phi^{-1}\{(i-1/2)/N\}$, $i=1,\ldots,N$.
Both methods have $N=987$ at B0 and $N=1{,}000$ at B3 and R5.
Curves use all order statistics; sparse symbols distinguish methods.
All panels share axis limits and retain every observed tail. The reference
line is $y=x$; no normality test or confidence envelope is asserted.
The lower row changes both centering and variance normalization, so it
is a diagnostic of the centered evaluation approximation rather than
a controlled attribution of all differences to bias removal.
The expected observed evaluation counts are 2,000, 128,000, and
2,048,000, respectively. Additional training at R5 entails approximately
11.585 million expected observed outcomes in each training block.
''')]

def environment(name,title,caption,atlas=False):
    opts=r'width=\textwidth,height=.735\textheight,keepaspectratio' if atlas else r'width=\textwidth'
    c=caption.replace('Figure~1',r'Figure~\ref{fig:mnar-additional-fig01_inference}')
    return (r'\begin{figure}[p]'+'\n'+r'\centering'+'\n'+
      r'\includegraphics['+opts+']{figures/'+name+'.pdf}\n'+
      r'\caption{\textbf{'+title+'.} '+c+'}\n'+
      r'\label{fig:mnar-additional-'+name+'}\n'+r'\end{figure}'+'\n')

header=r'''\documentclass[10pt,letterpaper]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,graphicx,microtype}
\usepackage[margin=.65in]{geometry}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={TRIV--Rep: Additional MNAR Results},pdfauthor={}}
\setlength{\parindent}{0pt}
\begin{document}
'''
body=''.join(environment(*f,atlas=True)+r'\clearpage'+'\n' for f in FIGURES)
(ROOT/'MNAR_Additional_Results_Figures.tex').write_text(header+body+r'\end{document}'+'\n')
insert='% Requires amsmath, amssymb, graphicx; book/journal figure numbering is automatic.\n'
insert+='% Recommended main text: Figure 1, optionally Figure 4. Remaining figures: online appendix.\n'
insert+='% Copy figures/ beside the main LaTeX source. Preserve the existing adverse MNAR evidence.\n\n'
for f in FIGURES:insert+=environment(*f)+'\n'
(ROOT/'figure_insertions.tex').write_text(insert)
captions='\n\n'.join(f'{i+1}. {title}\n'+cap for i,(_,title,cap) in enumerate(FIGURES))
(ROOT/'CAPTIONS.tex').write_text(captions)
for _ in range(2):
    r=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','MNAR_Additional_Results_Figures.tex'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    if r.returncode:raise RuntimeError(r.stdout[-5000:])
print('Atlas and LaTeX insertion environments compiled.')
