#!/usr/bin/env python3
"""Create tables, manuscript material and the report from all frozen study results."""
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
S=pd.read_csv(ROOT/'results/summary.csv')
P=pd.read_csv(ROOT/'results/paired_comparisons.csv')
ORDER=['B0','B1','B2','B3','B4','B5','R1','R2','R3','R4','R5']
(ROOT/'tables').mkdir(exist_ok=True)

def get(cell,method):
    return S[(S.cell_id==cell)&(S.method==method)].iloc[0]

def f(x,n=3): return f'{x:.{n}f}'
def p(x): return f'{100*x:.1f}'
def table(header,rows,cols):
    return '\\begin{tabular}{'+cols+'}\n\\toprule\n'+header+' \\\\\n\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\n\\end{tabular}\n'

rows=[]
for c in ORDER:
    j,s=get(c,'joint'),get(c,'sequential')
    rows.append(f'{c} & {j.nE/1000:,.0f} & {j.nJ/1000:,.1f} & {p(j.coverage)} & {p(s.coverage)} & {f(j.standardized_population_bias_rms)} & {f(s.standardized_population_bias_rms)} & {f(j.median_diameter_unconditional,4)} & {f(s.median_diameter_unconditional,4)} \\\\')
(ROOT/'tables/paired_results.tex').write_text(table(r'Cell & $n_E/10^3$ & $n_{\rm tr}/10^3$ & Cov. J & Cov. S & Bias J & Bias S & Diam. J & Diam. S',rows,'lrrrrrrrr'))

rows=[]
for c in ORDER:
    for m in ['joint','sequential']:
        r=get(c,m)
        ci=f'[{p(r.coverage_wilson_lower)}, {p(r.coverage_wilson_upper)}]'
        rows.append(f'{c} & {"J" if m=="joint" else "S"} & {p(r.coverage)} & {ci} & {p(r.successful_fit_coverage)} & {p(r.failed_frequency)} & {f(r.median_diameter_unconditional,4)} & {int(r.finite_set_count)} \\\\')
(ROOT/'tables/coverage.tex').write_text(table(r'Cell & Method & Cov. & MC interval & Success cov. & Fail & Median diam. & Finite',rows,'llrrrrrr'))

rows=[]
for c in ORDER:
    for m in ['joint','sequential']:
        r=get(c,m)
        cols=['relative_instrument_error_limit_rms','normalized_instrument_error_limit_rms','normalized_conditional_residual_rms','normalized_recovery_residual_rms','rW_rms','eH_rms']
        rows.append(c+' & '+('J' if m=='joint' else 'S')+' & '+' & '.join(f(r[k],4) for k in cols)+r' \\')
(ROOT/'tables/learning_errors.tex').write_text(table(r'Cell & Method & $e_a^{\rm rel}$ & $e_a^{\rm dir}$ & $r_K/\|a\|$ & $r_T/\|a\|$ & $r_W$ & $e_H$',rows,'llrrrrrr'))

rows=[]
for c in ORDER:
    for m in ['joint','sequential']:
        r=get(c,m)
        cols=['standardized_population_bias_mean','standardized_population_bias_rms','variance_ratio_mean','centered_score_sd','standardized_score_sd']
        rows.append(c+' & '+('J' if m=='joint' else 'S')+' & '+' & '.join(f(r[k],4) for k in cols)+r' \\')
(ROOT/'tables/bias_variance.tex').write_text(table(r'Cell & Method & Mean $B$ & RMS $B$ & Mean $\widehat V/V$ & SD $Z_c$ & SD $Z$',rows,'llrrrrr'))

rows=[]
for c in ORDER:
    r=P[P.cell_id==c].iloc[0]
    rows.append(f'{c} & {100*r.coverage_joint_minus_sequential:.1f} & {100*r.coverage_difference_mcse:.2f} & {r.mean_diameter_joint_minus_sequential:.6f} & {r.diameter_difference_mcse:.2g} & {int(r.finite_pairs)} \\\\')
(ROOT/'tables/paired_differences.tex').write_text(table(r'Cell & $\Delta$ coverage (pp) & MCSE (pp) & $\Delta$ mean diameter & MCSE & Pairs',rows,'lrrrrr'))

rows=[]
for c in ORDER:
    r=get(c,'joint')
    rows.append(c+' & '+f'{r.nJ/1000:,.1f}'+' & '+f'{r.nE/1000:,.0f}'+' & '+' & '.join(f'{r[k]/1000:,.2f}' for k in ['labels_weight_mean','labels_joint_mean','labels_heads_mean','labels_evaluation_mean'])+r' \\')
(ROOT/'tables/label_counts.tex').write_text(table(r'Cell & $n_{\rm tr}$ & $n_E$ & $\overline M_W$ & $\overline M_J$ & $\overline M_H$ & $\overline M_E$',rows,'lrrrrrr'))

INSERT=r'''% Insert after the existing joint-versus-sequential MNAR results.
% Retain the original MNAR failure results and limitations.
% Copy tables/paired_results.tex and figures/inference_growth.pdf alongside
% this file, or adjust their paths. Requires amsmath, booktabs and graphicx.
\subsection{MNAR inference with increasing observed-outcome information}
\label{sec:mnar_all_blocks_growth}

The preceding MNAR experiments leave open whether increasing information
in every estimation block makes the fitted population-moment bias negligible.
To examine this question, hold the correctly specified one-stratum law fixed
at $\tau_0=.4$, $\kappa=.3$, $\gamma=.4$, and $\rho=.1$, with outcome-selection
coefficient $.5$, exact shadow exclusion, and an uncompressed shadow
measurement. Use the existing instrument, bridge, recovery, and critic
dictionaries. The bridge is $h_0(C)=C/3$; for every instrument in the specified
span, $g_a(H,V)=a(A)(H-1/2)/\{.4(1+.2ZQ)\}$ recovers $a(A)Y$ exactly.
Thus the experiment holds approximation error and the population recovery
problem fixed while increasing observed outcomes in the calibration,
joint-estimation, bridge-regression, and evaluation blocks.

Take $n_E=20{,}000\,4^\ell$, $\ell=0,\ldots,5$, independent blocks,
and either $n_W=n_J=n_H=n_E$ or
$n_W=n_J=n_H=\operatorname{round}\{20{,}000(n_E/20{,}000)^{5/4}\}$.
Each expected observed-outcome count equals $.1$ times its block size.
Both methods receive identical records and use the same calibrated weights,
bridge regressions, dictionaries, and deterministic penalty
$\lambda=.02\{(20{,}000/n_{\rm tr})\log n_E/\log20{,}000\}^{1/2}$,
where $n_{\rm tr}=\min(n_W,n_J,n_H)$.
Require objective-gap certificates at most
$\min(10^{-6},.01\lambda^2)$.
This logarithm-adjusted, planned-count tuning differs from the historical
realized-count rule and was fixed before the new simulations.
For the joint procedure, under the stated fixed-dimensional source conditions,
the generic bounds
$r_K+r_T+r_W=O_p(\delta_n)$ and $|b_{\widehat\eta}|=O_p(\delta_n^{3/2})$,
with $\delta_n\asymp\sqrt{\log n_E/M_{\rm tr}}$, give the sufficient condition
$M_{\rm tr}/(n_E^{2/3}\log n_E)\to\infty$.
Both allocations satisfy it.

Use 1,000 replications for each of eleven distinct configurations; the
baseline is shared. Exact multinomial sampling of observed-cell sufficient
counts implements the finite-support i.i.d. experiment. Invert the fitted
studentized moment with count-centered variance estimation; failed
prespecified checks return $\mathbb R$. No oracle bias subtraction or
additional correction for training uncertainty is used.
Table~\ref{tab:mnar_growth} reports unconditional coverage, the root mean
square of $B=\sqrt{n_E}b_{\widehat\eta}/\sqrt{V_{\widehat\eta}}$ across
successful fits, and unconditional median confidence-set diameter, retaining
infinite diameters. Here $V_{\widehat\eta}$ is the exact conditional evaluation
variance. The accompanying experiment report supplies estimation errors,
variance diagnostics, realized response counts, failures, Monte Carlo
uncertainty, and all replication records.

\begin{table}[t]
\centering\small\setlength{\tabcolsep}{3pt}
\caption{Increasing information in all four MNAR blocks.}
\label{tab:mnar_growth}
\input{tables/paired_results.tex}
\par\smallskip\footnotesize
J: joint; S: sequential. Coverage is in percent, with nominal level $95\%$.
B denotes equal block sizes; R denotes additional training observations.
Bias denotes RMS standardized population-moment bias. B0 is shared.
There are 13 failed replications per method at B0 ($1.3\%$), all returning
$\mathbb R$, and no failures elsewhere. No empty sets occur.
\end{table}

Under equal block sizes, joint coverage rises from $75.8\%$ to $94.7\%$,
RMS standardized bias falls from $1.354$ to $.140$, and median diameter
falls from $.3558$ to $.0159$. Sequential coverage is $91.1\%$ at baseline
and $94.7\%$ at the largest allocation. With additional training, joint
coverage reaches $96.0\%$, RMS standardized bias falls to $.0245$, and
median diameter is $.0163$; sequential coverage is $96.2\%$.
The pointwise Monte Carlo standard error of coverage near $95\%$ is
approximately $.7$ percentage points.
The mean estimated-to-exact conditional evaluation variance ratio is
between $.992$ and $1.001$ throughout. Accurate conditional variance
estimation therefore coexists with substantial undercoverage when fitted
moment bias remains nonnegligible.

These results support the proposed negligible-bias mechanism under a fixed,
correctly specified recovery model. They also show that the joint procedure
requires substantial training information and does not dominate the matched
sequential procedure. The largest additional-training allocation uses
approximately $115.85$ million records in each training block and $20.48$
million evaluation records. This is an asymptotic diagnostic, not a claim
of modest sample requirements or a row-processing benchmark. The experiment
does not validate general learned representations, robustness to shadow
exclusion violations, or uniform coverage beyond the stated model.
Because $\rho$ is fixed, observed and missing-outcome records increase
together; this is not an experiment isolating gains from unlabeled records.
% Retain the earlier MNAR undercoverage and misspecification results.
'''
(ROOT/'manuscript_addition.tex').write_text(INSERT)

REPORT=r'''\documentclass[10pt]{article}
\usepackage[T1]{fontenc}
\usepackage{lmodern,amsmath,amssymb,booktabs,array,graphicx,microtype}
\usepackage[margin=.8in]{geometry}
\usepackage[hidelinks]{hyperref}
\newcommand{\E}{\mathbb E}
\newcommand{\R}{\mathbb R}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{4pt}
\begin{document}
\begin{center}
{\Large\bfseries MNAR estimation with increasing information}\\[4pt]
{\large TRIV--Rep: matched joint and sequential procedures}\\[3pt]
Fixed-law Monte Carlo study \quad $1{,}000$ replications per configuration
\end{center}

\textbf{Finding.} Increasing observed outcomes in all four blocks reduces
standardized population-moment bias and brings joint-estimator coverage
close to the nominal $95\%$ level. At smaller sample sizes, the sequential
procedure has better coverage. Accurate conditional evaluation variance
estimation alone does not repair the joint procedure's training bias.

\section*{1. Design and estimators}
Hold the original finite-support, one-stratum law fixed at
$\tau_0=.4$, $\kappa=.3$, $\gamma=.4$, $\rho=.1$, outcome-selection
coefficient $.5$, exact shadow exclusion, and channel reliability one.
Use four independent blocks: calibrated weights ($W$), instrument and
recovery estimation ($J$), bridge regressions ($H$), and evaluation ($E$).
Both estimators receive identical observations within each replication.
The complete law and exact specification checks appear on page~6.

Let $n_E=20{,}000\,4^\ell$, $\ell=0,\ldots,5$. Equal allocation sets
$n_W=n_J=n_H=n_E$ (B); additional training sets
$n_W=n_J=n_H=\operatorname{round}\{20{,}000(n_E/20{,}000)^{5/4}\}$ (R).
The baseline is shared, giving eleven distinct configurations, 11,000
datasets, and 22,000 estimator evaluations. Expected observed-outcome
counts are $.1n_b$ in every block. Different configurations use independent
streams; estimator comparisons within each configuration are paired.

Retain the original criteria and dictionaries:
$\phi=(1,Z,Q,ZQ)^\top$, $\zeta=(1,C)^\top$,
$\eta=(\phi^\top,H\phi^\top)^\top$, and saturated cell critics.
Both estimators share calibrated weights and bridge regressions. The joint
procedure estimates instrument and recovery coefficients together; the
sequential procedure estimates the instrument first and the recovery
coefficients second. Their limiting instruments are method specific.

Set $n_{\rm tr}=\min(n_W,n_J,n_H)$ and prescribe
\[
\lambda_W=\lambda_J=\mu
=.02\left\{\frac{20{,}000}{n_{\rm tr}}
\frac{\log n_E}{\log20{,}000}\right\}^{1/2},\qquad
\epsilon_{\rm opt}\le\min(10^{-6},.01\lambda^2).
\]
This planned-count rule, its logarithmic factor, and shrinking objective-gap
thresholds are disclosed changes from the historical implementation.
They were frozen before simulation; outcomes do not select tuning.
The feature dictionaries are fixed, so this is not a test of feature
learning or increasing sieve dimension.

Invert $\widehat\Psi(t)=\widehat L-t\widehat J$ using the covariance
centered for normalization by the realized response count. Fitting,
checks, and inversion use observed data only. Retain every connected
component; failed checks return $\R$. There is no oracle bias subtraction
and no additional training-influence correction.

\textbf{Execution and integrity.} Exact multinomial draws of observable
cell counts are sufficient for these estimators and are equivalent in law
to drawing and tabulating independent individual records. This shortcut
is not a benchmark for processing millions of rows. The seed is
\texttt{20261018062325}. The protocol and estimator hashes were recorded
before the run; no stochastic pilot selected this design. All planned
replications are retained. Two exact bias decompositions agree within
$3.2\times10^{-17}$. Reproduction code, raw outputs, and validation records
accompany this report.

\newpage
\section*{2. Complete coverage and confidence-set results}
\begin{center}\small
\input{tables/coverage.tex}
\end{center}
J: joint; S: sequential. Coverage, successful-fit coverage, and failure
frequency are percentages. MC intervals are pointwise $95\%$ Wilson
intervals for Monte Carlo coverage, not causal confidence intervals.
Median diameter is unconditional and retains infinity. Finite denotes
the number of nonempty bounded sets. Each row contains 1,000 replications.

At B0, both methods fail on the same 13 datasets because a required
selected $(V,Y)$ cell is empty and its recovery-critic Gram check fails.
These returns are the entire real line: failure, full-line, and unbounded
frequencies all equal $1.3\%$. All other sets are bounded intervals.
There are no empty, half-line, or disconnected sets in this run.
Thus later coverage improvements do not depend on fallback.

The largest equal allocation uses $20.48$ million records per block
($2.048$ million expected observed outcomes per block). The largest
additional-training allocation uses $115.852375$ million records per
training block and $20.48$ million evaluation records. Such large counts
are useful for this asymptotic diagnostic; they disclose demanding
information requirements rather than modest practical sample needs.

\newpage
\section*{3. Coverage, standardized bias, and diameter}
\begin{center}
\includegraphics[width=.98\textwidth,height=.79\textheight,keepaspectratio]{figures/inference_growth.pdf}
\end{center}
Black circles: joint; gray squares: sequential. Error bars are pointwise
$95\%$ Wilson intervals. B0 appears in both panels but is simulated once.
Bias is RMS across successful fits; diameters use every replication.
Increasing the training allocation reduces bias more quickly, while
coverage fluctuates within Monte Carlo uncertainty at large sample sizes.
No finite-grid rate or uniform coverage claim follows from these curves.

\newpage
\section*{4. Estimation errors}
Conditional on each fitted training sample, define
$r_K=\|\E[\widehat a\mid C]\|_2$,
$r_T=\|\widehat aY-T^*\widehat g\|_{L^2(P_1)}$,
$r_W=\|T\widehat\omega-1\|_{L^2(\nu)}$, and
$e_H=\|\widehat h_Y-\tau_0\widehat h_D-h_0\|_2$,
where $P_1=P(\cdot\mid S=1)$ and $\nu=P_{V,H}$.
For the method-specific limiting instrument $a_*$, let
$e_a^{\rm rel}=\|\widehat a-a_*\|_2/\|a_*\|_2$ and
$e_a^{\rm dir}=\|\widehat a/\|\widehat a\|_2-a_*/\|a_*\|_2\|_2$.

\begin{center}\small
\input{tables/learning_errors.tex}
\end{center}
Entries are RMS across successful fits; the normalization is applied
within each replication before aggregation. Instrument and recovery
residuals are divided by the fitted instrument norm to permit comparison
despite the different instrument scales. Shared calibration and bridge
fits explain identical $r_W$ and $e_H$ values across methods.

The joint procedure has a substantially larger instrument error and
conditional moment error at smaller sample sizes. Its smaller recovery
residual is insufficient to offset these errors. All reported error
measures decline with increasing information. This does not establish
general superiority of either objective.

Calibration is nonunique. The RMS selected-$L^2$ error relative to the exact
calibrator with minimum Euclidean coefficient norm falls from $.2418$
at B0 to $.00983$ at B5 and $.00418$ at R5. Distance to the physical
inverse-response weight need not vanish. The archive includes both
diagnostics, recovery-function errors, fixed-penalty population targets,
signed bias components, and solver certificates.

\newpage
\section*{5. Bias, variance, and paired comparisons}
Define $b_{\widehat\eta}=P\widehat\psi_{\tau_0}$ for the fitted population
moment and $V_{\widehat\eta}$ for its count-centered conditional
evaluation variance. Report
$B=\sqrt{n_E}b_{\widehat\eta}/\sqrt{V_{\widehat\eta}}$,
$Z=\sqrt{n_E}\widehat\Psi(\tau_0)/\sqrt{\widehat V}$, and
$Z_c=\sqrt{n_E}\{\widehat\Psi(\tau_0)-b_{\widehat\eta}\}/\sqrt{V_{\widehat\eta}}$.
$Z_c$ is a diagnostic only; it is not used for inference.
\begin{center}\small
\input{tables/bias_variance.tex}
\end{center}
The mean $\widehat V/V_{\widehat\eta}$ is close to one throughout;
$Z_c$ also has standard deviation close to one. Joint $Z$ has standard
deviation $1.686$ at B0, consistent with substantial random training bias.
RMS bias, rather than its signed mean alone, captures that dispersion.
These conditional variance comparisons do not estimate the total variance
over repeated training samples or justify ignoring training uncertainty.
The intended asymptotic justification is that standardized training bias
vanishes as all blocks grow.

At B0, the paired joint-minus-sequential coverage difference is
$-15.3$ percentage points (MCSE $1.36$); at B5 it is $0.0$ (MCSE $.40$);
at R5 it is $-.2$ (MCSE $.20$).
At B5 the paired mean diameter difference is $-.000309$; at R5 it is
$-.000147$, based on all 1,000 finite pairs in each cell.
The complete paired table and Monte Carlo errors are in
\texttt{results/paired\_comparisons.csv}. A small width reduction at
large samples does not establish a general efficiency advantage.
Rejection of the fixed false value $.8$ is $89.4\%$ and $96.6\%$
at B0 (joint/sequential), and $100\%$ for both methods thereafter;
this saturated comparison is not a sensitive local-power assessment.

\newpage
\section*{6. Full law, theoretical conditions, and interpretation}
Let $U,Z,Q,C,D\in\{-1,1\}$, $P(U=1)=1/2$, and, conditionally on $U$,
draw $Z,Q,C$ independently with means $.3U,.7U,.6U$. Set
$\E[D\mid U,Z,Q,C]=.3U+.3\{.8Z+.2(ZQ-.21)\}$.
For $Y\in\{-1,0,1\}$, let $P(Y=0\mid D,U)=.2$ and
$P(Y=\pm1\mid D,U)=\{.8\pm(.4D+.2U)\}/2$.
Given $Y,V$, generate the shadow measurement with
$P(H=1\mid Y,V)=.5+.4(1+.2ZQ)Y$ and independently draw
$S$ with $P(S=1\mid Y,V,H)=.1(1+.5Y+.1D)$, where
$V=(Z,Q,C,D)$ and $A=(Z,Q)$.
Latent $U$ and missing outcomes never enter fitting.

The law gives $\E[Y-.4D-C/3\mid A]=0$, shadow exclusion,
and relative observation probabilities in $[.4,1.6]$.
The instrument $Z-(3/7)Q$ satisfies $\E[a\mid C]=0$ and
$\E[aD]=.2184$.
For every dictionary instrument,
$g_a(H,V)=a(A)(H-1/2)/\{.4(1+.2ZQ)\}$ belongs to the
recovery span and satisfies $T^*g_a=aY$.
Thus all critic, bridge, and recovery approximation errors are zero.

Finite-law calculations establish fixed positive nonzero singular values
for the calibration and joint restriction matrices (minimum $.19180107$
and $.15125647$); the bridge cross-moment matrix has minimum singular
value $.45694639$. The coefficient-minimum-norm exact calibrator has
values in $[.57375,2.48538]$, interior to $[0,4]$.
The joint target has nonzero relevance $.00356556$ and positive reference
count-centered variance $.00467319$. These checks establish an attainable
fixed-dimensional specification; they are not empirical estimates.

For the joint procedure, with $M_{\rm tr}\asymp .1n_{\rm tr}$ and
$\delta_n\asymp\sqrt{\log n_E/M_{\rm tr}}$, the stated one-half source
conditions and numerical tolerances give generic sufficient orders
$r_K+r_T+r_W=O_p(\delta_n)$, coefficient errors
$O_p(\sqrt{\delta_n})$, and
$|b_{\widehat\eta}|=O_p(\delta_n^{3/2})$.
Consequently, a sufficient bias condition is
\[
\sqrt{n_E}\left(\frac{\log n_E}{M_{\rm tr}}\right)^{3/4}\to0,
\qquad\text{equivalently}\qquad
\frac{M_{\rm tr}}{n_E^{2/3}\log n_E}\to\infty.
\]
Both allocations satisfy this condition; the corresponding upper orders
are $n_E^{-1/4}(\log n_E)^{3/4}$ and
$n_E^{-7/16}(\log n_E)^{3/4}$. No sharper coefficient rate is inferred
from the objective-gap threshold. Bounded support, fixed positive response
probabilities, stable limiting moments, and vanishing check-failure
probabilities supply the remaining pointwise inference requirements.
Numerical accuracy on a finite grid does not establish asymptotic accuracy
beyond that grid. The detailed derivation is in \texttt{theory\_conditions.tex}.

\textbf{Scientific scope.} The study supplies the previously missing
all-block information sequence for a correctly specified MNAR model.
It supports declining fitted-moment bias and informative large-sample
inference, while documenting worse small-sample joint coverage and large
information requirements. It does not validate arbitrary representation
learning, shrinking response probabilities, weakening instruments,
increasing dictionary dimension, deteriorating shadow strength, or
misspecified recovery. With $\rho$ fixed, labeled and unlabeled information
increase together, so the study does not isolate an unlabeled-only gain.
The earlier adverse MNAR results remain relevant and should stay in the paper.

\newpage
\section*{7. Observed-outcome accounting and reproduction}
\begin{center}\small
\input{tables/label_counts.tex}
\end{center}
All entries are in thousands. The two record-count columns are planned;
the four $\overline M$ columns are realized Monte Carlo mean observed-outcome
counts. Expected counts are $.1n_b$. Both methods share these exact counts.
The raw archive also supplies minima, maxima, and each replication's
observed-outcome ledger. Counts increase in every training and evaluation
block, with the law and response probability fixed.

\textbf{Reproduce from the package directory.}
\begin{verbatim}
python code/run_experiment.py --preflight
python code/run_experiment.py --run --workers 4
python code/analyze_results.py
python code/make_report.py
\end{verbatim}
Install the pinned Python dependencies in \texttt{requirements.txt}.
Building the PDF additionally requires a LaTeX installation with the
packages listed in the report preamble. Existing batch files are reused;
move or remove \texttt{results/confirmatory} to recompute every dataset.
The archived run is frozen and its seed is not a source of independent
pilot replications.

\textbf{Package index.}
\begin{itemize}\setlength{\itemsep}{1pt}
\item \texttt{PROTOCOL.md}, \texttt{protocol\_freeze.json}: pre-execution
design, seed, source hashes, and changes from the historical procedure.
\item \texttt{code/}, \texttt{legacy/}: current wrapper and unchanged
original fitting modules.
\item \texttt{results/replications.csv.gz}: all 22,000 estimator
evaluations, including failed fits and complete confidence sets.
\item \texttt{results/summary.csv}, \texttt{paired\_comparisons.csv}:
all summaries, error diagnostics, paired comparisons, and MCSEs.
\item \texttt{results/validation.json}, \texttt{preflight.json}:
sample accounting and deterministic algebra/numerical checks.
\item \texttt{manuscript\_addition.tex}, \texttt{theory\_conditions.tex},
\texttt{tables/}, \texttt{figures/}: editable integration material.
\end{itemize}
The additions are provided separately for insertion after the existing
MNAR results. No earlier numerical result has been replaced.
\end{document}
'''
(ROOT/'MNAR_Growth_Report.tex').write_text(REPORT)

subprocess.run([sys.executable,str(ROOT/'code/make_figures.py')],check=True,cwd=ROOT)
for _ in range(2):
    r=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','MNAR_Growth_Report.tex'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (ROOT/'results/report_build.log').write_text(r.stdout)
    if r.returncode: raise RuntimeError(r.stdout[-5000:])
print('Created report, manuscript insertion, complete tables and figures.')
