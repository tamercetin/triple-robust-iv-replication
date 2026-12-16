# Triple-Robust IV

Code and replication materials for **Triple-Robust Instrumental-Variable Estimation with High-Dimensional Proxies and Selectively Observed Outcomes** by Tamer Cetin.

When outcomes are observed for only a subset of the sample, a stronger first stage can make the instrument-weighted outcome moment harder to recover. The paper studies instrument choice and outcome recovery together. This repository provides the code, data-access instructions, and reference outputs for the paper's simulations and empirical applications.

[Manuscript (69 pages)](paper/PDFs/main.pdf) · [Online appendix (116 pages)](paper/PDFs/online_appendix_revised.pdf) · [Technical note](paper/PDFs/technical_note.pdf) · [Replication index](replication/REPLICATION_INDEX.md)

The [data, code availability, and AI-use declaration](paper/Triple_IV_Declarations.tex) accompanies the manuscript.

## Installation

Clone or extract the repository, then run from its root. Use Python 3.12 and Bash. For fresh simulations, install the pinned dependencies in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

The archive check below uses only the Python standard library and does not require installation.

## Quick start

```sh
bash scripts/replicate.sh verify
```

This checks the repository file hashes and audits the saved results used in the empirical addendum. It does not re-estimate the applications from source data.

To **reproduce a result from scratch** without any external data, run the §6.4 synthetic experiment:

```sh
bash scripts/replicate.sh heterogeneity
```

The runner uses a temporary copy and compares 2,000 draws (12,000 method-by-design rows), summary statistics, and population targets against the archived output. One result to look for: in the interaction design at heterogeneity level 0.2, the IV moment targets about **0.720**, while the ATE is **0.400**. The two numbers illustrate why the IV target should not be read as the ATE under heterogeneity.

## Reproduce the paper

| What you want | Where to start |
| --- | --- |
| MAR and MNAR simulations, tables, and figures | [Reproduction guide](docs/REPRODUCE.md) and [replication index](replication/REPLICATION_INDEX.md) |
| Criteo and National JTPA applications | [Data access and commands](docs/DATA.md) and [empirical claim ledger](replication/Triple_IV_Empirical/CLAIMS.csv) |
| Build the supplied LaTeX source snapshot in a scratch directory | `bash scripts/replicate.sh paper` (TeX Live with pdfLaTeX, BibTeX, Latexmk and texlua) |
| What has been checked or rerun | [Validation record](docs/VALIDATION.md) |

Third-party source microdata are not distributed here. The linked 69-page manuscript and 116-page online appendix are the author-supplied reading PDFs. The LaTeX files are from the companion source archive, which contains a different 72/115-page build. The empirical code, data-access instructions, and stored outputs are from the separate replication companion. No open-source license or permission to redistribute third-party data is granted by this snapshot.
