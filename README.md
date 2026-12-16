# Triple-Robust Instrumental-Variable Estimation
## Replication package

This repository accompanies the Journal of Econometrics manuscript on high-dimensional proxies and selectively observed outcomes. It contains the manuscript and online-appendix source, saved PDFs, simulation code, frozen settings and seeds, figure inputs, empirical application code, and archived results. It is a **working private snapshot** assembled from the December 6 manuscript and final replication archives; it has not been matched to a journal-platform upload receipt or designated the version of record.

### Start here

| Task | Command or location |
| --- | --- |
| Read the paper and appendix | [Manuscript](paper/PDFs/main.pdf) · [Online appendix](paper/PDFs/online_appendix_revised.pdf) · [Technical note](paper/PDFs/technical_note.pdf) |
| Verify repository file integrity and reaggregate archived evidence, without microdata | `bash scripts/replicate.sh verify` (Python standard library) |
| Rerun the full 2,000-draw heterogeneity simulation and compare its output with the archive | `python3 -m pip install -r requirements.txt`, then `bash scripts/replicate.sh heterogeneity` |
| Build the manuscript, appendix, and technical note from LaTeX | `bash scripts/replicate.sh paper` (TeX Live with pdfLaTeX, BibTeX, Latexmk and texlua) |
| Trace a table or finding to its code and protocol | [Reproduction guide](docs/REPRODUCE.md) · [Companion index](replication/REPLICATION_INDEX.md) · [Empirical claim ledger](replication/Triple_IV_Empirical/CLAIMS.csv) |
| Rerun Criteo or National JTPA from raw inputs | [Data access and commands](docs/DATA.md) |

The verification command checks archived outputs; it is **not** a fresh run of all estimators or simulations. The heterogeneity command runs the original script in an isolated temporary working copy and leaves the archive unchanged. See [validation](docs/VALIDATION.md) for the tests performed and their scope.

The manuscript and replication authors retain their rights. No open-source license or permission to redistribute third-party data is granted by this snapshot.
