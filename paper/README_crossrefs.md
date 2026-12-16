# Cross-document references

Each document imports the companion's label information from an ordinary TeX input. The references in the paper use their original LaTeX keys. Hyperref uses source labels to name PDF destinations. Multiple labels at one location link to the same destination. This avoids dependence on the automatic equation or theorem destination format of the TeX installation.

The supplied `mainrefs.tex` and `appendixrefs.tex` match this edition. They also work when only one document is compiled and Overleaf calls the result `output.pdf`. If you change numbering, page references, or labels, run `bash build_pair.sh` in a local copy with pdfLaTeX, BibTeX, latexmk, Python 3 and texlua. It rebuilds the pair, refreshes both maps, builds the optional note, checks the links, and puts all three PDFs in `PDFs/`. Upload the two refreshed reference tables alongside edited sources before rebuilding separately in Overleaf.

To check the hyperlinks in downloaded PDFs, place them under their supplied names in one folder, change to that folder, and run `texlua /path/to/tools/check_pdf_links.lua main.pdf online_appendix_revised.pdf links.tsv`. The audit lists each source page, companion filename, destination name and target page. Remote PDF links require a desktop reader with local file links enabled.
