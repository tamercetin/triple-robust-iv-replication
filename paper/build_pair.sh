#!/usr/bin/env bash
# Optional local refresh for edits that change numbering. Overleaf does not invoke this script.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/render" "$tmp/maps" PDFs audit
render() {
  latexmk -norc -pdf -pdflatex='pdflatex -no-shell-escape %O %S' \
    -interaction=nonstopmode -halt-on-error -file-line-error \
    "-outdir=$tmp/render" "$1.tex" > "$tmp/$1.console" 2>&1 || {
    tail -60 "$tmp/$1.console" >&2
    return 1
  }
}
stable=0
for pass in 1 2 3 4; do
  render main
  render online_appendix_revised
  python3 tools/refreshrefs.py "$tmp/render" "$tmp/maps"
  if cmp -s "$tmp/maps/mainrefs.tex" mainrefs.tex && cmp -s "$tmp/maps/appendixrefs.tex" appendixrefs.tex; then
    stable=1
    break
  fi
  cp "$tmp/maps/mainrefs.tex" "$tmp/maps/appendixrefs.tex" .
done
if [ "$stable" != 1 ]; then echo 'Label tables did not stabilize.' >&2; exit 1; fi
render technical_note
render replication_index
for doc in main online_appendix_revised technical_note replication_index; do
  if grep -Eiq 'undefined references|undefined citations|(Citation|Reference) .* undefined|multiply.defined labels|duplicate ignored' "$tmp/render/$doc.log"; then
    echo "Unresolved label or destination in $doc.log" >&2; exit 1
  fi
done
(cd "$tmp/render" && texlua "$root/tools/check_pdf_links.lua" main.pdf online_appendix_revised.pdf "$tmp/links.tsv")
cp "$tmp/render/main.pdf" "$tmp/render/online_appendix_revised.pdf" "$tmp/render/technical_note.pdf" "$tmp/render/replication_index.pdf" PDFs/
cp "$tmp/links.tsv" audit/pdf_links.tsv
