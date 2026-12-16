#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${1:-verify}" in
  verify)
    (cd "$root" && python3 scripts/check_manifest.py)
    (cd "$root/replication/Triple_IV_Empirical" && python3 verify_claims.py)
    ;;
  heterogeneity)
    src="$root/replication/empirical_archive/heterogeneity"
    temp="$(mktemp -d)"
    trap 'rm -rf "$temp"' EXIT
    cp -R "$src/." "$temp"
    (cd "$temp" && python3 run.py && python3 verify.py)
    python3 "$root/scripts/compare_heterogeneity.py" "$src" "$temp"
    ;;
  paper)
    temp="$(mktemp -d)"
    cp -R "$root/paper/." "$temp/"
    (cd "$temp" && bash build_pair.sh)
    printf 'Rebuilt source snapshot in %s/PDFs (published PDFs unchanged).\n' "$temp"
    ;;
  *)
    echo "Usage: $0 {verify|heterogeneity|paper}" >&2
    exit 2
    ;;
esac
