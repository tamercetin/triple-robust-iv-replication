"""Verify all files listed in FILES.sha256, without external dependencies."""
import hashlib
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
rows = (root / "FILES.sha256").read_text(encoding="utf-8").splitlines()
errors = []
for row in rows:
    expected, relative = row.split("  ", 1)
    relpath = Path(relative)
    if relpath.is_absolute() or ".." in relpath.parts:
        raise ValueError(f"Invalid manifest path: {relative}")
    try:
        with (root / relpath).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
    except FileNotFoundError:
        actual = "missing"
    if actual != expected:
        errors.append(relative)
if errors:
    sys.exit("Missing or changed files:\n" + "\n".join(errors))
print(f"Verified {len(rows)} repository file hashes.")
