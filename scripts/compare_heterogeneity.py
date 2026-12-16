"""Compare all three rerun tables to the archived versions."""
import sys
from pathlib import Path

import pandas as pd

reference, rerun = map(Path, sys.argv[1:])
for name in ("summary.csv", "replications.csv", "population_targets.csv"):
    before = pd.read_csv(reference / name)
    after = pd.read_csv(rerun / name)
    pd.testing.assert_frame_equal(before, after, check_exact=False, rtol=1e-10, atol=1e-12)
    print(f"{name}: {len(after):,} rows match archived values.")
