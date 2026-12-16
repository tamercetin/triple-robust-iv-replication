"""Reconstruct only the archive's disjoint row blocks and masked training labels."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "frozen"))
import run_criteo as historical

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    historical.ROOT = args.cache
    historical.prepare(args.data, args.cache)
    actual = json.loads((args.cache / "split_metadata.json").read_text())
    expected = json.loads((root / "frozen/split_metadata.json").read_text())
    for key in ["data_sha256", "split_sha256", "blocks", "selected_training_labels"]:
        assert actual[key] == expected[key], key
