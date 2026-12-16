"""Reaggregate the two contrasts in main Section 6.3 from frozen simulation records."""
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1] / "empirical_archive"
PREFIX = "TRIV_Rep_Unified_Paper/stage6/"
CELLS = ("R18", "R06", "R19", "R14", "R13")
METHODS = {"MAR_diagnostic": "MAR", "joint": "Joint", "sequential": "Sequential"}


def archive_rows(archive, member):
    return csv.DictReader(io.StringIO(archive.read(PREFIX + member).decode()))


def confirm_design(cells, first, second, expected_changes):
    labels = {"cell_id", "panel"}
    changes = {key for key in cells[first] if cells[first][key] != cells[second][key]}
    assert changes - labels == expected_changes, (first, second, changes)


def main():
    with ZipFile(ROOT / "original_replication.zip") as archive:
        protocol = "protocols/"
        hashes = json.loads(archive.read(PREFIX + protocol + "MNAR_protocol_hashes.json"))
        for member, digest in hashes.items():
            assert hashlib.sha256(archive.read(PREFIX + protocol + member)).hexdigest() == digest
        cells = {r["cell_id"]: r for r in archive_rows(archive, protocol + "MNAR_cells.csv")}
        confirm_design(cells, "R18", "R06", {"selection"})
        confirm_design(cells, "R06", "R19", {"violation"})
        for other in ("R14", "R13"):
            confirm_design(cells, "R06", other, {"n", "n_weight", "rho"})
        assert [float(cells[c]["selection"]) for c in CELLS] == [0, .5, .5, .5, .5]
        assert [float(cells[c]["violation"]) for c in CELLS] == [0, 0, .15, 0, 0]
        drift = {(r["cell_id"], r["method"]): r for r in
                 archive_rows(archive, "results/mnar_drift_diagnostic.csv")}
        groups = defaultdict(list)
        path = PREFIX + "results/mnar_replications.csv.gz"
        with archive.open(path) as compressed, gzip.open(compressed, "rt") as rows:
            for row in csv.DictReader(rows):
                key = (row["cell_id"], row["method"])
                if key[0] in CELLS and key[1] in METHODS:
                    groups[key].append(row)
    with (ROOT / "extended_results/joint_mnar_methods.csv").open() as f:
        coverage = {(r["cell"], r["method"]): r for r in csv.DictReader(f)}
    with (ROOT / "extended_results/joint_mnar_observed_labels.csv").open() as f:
        labels = {r["cell"]: r for r in csv.DictReader(f)}
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["cell", "method", "replications", "covered", "successful", "covered_success",
                  "records_per_block", "rho", "mean_labels_total", "mean_labels_evaluation",
                  "rms_standardized_bias_success"])
    for cell in CELLS:
        design = cells[cell]
        n, rho = int(design["n"]), float(design["rho"])
        assert int(design["n_weight"]) == n and n * rho == 2000
        for method, display in METHODS.items():
            key = (cell, method)
            rows = groups[key]
            size = int(design["replications"])
            assert size == 1000 and {int(r["rep"]) for r in rows} == set(range(size))
            assert len(rows) == size and all(int(r["records_total"]) == 4*n for r in rows)
            assert all(sum(int(r[k]) for k in ("labels_weight", "labels_joint", "labels_heads",
                                                "labels_evaluation")) == int(r["labels_total"]) for r in rows)
            successful = [r for r in rows if int(r["failed"]) == 0]
            covered = sum(int(r["cover"]) for r in rows)
            covered_success = sum(int(r["cover"]) for r in successful)
            assert covered == size - len(successful) + covered_success
            reported = coverage[(cell, display)]
            assert math.isclose(100 * covered / size, float(reported["coverage_percent"]))
            assert math.isclose(100 * (size-len(successful))/size, float(reported["fallback_percent"]))
            total = mean(int(r["labels_total"]) for r in rows)
            evaluation = mean(int(r["labels_evaluation"]) for r in rows)
            assert abs(total - float(labels[cell]["total_labels"])) <= .05001
            assert abs(evaluation - float(labels[cell]["E_labels"])) <= .05001
            rms_bias = math.sqrt(mean(float(r["standardized_population_drift"])**2 for r in successful))
            assert math.isclose(rms_bias, float(drift[key]["drift_rms"]), rel_tol=1e-9)
            out.writerow([cell, display, size, covered, len(successful), covered_success, n, rho,
                          f"{total:.3f}", f"{evaluation:.3f}", f"{rms_bias:.6f}"])


if __name__ == "__main__":
    main()
