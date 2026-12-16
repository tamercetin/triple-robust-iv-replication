PLANNED STUDY — NO NEW MONTE CARLO RESULTS

The confirmatory protocol and 42-cell table are frozen by protocol_hashes.json.
freeze_protocol.py regenerates the exact specification; it does not run experiments.
The archived growing estimator supplies the reference implementation. The next
stage implements and validates comparator adapters, then executes the frozen grid.
Diagnostic seeds and confirmatory seeds are separate. Any required correction
gets a versioned amendment before confirmatory execution. All outcomes, failures,
confidence-set geometries, and actual training/evaluation label counts must be retained.
