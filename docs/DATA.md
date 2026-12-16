# Data access and redistribution

No Criteo or Upjohn source microdata or private feature/label caches are included. Simulation inputs are defined by source code and frozen designs; saved Monte Carlo outputs and archived application aggregates are included. Obtain the original datasets from their providers and follow their terms. Keep downloaded data and derived individual-level records outside the checkout.

## Criteo

Use the Criteo Uplift Prediction release identified in `replication/TRIV_Rep_Unified_Paper/application/download_metadata.json`. The source digest and exact protocols are in `replication/Triple_IV_Empirical/README.md`. For the three-stratum masked comparison, from `replication/Triple_IV_Empirical/real/criteo`:

```sh
python prepare.py --data /absolute/path/to/criteo.csv.gz --cache /absolute/private/cache
python analysis.py --cache /absolute/private/cache --out /tmp/triv-criteo-output both
python verify.py --out /tmp/triv-criteo-output
```

The original wide-dictionary study is separate; see `replication/TRIV_Rep_Unified_Paper/application/README.txt`.

## National JTPA

Obtain the original archive from the [Upjohn National JTPA Study archive](https://www.upjohn.org/data-tools/employment-research-data-center/national-jtpa-study). The expected source digest is in the empirical README. For the held-out offer-ITT comparison, from `replication/Triple_IV_Empirical/real`:

```sh
mkdir -p /tmp/triv-jtpa-output
python jtpa/compare.py /absolute/path/to/Upjohn.zip --out /tmp/triv-jtpa-output
python common_target/check.py /absolute/path/to/Upjohn.zip --out /tmp/triv-jtpa-output/standardized.csv
```

Saved-aggregate verification does not substitute for re-estimation on these original inputs.
