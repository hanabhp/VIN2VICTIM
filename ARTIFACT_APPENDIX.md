# Artifact Appendix

## Abstract

This artifact reproduces the four-stage VIN2VICTIM attack pipeline and
the BrokerTest stress-test module reported in the paper. It includes
the complete Python implementation, three public dataset loaders, scripts
that produce Tables 1-2 and Figures 3-4, and a unit test suite. Running
`make reproduce` from a clean checkout downloads ~5 GB of public GPS
data and runs the pipeline end-to-end in roughly 20-30 minutes on a
4-core laptop, with no GPU required.

## Scope

This artifact supports three claims from the paper.

1. **Trajectory re-identification.** Two spatio-temporal points
   uniquely identify 99.1% of T-Drive taxis, 96.0% of Porto taxis,
   and 81.8% of GeoLife users.
2. **Home cluster yield.** LocPin produces a candidate home cluster
   for at least 92% of users in each dataset, with 10 of 11 GeoLife
   home cells inside an OpenStreetMap residential polygon.
3. **Broker-coarsening resilience.** At 60-minute sampling intervals,
   T-Drive unicity remains 97.2% and Porto unicity 93.2%; home cluster
   yield drops by only 9-10 percentage points.

## Contents

- `src/vin2victim/`     core package (eight modules)
- `scripts/`            four runner scripts (download, pipeline, tables, figures)
- `tests/`              pytest suite, no external data required
- `pyproject.toml`      package and dependency manifest
- `Makefile`            entry points for reviewers
- `README.md`           getting-started instructions
- `LICENSE`, `NOTICE`   Apache-2.0 license, dataset attributions

## Hosting

The source code is hosted at https://github.com/hanabhp/VIN2VICTIM and
will be archived at Zenodo upon publication.

## Requirements

- **Hardware.** A laptop or desktop with at least 8 GB RAM, 4 cores,
  and 6 GB free disk space. No GPU.
- **Operating system.** Tested on Ubuntu 22.04 LTS and macOS 14.
  Windows users should run inside WSL2.
- **Software.** Python 3.10, 3.11, or 3.12. The `make install` target
  installs all Python dependencies from `pyproject.toml`. No system
  packages beyond a working Python interpreter are required.
- **Network.** Internet access on first run to download the three
  datasets. Subsequent runs work offline.

## Installation

Extract the artifact archive, then:

```
cd vin2victim
make install
```

For evaluation against the optional functionality and reproducibility
badges, install the developer extras:

```
make install-dev
```

## Experiment workflow

The artifact supports both a one-command reproduction path and a
step-by-step path.

### Major claim 1: trajectory re-identification

```
make download
python scripts/02_run_pipeline.py --stages trajlink
python scripts/03_make_tables.py
```

The relevant rows of `results/tables/table_2_results.csv` should match
the paper's reported unicity values to within +/- 1.5 percentage points.
Estimated time: 5 minutes after data download.

### Major claim 2: home cluster yield

```
python scripts/02_run_pipeline.py --stages locpin --osm-overlap
python scripts/03_make_tables.py
```

The OSM residential overlap pass requires the optional `osm` extras
(install with `make install-dev`). Estimated time: 3 minutes.

### Major claim 3: broker-coarsening resilience

```
python scripts/02_run_pipeline.py --stages brokertest
python scripts/04_make_figures.py
```

Output: `results/figures/figure_4_broker.{png,pdf}` and the
broker-coarsening rows of `results/tables/table_2_results.csv`.
Estimated time: 4 minutes.

### One-command path

```
make reproduce
```

Runs all of the above in sequence. Estimated total time including data
download: 20-30 minutes.

## Evaluation

The artifact passes its own test suite (`make test`) with no external
data. Reviewers can use the test suite to verify code-level correctness
quickly, and the reproduction scripts to verify the paper's numerical
claims.

Numerical reproduction tolerance: numbers in the produced
`table_2_results.csv` should fall within +/- 1.5 percentage points of
the values printed in the paper's Table 2. The Wilson 95% confidence
intervals reported in the paper are wider than this tolerance, so
reproduced numbers should also lie within those intervals.

## Notes

The artifact deliberately does not include any code that connects to a
commercial vehicle data broker. All evaluation runs on public, academic
GPS datasets. Implementing a live-broker connector is outside the scope
of this work and we will not add one.
