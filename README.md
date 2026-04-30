# VIN2VICTIM

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Conference: VehicleSec 2026](https://img.shields.io/badge/VehicleSec-2026-darkred.svg)](https://www.usenix.org/conference/vehiclesec26)

Reproducible implementation of VIN2VICTIM, a four-stage attack pipeline that
converts a Vehicle Identification Number (VIN) into targeted physical
surveillance using broker-mediated GPS data. This repository accompanies the
short paper presented at the 4th USENIX Symposium on Vehicle Security and
Privacy (VehicleSec 2026).

**Authors**

- Hannaneh B. Pasandi, University of California, Berkeley (`h.pasandi@berkeley.edu`)
- Mohammad Sepahi, Rivian, Inc. and Old Dominion University (`msepa001@odu.edu`)

If you use this code in academic work, please cite the conference paper. See
[`CITATION.cff`](CITATION.cff) for a machine-readable citation.

## What this artifact contains

The four pipeline stages from the paper, implemented as a single Python
package, with scripts that reproduce Tables 1-2 and Figures 3-4:

- **VinResolve** (`src/vin2victim/vinresolve.py`). Decomposes a 17-character
  VIN per 49 CFR Part 565 and computes identity entropy.
- **TrajLink** (`src/vin2victim/trajlink.py`). Monte Carlo unicity over the
  de Montjoye et al. framework on three public GPS datasets.
- **LocPin** (`src/vin2victim/locpin.py`). Stay-point detection followed by
  DBSCAN clustering for home and work inference.
- **SchedPredict** (`src/vin2victim/schedpredict.py`). Modal-bin departure
  prediction with a fixed tolerance window.
- **BrokerTest** (`src/vin2victim/brokertest.py`). Temporal coarsening and
  geo-indistinguishability stress tests.

We claim three things, and only three: that the pipeline runs end-to-end on
the three public datasets named in the paper, that the resulting numbers fall
within the Wilson 95% CIs reported in the paper, and that the same code can
reproduce the figures with no manual editing of values.

## Requirements

- Python 3.10, 3.11, or 3.12
- ~6 GB free disk space for the three datasets
- ~30 minutes wall time for full reproduction on a 4-core laptop
- No GPU required

Tested on Ubuntu 22.04 and macOS 14.

## One-command reproduction

```
make install
make reproduce
```

This installs the package, downloads T-Drive, GeoLife, and Porto, runs the
full pipeline, and writes outputs under `results/`. Expected wall time is
20-30 minutes; most of that is dataset download on first run.

If you prefer step-by-step:

```
make install        # install package
make download       # fetch ~5 GB of public GPS data
make test           # run the unit tests (no datasets needed)
make reproduce      # run the pipeline
```

## Expected outputs

After `make reproduce` completes:

```
results/
  tables/
    table_1_amplifiers.tex     LaTeX source matching paper Table 1
    table_2_results.tex        LaTeX source matching paper Table 2
    table_2_results.csv        same numbers as plain CSV
  figures/
    figure_3_unicity.png       PNG render of paper Figure 3
    figure_3_unicity.pdf       PDF render
    figure_4_broker.png        PNG render of paper Figure 4
    figure_4_broker.pdf        PDF render
  logs/
    run.log                    timing, dataset stats, parameter values
```

The numerical values in `table_2_results.csv` should match the paper's
Table 2 to within roughly +/- 1.5 percentage points. Differences come from
the random seed used for Monte Carlo unicity sampling. The seed is fixed
in `src/vin2victim/trajlink.py` (default 42) so results are deterministic
across runs on the same machine.

## Repository layout

```
vin2victim/
  README.md                 this file
  LICENSE                   Apache-2.0
  NOTICE                    third-party dataset attributions
  pyproject.toml            packaging and dependency manifest
  Makefile                  reviewer-friendly entry points
  ARTIFACT_APPENDIX.md      2-page artifact appendix for the paper
  src/vin2victim/           the package
    vinresolve.py             S1: VIN decode and entropy
    trajlink.py               S2: Monte Carlo unicity
    locpin.py                 S3: stay-points + DBSCAN
    schedpredict.py           S4: departure prediction
    brokertest.py             S5: coarsening, geo-indist
    datasets.py               download and parse three datasets
    osm.py                    residential polygon overlap
    stats.py                  Wilson CIs, baselines
    cli.py                    command-line entry points
  scripts/
    01_download_data.py     fetch all three datasets
    02_run_pipeline.py      run end-to-end pipeline
    03_make_tables.py       regenerate Tables 1 and 2
    04_make_figures.py      regenerate Figures 3 and 4
  tests/                    pytest suite
  data/                     populated by 01_download_data.py
  results/                  populated by reproduction
```

## Datasets

The artifact does not redistribute the datasets. They are downloaded on
first run from their original sources:

- **T-Drive** (Microsoft Research). 10,357 Beijing taxis, 2008. We filter
  to the 18 taxis with the highest one-week trace completeness, as
  described in the paper.
- **GeoLife** (Microsoft Research). 11 personal users in Beijing, multimodal
  GPS, 2007-2012. We use the full subset.
- **Porto** (UCI ML Repository, DOI 10.24432/C55W25). 442 taxis in Porto,
  Portugal, 2013-2014. We sample 50 uniformly at random.

Original citations are listed in `NOTICE`.

## Reproducibility notes

- Random seeds are fixed throughout. The default seed (42) is set in
  `src/vin2victim/stats.py` and propagated to NumPy and Python's `random`
  module. To re-run with a different seed, set `VIN2VICTIM_SEED` in the
  environment before running.
- Default parameters (Delta_s = 0.5 km, Delta_t = 60 min, DBSCAN epsilon
  500 m, min_samples = 3) match the paper. They are defined as constants
  in `src/vin2victim/__init__.py`.
- Monte Carlo unicity uses 200 trials by default. To run a faster smoke
  test, pass `--trials 20` to `scripts/02_run_pipeline.py`.

## Troubleshooting

If `make download` fails with a network error, retry. The downloader caches
partial files and resumes. If a dataset is unavailable upstream (rare), the
script prints a clear message and a fallback URL.

If you see numerical differences larger than +/- 2 percentage points
relative to the paper's Table 2, please check that:

1. The DBSCAN parameters in `results/logs/run.log` match what the paper
   reports.
2. The random seed reported in `run.log` is 42.
3. The dataset row counts in `run.log` match: T-Drive 24,104; GeoLife
   2,037,581; Porto 895,325.

If they match and the numbers still drift, that is a bug. Please contact
the AE chairs.

## License

Apache License 2.0. See `LICENSE` and `NOTICE` for full terms.

## Contact

For questions about this artifact, please open an issue at
[github.com/hanabhp/VIN2VICTIM/issues](https://github.com/hanabhp/VIN2VICTIM/issues),
or contact the authors directly:

- Hannaneh B. Pasandi: `h.pasandi@berkeley.edu`
- Mohammad Sepahi: `msepa001@odu.edu`
