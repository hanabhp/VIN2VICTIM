#!/usr/bin/env python3
"""Download the three public GPS datasets used by the paper.

Usage
-----
    python scripts/01_download_data.py [--data-dir DIR] [--datasets LIST]

By default this fetches T-Drive, GeoLife, and Porto into ./data/. Each
dataset is downloaded once; subsequent runs are no-ops.

Total download size is roughly 5 GB. The downloader supports retries and
prints clear progress bars. Reviewers running on a slow link can run this
once before the rest of the reproduction.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from vin2victim.datasets import (
    DEFAULT_DATA_DIR,
    URLS,
    _download_and_extract,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Where to store downloaded datasets (default: ./data)",
    )
    ap.add_argument(
        "--datasets",
        type=str,
        default="tdrive,geolife,porto",
        help="Comma-separated list of datasets to fetch",
    )
    ap.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-file progress output",
    )
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger(__name__)

    requested = [s.strip() for s in args.datasets.split(",") if s.strip()]
    unknown = set(requested) - set(URLS)
    if unknown:
        log.error("Unknown datasets requested: %s", sorted(unknown))
        log.error("Valid choices: %s", sorted(URLS))
        return 2

    args.data_dir.mkdir(parents=True, exist_ok=True)
    log.info("Data directory: %s", args.data_dir.resolve())

    for name in requested:
        target = args.data_dir / name
        marker = target / ".extracted"
        if marker.exists():
            log.info("[%s] already present, skipping", name)
            continue
        log.info("[%s] starting download", name)
        try:
            _download_and_extract(name, target)
            marker.touch()
            log.info("[%s] done", name)
        except Exception as exc:
            log.error("[%s] failed: %s", name, exc)
            log.error(
                "If the upstream URL has moved, edit URLS in "
                "src/vin2victim/datasets.py with the current location."
            )
            return 1

    log.info("All requested datasets are available under %s", args.data_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
