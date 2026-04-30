"""Download and parse the three public GPS datasets the paper evaluates on.

The three sources have very different formats. T-Drive ships one CSV per
taxi, GeoLife ships GPS-PLT trajectories per user, Porto ships a single
CSV with one row per trip. This module hides those differences behind a
uniform schema:

    a Trace is a pandas DataFrame with columns
        user_id   str    stable identifier within the source dataset
        timestamp pd.Timestamp (UTC, tz-aware)
        latitude  float  degrees, WGS84
        longitude float  degrees, WGS84

    a Dataset is a list of Trace objects plus a name string.

We do not redistribute the datasets. The downloaders fetch from the
original sources documented in NOTICE. Each dataset is cached under
data/<name>/ on first run; subsequent runs read from cache.

The paper uses these subsets:
    T-Drive: 18 taxis (highest one-week trace completeness)
    GeoLife: all 11 users with multimodal traces
    Porto:   50 taxis sampled uniformly from 442
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import os
import random
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from vin2victim import DEFAULT_SEED

logger = logging.getLogger(__name__)

# Where datasets live by default. Overridable via VIN2VICTIM_DATA_DIR.
DEFAULT_DATA_DIR = Path(
    os.environ.get("VIN2VICTIM_DATA_DIR", Path(__file__).resolve().parents[2] / "data")
)

# Source URLs. These are the canonical download locations cited in NOTICE.
# They occasionally change; if you see a 404, check the project README for
# the current fallback.
URLS = {
    "tdrive": "https://www.microsoft.com/en-us/research/wp-content/uploads/2014/10/T-drive%20Taxi%20Trajectories.zip",
    "geolife": "https://download.microsoft.com/download/F/4/8/F4894AA5-FDBC-481E-9285-D5F8C4C4F039/Geolife%20Trajectories%201.3.zip",
    "porto":  "https://archive.ics.uci.edu/static/public/339/taxi+service+trajectory+prediction+challenge+ecml+pkdd+2015.zip",
}

# Subset sizes used by the paper.
TDRIVE_TAXIS_USED = 18
GEOLIFE_USERS_USED = 11
PORTO_TAXIS_USED = 50


@dataclass
class Dataset:
    """A list of per-user GPS traces under a uniform schema."""

    name: str
    traces: list[pd.DataFrame]

    @property
    def n_users(self) -> int:
        return len(self.traces)

    @property
    def n_points(self) -> int:
        return sum(len(t) for t in self.traces)

    def summary(self) -> dict[str, object]:
        return {
            "name": self.name,
            "n_users": self.n_users,
            "n_points": self.n_points,
            "min_time": min((t["timestamp"].min() for t in self.traces if len(t)), default=None),
            "max_time": max((t["timestamp"].max() for t in self.traces if len(t)), default=None),
        }


# -----------------------------------------------------------------------------
# Public entry points
# -----------------------------------------------------------------------------

def load_tdrive(
    data_dir: Path = DEFAULT_DATA_DIR,
    n_taxis: int = TDRIVE_TAXIS_USED,
    seed: int = DEFAULT_SEED,
) -> Dataset:
    """Load the T-Drive subset: top-N most complete one-week traces.

    The original release contains 10,357 Beijing taxis sampled over one
    week in February 2008. Many traces are sparse or have multi-hour gaps.
    The paper restricts the analysis to the 18 taxis with the most points.
    """
    raw = data_dir / "tdrive" / "release"
    if not raw.exists():
        _download_and_extract("tdrive", data_dir / "tdrive")
        raw = _locate_tdrive_root(data_dir / "tdrive")
    files = sorted(p for p in raw.rglob("*.txt") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No T-Drive .txt files under {raw}")

    logger.info("Reading %d T-Drive trace files", len(files))
    counts = []
    for fp in tqdm(files, desc="T-Drive scan", unit="taxi"):
        n = sum(1 for _ in fp.open("r", encoding="utf-8", errors="ignore"))
        counts.append((fp, n))
    counts.sort(key=lambda x: x[1], reverse=True)
    selected = [fp for fp, _ in counts[:n_taxis]]

    traces: list[pd.DataFrame] = []
    for fp in selected:
        df = _parse_tdrive_file(fp)
        if len(df):
            traces.append(df)
    if len(traces) < n_taxis:
        logger.warning(
            "Requested %d T-Drive taxis but only %d had non-empty traces",
            n_taxis, len(traces),
        )
    _ = seed  # accepted for API symmetry; selection is deterministic by count
    return Dataset(name="T-Drive", traces=traces)


def load_geolife(
    data_dir: Path = DEFAULT_DATA_DIR,
    n_users: int = GEOLIFE_USERS_USED,
) -> Dataset:
    """Load the GeoLife subset: 11 users with multimodal traces.

    The original GeoLife release lists transportation-mode labels for a
    subset of users in `labels.txt`. Those users span pedestrian, transit,
    and personal-vehicle modes, which is the regime the paper cares about.
    """
    raw = data_dir / "geolife"
    plt_root = raw / "Geolife Trajectories 1.3" / "Data"
    if not plt_root.exists():
        _download_and_extract("geolife", raw)
        plt_root = _locate_geolife_root(raw)

    candidates = []
    for user_dir in sorted(plt_root.iterdir()):
        if not user_dir.is_dir():
            continue
        labels = user_dir / "labels.txt"
        if labels.exists():
            candidates.append(user_dir)
    if not candidates:
        # Fallback: take first n_users directories with .plt files
        candidates = [
            d for d in sorted(plt_root.iterdir())
            if d.is_dir() and any(d.glob("Trajectory/*.plt"))
        ]

    selected = candidates[:n_users]
    traces: list[pd.DataFrame] = []
    for user_dir in tqdm(selected, desc="GeoLife parse", unit="user"):
        df = _parse_geolife_user(user_dir)
        if len(df):
            traces.append(df)
    return Dataset(name="GeoLife", traces=traces)


def load_porto(
    data_dir: Path = DEFAULT_DATA_DIR,
    n_taxis: int = PORTO_TAXIS_USED,
    seed: int = DEFAULT_SEED,
) -> Dataset:
    """Load the Porto subset: 50 taxis sampled uniformly from 442.

    The original release is one CSV with ~1.7M trips. We aggregate by
    taxi (`TAXI_ID`) over 14 contiguous days, then sample 50 taxi IDs
    uniformly with the configured seed.
    """
    raw = data_dir / "porto"
    csv_path = raw / "train.csv"
    if not csv_path.exists():
        _download_and_extract("porto", raw)
        csv_path = _locate_porto_csv(raw)

    logger.info("Reading Porto CSV: %s", csv_path)
    df = pd.read_csv(csv_path, usecols=["TAXI_ID", "TIMESTAMP", "POLYLINE"])
    df = df.dropna(subset=["POLYLINE"])
    df = df[df["POLYLINE"] != "[]"]

    rng = random.Random(seed)
    all_taxis = sorted(df["TAXI_ID"].unique().tolist())
    if len(all_taxis) <= n_taxis:
        sampled = all_taxis
    else:
        sampled = rng.sample(all_taxis, n_taxis)

    # Restrict to a 14-day contiguous window starting at the dataset's
    # first timestamp, matching the paper.
    df["start_dt"] = pd.to_datetime(df["TIMESTAMP"], unit="s", utc=True)
    start = df["start_dt"].min()
    end = start + pd.Timedelta(days=14)
    df = df[(df["start_dt"] >= start) & (df["start_dt"] < end)]
    df = df[df["TAXI_ID"].isin(sampled)]

    traces: list[pd.DataFrame] = []
    for taxi_id, group in tqdm(df.groupby("TAXI_ID"), desc="Porto parse", unit="taxi"):
        rows = []
        for _, trip in group.iterrows():
            t0 = trip["start_dt"]
            try:
                points = json.loads(trip["POLYLINE"])
            except json.JSONDecodeError:
                continue
            for k, (lon, lat) in enumerate(points):
                rows.append((str(taxi_id), t0 + pd.Timedelta(seconds=15 * k), lat, lon))
        if not rows:
            continue
        trace = pd.DataFrame(rows, columns=["user_id", "timestamp", "latitude", "longitude"])
        trace = trace.sort_values("timestamp").reset_index(drop=True)
        traces.append(trace)
    return Dataset(name="Porto", traces=traces)


# -----------------------------------------------------------------------------
# Synthetic generator (test fixture; no network required)
# -----------------------------------------------------------------------------

def synthetic_dataset(
    n_users: int = 10,
    n_points_per_user: int = 200,
    seed: int = DEFAULT_SEED,
    name: str = "Synthetic",
) -> Dataset:
    """Generate a small synthetic dataset for testing without real data.

    Each user gets a random home and work location and a noisy commute
    pattern. Trace coverage spans 14 days at 15-minute intervals.
    """
    rng = np.random.default_rng(seed)
    base_lat, base_lon = 39.9, 116.4  # Beijing-ish, not meaningful
    traces: list[pd.DataFrame] = []
    start = pd.Timestamp("2024-01-01", tz="UTC")
    for u in range(n_users):
        home = (base_lat + rng.normal(0, 0.05), base_lon + rng.normal(0, 0.05))
        work = (base_lat + rng.normal(0, 0.05), base_lon + rng.normal(0, 0.05))
        rows = []
        for k in range(n_points_per_user):
            t = start + pd.Timedelta(minutes=15 * k)
            hour = t.hour
            if 7 <= hour < 18:
                anchor = work
            else:
                anchor = home
            lat = anchor[0] + rng.normal(0, 0.001)
            lon = anchor[1] + rng.normal(0, 0.001)
            rows.append((f"user_{u:03d}", t, lat, lon))
        traces.append(pd.DataFrame(rows, columns=["user_id", "timestamp", "latitude", "longitude"]))
    return Dataset(name=name, traces=traces)


# -----------------------------------------------------------------------------
# Internal: download, extract, parse
# -----------------------------------------------------------------------------

def _download_and_extract(name: str, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    url = URLS[name]
    archive_path = target / "archive.zip"
    if not archive_path.exists():
        logger.info("Downloading %s from %s", name, url)
        _download_file(url, archive_path)
    logger.info("Extracting %s archive", name)
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(target)


def _download_file(url: str, dest: Path) -> None:
    """Stream a file to disk with a progress bar."""
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def _locate_tdrive_root(base: Path) -> Path:
    """Find the directory that holds the per-taxi .txt files after extract."""
    for candidate in [base / "release", base / "T-drive Taxi Trajectories", base]:
        if candidate.exists() and any(candidate.rglob("*.txt")):
            return candidate
    raise FileNotFoundError(f"Cannot locate T-Drive .txt files under {base}")


def _locate_geolife_root(base: Path) -> Path:
    for candidate in [
        base / "Geolife Trajectories 1.3" / "Data",
        base / "Data",
    ]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Cannot locate GeoLife Data/ directory under {base}")


def _locate_porto_csv(base: Path) -> Path:
    for candidate in [base / "train.csv", base / "train.csv.zip"]:
        if candidate.exists():
            if candidate.suffix == ".zip":
                with zipfile.ZipFile(candidate) as zf:
                    zf.extractall(base)
                return base / "train.csv"
            return candidate
    raise FileNotFoundError(f"Cannot locate Porto train.csv under {base}")


def _parse_tdrive_file(path: Path) -> pd.DataFrame:
    """Parse one T-Drive taxi file: 'taxi_id,date,longitude,latitude'."""
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for parts in reader:
            if len(parts) != 4:
                continue
            taxi_id, ts, lon, lat = parts
            try:
                rows.append((
                    str(taxi_id),
                    pd.to_datetime(ts, utc=True),
                    float(lat),
                    float(lon),
                ))
            except (ValueError, pd.errors.OutOfBoundsDatetime):
                continue
    if not rows:
        return pd.DataFrame(columns=["user_id", "timestamp", "latitude", "longitude"])
    df = pd.DataFrame(rows, columns=["user_id", "timestamp", "latitude", "longitude"])
    return df.sort_values("timestamp").reset_index(drop=True)


def _parse_geolife_user(user_dir: Path) -> pd.DataFrame:
    """Parse all .plt files for a GeoLife user.

    PLT format: 6 header lines, then `lat,lon,0,altitude,date_excel,date,time`.
    """
    user_id = user_dir.name
    files = sorted((user_dir / "Trajectory").glob("*.plt"))
    rows = []
    for fp in files:
        with fp.open("r", encoding="utf-8", errors="ignore") as f:
            for _ in range(6):
                f.readline()
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 7:
                    continue
                try:
                    lat = float(parts[0])
                    lon = float(parts[1])
                    ts = pd.to_datetime(f"{parts[5]} {parts[6]}", utc=True)
                except (ValueError, pd.errors.OutOfBoundsDatetime):
                    continue
                rows.append((user_id, ts, lat, lon))
    if not rows:
        return pd.DataFrame(columns=["user_id", "timestamp", "latitude", "longitude"])
    df = pd.DataFrame(rows, columns=["user_id", "timestamp", "latitude", "longitude"])
    return df.sort_values("timestamp").reset_index(drop=True)


def _safe_unzip(archive: Path, target: Path) -> None:
    """Extract `archive` into `target`, removing any prior content."""
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)
