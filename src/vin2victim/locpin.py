"""S3 LocPin: home and work inference via stay-points and DBSCAN.

A stay-point is a maximal contiguous segment of a trace where the vehicle
remains within a radius of `stay_radius_m` metres for at least
`stay_duration_min` minutes. After extracting stay-points, we cluster them
with DBSCAN at `eps_m` metres and `min_samples` points, then label clusters
by hour-of-day:

    home   - largest cluster whose stay-points are mostly during night hours
    work   - largest cluster whose stay-points are mostly during day hours

This is the standard pipeline from Krumm (2007) and Zheng et al. (2009).
The implementation here is intentionally compact and uses scikit-learn's
DBSCAN with the haversine metric so we cluster directly on the sphere
without projecting to a local plane.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from vin2victim import (
    DEFAULT_DAY_HOURS,
    DEFAULT_DBSCAN_EPS_M,
    DEFAULT_DBSCAN_MIN_SAMPLES,
    DEFAULT_NIGHT_HOURS,
    DEFAULT_STAY_DURATION_MIN,
    DEFAULT_STAY_RADIUS_M,
)

logger = logging.getLogger(__name__)

EARTH_RADIUS_M = 6_371_000.0


@dataclass(frozen=True)
class StayPoint:
    """A contiguous dwell segment summarised by its centroid and time span."""

    user_id: str
    latitude: float
    longitude: float
    arrived: pd.Timestamp
    departed: pd.Timestamp
    n_points: int

    @property
    def duration_minutes(self) -> float:
        return (self.departed - self.arrived).total_seconds() / 60.0


@dataclass(frozen=True)
class Cluster:
    """A DBSCAN cluster of stay-points labelled by purpose."""

    user_id: str
    label: str                # "home", "work", or "other"
    centroid_lat: float
    centroid_lon: float
    n_stays: int
    night_fraction: float     # fraction of stays whose hour is in night window
    day_fraction: float       # fraction in day window
    total_dwell_minutes: float


@dataclass(frozen=True)
class InferenceResult:
    """Per-user output of the LocPin pipeline."""

    user_id: str
    n_stay_points: int
    home: Cluster | None
    work: Cluster | None
    all_clusters: list[Cluster]


def extract_stay_points(
    trace: pd.DataFrame,
    *,
    radius_m: float = DEFAULT_STAY_RADIUS_M,
    min_duration_min: int = DEFAULT_STAY_DURATION_MIN,
) -> list[StayPoint]:
    """Extract stay-points from a single user's trace.

    The algorithm is the standard sliding-window approach from Li et al.
    (2008): walk forward through the trace, keeping the longest prefix
    that stays inside a `radius_m` ball around the starting point; if the
    prefix lasts at least `min_duration_min`, emit a stay-point at its
    centroid; resume after the prefix.
    """
    if not len(trace):
        return []
    if "user_id" not in trace.columns:
        raise ValueError("trace must include a 'user_id' column")
    user_id = str(trace["user_id"].iloc[0])

    lats = trace["latitude"].to_numpy()
    lons = trace["longitude"].to_numpy()
    times = trace["timestamp"].to_numpy()
    n = len(trace)
    stays: list[StayPoint] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and _haversine_m(lats[i], lons[i], lats[j], lons[j]) <= radius_m:
            j += 1
        # Window [i, j) all within radius
        duration_min = (
            pd.Timestamp(times[j - 1]) - pd.Timestamp(times[i])
        ).total_seconds() / 60.0
        if duration_min >= min_duration_min and j - i >= 2:
            stays.append(StayPoint(
                user_id=user_id,
                latitude=float(lats[i:j].mean()),
                longitude=float(lons[i:j].mean()),
                arrived=pd.Timestamp(times[i]),
                departed=pd.Timestamp(times[j - 1]),
                n_points=int(j - i),
            ))
            i = j
        else:
            i += 1
    return stays


def cluster_stay_points(
    stays: list[StayPoint],
    *,
    eps_m: float = DEFAULT_DBSCAN_EPS_M,
    min_samples: int = DEFAULT_DBSCAN_MIN_SAMPLES,
    night_hours: tuple[int, int] = DEFAULT_NIGHT_HOURS,
    day_hours: tuple[int, int] = DEFAULT_DAY_HOURS,
) -> list[Cluster]:
    """Cluster a user's stay-points with DBSCAN and label by time-of-day mix.

    DBSCAN is configured with the haversine metric, so `eps` is interpreted
    as a radian arc on the unit sphere. We convert `eps_m` to radians by
    dividing by Earth's radius.
    """
    if not stays:
        return []
    user_id = stays[0].user_id
    coords_rad = np.radians([[s.latitude, s.longitude] for s in stays])
    eps_rad = eps_m / EARTH_RADIUS_M
    db = DBSCAN(
        eps=eps_rad,
        min_samples=min_samples,
        metric="haversine",
    ).fit(coords_rad)
    labels = db.labels_

    clusters: list[Cluster] = []
    for cluster_id in sorted(set(labels) - {-1}):
        members = [s for s, lab in zip(stays, labels, strict=True) if lab == cluster_id]
        lat = float(np.mean([m.latitude for m in members]))
        lon = float(np.mean([m.longitude for m in members]))
        night = sum(1 for m in members if _hour_in_window(m.arrived, night_hours))
        day = sum(1 for m in members if _hour_in_window(m.arrived, day_hours))
        total_dwell = sum(m.duration_minutes for m in members)
        clusters.append(Cluster(
            user_id=user_id,
            label="other",
            centroid_lat=lat,
            centroid_lon=lon,
            n_stays=len(members),
            night_fraction=night / len(members),
            day_fraction=day / len(members),
            total_dwell_minutes=total_dwell,
        ))
    return clusters


def label_clusters(clusters: list[Cluster]) -> list[Cluster]:
    """Assign 'home' to the cluster with the highest night fraction
    (provided night fraction > 0.5) and 'work' to the highest day fraction
    (similarly thresholded). Returns a new list with updated labels.
    """
    if not clusters:
        return []
    labelled: list[Cluster] = list(clusters)

    # Pick home: most night-dominant cluster, breaking ties by total dwell
    home_candidates = [c for c in labelled if c.night_fraction > 0.5]
    if home_candidates:
        home = max(home_candidates, key=lambda c: (c.night_fraction, c.total_dwell_minutes))
        labelled = [_relabel(c, "home") if c is home else c for c in labelled]

    # Pick work from the remaining unlabelled clusters
    work_candidates = [c for c in labelled if c.label == "other" and c.day_fraction > 0.5]
    if work_candidates:
        work = max(work_candidates, key=lambda c: (c.day_fraction, c.total_dwell_minutes))
        labelled = [_relabel(c, "work") if c is work else c for c in labelled]

    return labelled


def infer_home_work(
    trace: pd.DataFrame,
    *,
    stay_radius_m: float = DEFAULT_STAY_RADIUS_M,
    stay_duration_min: int = DEFAULT_STAY_DURATION_MIN,
    eps_m: float = DEFAULT_DBSCAN_EPS_M,
    min_samples: int = DEFAULT_DBSCAN_MIN_SAMPLES,
    night_hours: tuple[int, int] = DEFAULT_NIGHT_HOURS,
    day_hours: tuple[int, int] = DEFAULT_DAY_HOURS,
) -> InferenceResult:
    """Run the full S3 pipeline on a single user's trace.

    Returns an `InferenceResult` containing the home cluster (if any), the
    work cluster (if any), and all detected clusters. Either field can be
    `None` if no cluster met the night- or day-dominance threshold.
    """
    if not len(trace):
        return InferenceResult(user_id="", n_stay_points=0, home=None, work=None, all_clusters=[])
    user_id = str(trace["user_id"].iloc[0])
    stays = extract_stay_points(
        trace, radius_m=stay_radius_m, min_duration_min=stay_duration_min,
    )
    if not stays:
        return InferenceResult(user_id=user_id, n_stay_points=0, home=None, work=None, all_clusters=[])
    clusters = cluster_stay_points(
        stays, eps_m=eps_m, min_samples=min_samples,
        night_hours=night_hours, day_hours=day_hours,
    )
    labelled = label_clusters(clusters)
    home = next((c for c in labelled if c.label == "home"), None)
    work = next((c for c in labelled if c.label == "work"), None)
    return InferenceResult(
        user_id=user_id,
        n_stay_points=len(stays),
        home=home,
        work=work,
        all_clusters=labelled,
    )


def cluster_yield(
    traces: list[pd.DataFrame],
    *,
    kind: str = "home",
    **kwargs,
) -> tuple[int, int]:
    """Return (k, n): how many of `n` traces produced a cluster of `kind`.

    `kind` must be 'home' or 'work'. Pair the result with `wilson_ci(k, n)`
    to get the paper's reported intervals.
    """
    if kind not in ("home", "work"):
        raise ValueError(f"kind must be 'home' or 'work'; got {kind!r}")
    n = len(traces)
    k = 0
    for trace in traces:
        result = infer_home_work(trace, **kwargs)
        c = result.home if kind == "home" else result.work
        if c is not None:
            k += 1
    return k, n


# -----------------------------------------------------------------------------
# Internal
# -----------------------------------------------------------------------------

def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two WGS84 points."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def _hour_in_window(ts: pd.Timestamp, window: tuple[int, int]) -> bool:
    """Return True if `ts.hour` lies inside the (start, end) window.

    Windows that wrap midnight (e.g. (20, 6) for 20:00 to 06:00) are
    handled by inverting the comparison.
    """
    start, end = window
    h = ts.hour
    if start <= end:
        return start <= h < end
    return h >= start or h < end


def _relabel(c: Cluster, new_label: str) -> Cluster:
    return Cluster(
        user_id=c.user_id,
        label=new_label,
        centroid_lat=c.centroid_lat,
        centroid_lon=c.centroid_lon,
        n_stays=c.n_stays,
        night_fraction=c.night_fraction,
        day_fraction=c.day_fraction,
        total_dwell_minutes=c.total_dwell_minutes,
    )
