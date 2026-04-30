"""S4 SchedPredict: predict departure-from-home windows.

Given a user's trace and an inferred home location, identify departures
(transitions away from the home cluster), bin them into 30-minute slots
of the day, and select the modal slot. Predictability is the fraction
of actual departures whose time falls within +/- 60 minutes of the modal
slot's centre.

The result is a single per-user score in [0, 1] interpreted as a
"how regular is this person's morning routine" measure. Real commuters
score high, taxi drivers score low, GeoLife users land in between.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vin2victim import (
    DEFAULT_SCHED_BIN_MIN,
    DEFAULT_SCHED_TOLERANCE_MIN,
)
from vin2victim.locpin import Cluster, _haversine_m

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SchedPrediction:
    """Output of the SchedPredict stage for a single user."""

    user_id: str
    n_departures: int
    modal_bin_start_min: int          # minute-of-day at start of modal bin
    bin_width_min: int                # bin width that was used
    tolerance_min: int                # +/- tolerance for predictability
    predictability: float             # fraction of departures inside tolerance
    has_prediction: bool              # False if too few departures observed


def find_departures(
    trace: pd.DataFrame,
    home: Cluster,
    *,
    home_radius_m: float = 500.0,
    min_gap_minutes: int = 60,
) -> list[pd.Timestamp]:
    """Return timestamps of departures from the home cluster.

    A departure is the first GPS sample after a contiguous "at home" run
    that crosses the home-radius boundary. Two consecutive departures
    must be separated by at least `min_gap_minutes` to avoid counting
    GPS jitter as multiple departures.
    """
    if not len(trace):
        return []
    lats = trace["latitude"].to_numpy()
    lons = trace["longitude"].to_numpy()
    times = trace["timestamp"].to_numpy()

    # Boolean array: True at samples within the home radius.
    at_home = np.array([
        _haversine_m(home.centroid_lat, home.centroid_lon, float(lats[i]), float(lons[i]))
        <= home_radius_m
        for i in range(len(trace))
    ])
    departures: list[pd.Timestamp] = []
    last_departure: pd.Timestamp | None = None
    for i in range(1, len(trace)):
        if at_home[i - 1] and not at_home[i]:
            t = pd.Timestamp(times[i])
            if last_departure is None or (t - last_departure).total_seconds() >= min_gap_minutes * 60:
                departures.append(t)
                last_departure = t
    return departures


def predict(
    trace: pd.DataFrame,
    home_cluster: Cluster,
    *,
    bin_minutes: int = DEFAULT_SCHED_BIN_MIN,
    tolerance_minutes: int = DEFAULT_SCHED_TOLERANCE_MIN,
    home_radius_m: float = 500.0,
    min_departures: int = 3,
) -> SchedPrediction:
    """Predict the user's modal departure-from-home window.

    Parameters
    ----------
    trace : pd.DataFrame
        Standard-schema trace.
    home_cluster : Cluster
        The home cluster from `locpin.infer_home_work`.
    bin_minutes : int
        Width of the time-of-day histogram bin. Default 30 (paper).
    tolerance_minutes : int
        +/- tolerance for predictability. Default 60 (paper).
    home_radius_m : float
        Radius for the "at home" test.
    min_departures : int
        Below this count, we report `has_prediction=False`. Modal-bin
        statistics on tiny samples are meaningless.
    """
    if home_cluster is None:
        raise ValueError("home_cluster must not be None")
    user_id = str(trace["user_id"].iloc[0]) if len(trace) else ""

    departures = find_departures(
        trace, home_cluster, home_radius_m=home_radius_m,
    )
    n = len(departures)
    if n < min_departures:
        return SchedPrediction(
            user_id=user_id,
            n_departures=n,
            modal_bin_start_min=0,
            bin_width_min=bin_minutes,
            tolerance_min=tolerance_minutes,
            predictability=0.0,
            has_prediction=False,
        )

    minutes_of_day = np.array([d.hour * 60 + d.minute for d in departures])
    bin_indices = (minutes_of_day // bin_minutes).astype(np.int64)
    counts = np.bincount(bin_indices)
    modal_bin = int(np.argmax(counts))
    modal_centre = modal_bin * bin_minutes + bin_minutes // 2

    within = np.sum(np.abs(minutes_of_day - modal_centre) <= tolerance_minutes)
    return SchedPrediction(
        user_id=user_id,
        n_departures=n,
        modal_bin_start_min=modal_bin * bin_minutes,
        bin_width_min=bin_minutes,
        tolerance_min=tolerance_minutes,
        predictability=float(within) / n,
        has_prediction=True,
    )


def predictability_yield(
    traces: list[pd.DataFrame],
    homes: list[Cluster | None],
    **kwargs,
) -> tuple[list[float], int]:
    """Return (per_user_predictability, n_with_home).

    `homes` must align with `traces`. Users with `home is None` contribute
    nothing to the average. Users with too few departures contribute 0.
    """
    if len(traces) != len(homes):
        raise ValueError("traces and homes must have the same length")
    scores: list[float] = []
    n_with_home = 0
    for trace, home in zip(traces, homes, strict=True):
        if home is None:
            continue
        n_with_home += 1
        pred = predict(trace, home, **kwargs)
        scores.append(pred.predictability)
    return scores, n_with_home
