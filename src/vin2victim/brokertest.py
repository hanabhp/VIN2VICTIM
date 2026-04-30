"""S5 BrokerTest: stress-test the pipeline at broker-realistic resolutions.

Two transformations are implemented. Both take a list of traces and return
a list of transformed traces with the same schema, so they can be fed back
into TrajLink and LocPin to measure how each defense degrades the attack.

    1. temporal coarsening: subsample each trace to one point per
       `interval_minutes`. The paper sweeps {1, 5, 15, 30, 60} minutes.
       This models the simplest broker-side mitigation: lower the sampling
       rate. Per the paper, this is inadequate because two points per
       hour still capture spatial distinctiveness.

    2. geo-indistinguishability (Andres et al., CCS 2013): add planar
       Laplace noise calibrated to a privacy parameter epsilon. Smaller
       epsilon means more noise. The paper sweeps epsilon in {1.0, 0.5, 0.1}
       and reports unicity dropping from ~99% to ~78% at epsilon=0.1 on
       T-Drive.

The planar Laplace mechanism is the standard one from the geo-indist paper.
Sampling is via the inverse-CDF method on the radial component plus a
uniform azimuth.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import lambertw

from vin2victim.locpin import EARTH_RADIUS_M
from vin2victim.stats import make_rng

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CoarseningResult:
    """Summary of a temporal-coarsening pass over a dataset."""

    interval_minutes: int
    n_users: int
    n_points_before: int
    n_points_after: int

    @property
    def reduction(self) -> float:
        """Fraction of points removed, in [0, 1]."""
        if self.n_points_before == 0:
            return 0.0
        return 1.0 - self.n_points_after / self.n_points_before


@dataclass(frozen=True)
class GeoIndistResult:
    """Summary of a geo-indistinguishability pass over a dataset."""

    epsilon: float
    n_users: int
    n_points: int
    mean_displacement_m: float


# -----------------------------------------------------------------------------
# Temporal coarsening
# -----------------------------------------------------------------------------

def coarsen_temporal(
    traces: list[pd.DataFrame],
    interval_minutes: int,
) -> tuple[list[pd.DataFrame], CoarseningResult]:
    """Reduce each trace to one point per `interval_minutes` window.

    The first sample within each window is kept; the rest are discarded.
    Window boundaries are aligned to UTC epoch minutes so that two traces
    from the same user are reduced to the same windows.
    """
    if interval_minutes < 1:
        raise ValueError(f"interval_minutes must be >= 1; got {interval_minutes}")

    out: list[pd.DataFrame] = []
    n_before = 0
    n_after = 0
    for trace in traces:
        n_before += len(trace)
        if not len(trace):
            out.append(trace)
            continue
        epoch_min = (trace["timestamp"].astype("int64") // 10**9 // 60).to_numpy()
        bucket = epoch_min // interval_minutes
        # Keep the first row of each bucket
        keep_mask = np.concatenate(([True], bucket[1:] != bucket[:-1]))
        coarse = trace.iloc[keep_mask].reset_index(drop=True)
        out.append(coarse)
        n_after += len(coarse)
    summary = CoarseningResult(
        interval_minutes=interval_minutes,
        n_users=len(traces),
        n_points_before=n_before,
        n_points_after=n_after,
    )
    logger.info(
        "coarsen %d min: %d -> %d points (%.1f%% reduction)",
        interval_minutes, n_before, n_after, 100 * summary.reduction,
    )
    return out, summary


# -----------------------------------------------------------------------------
# Geo-indistinguishability (planar Laplace)
# -----------------------------------------------------------------------------

def add_planar_laplace_noise(
    traces: list[pd.DataFrame],
    epsilon: float,
    *,
    seed: int | None = None,
) -> tuple[list[pd.DataFrame], GeoIndistResult]:
    """Add planar Laplace noise calibrated to `epsilon` (1/m).

    Per Andres, Bordenabe, Chatzikokolakis, and Palamidessi (CCS 2013),
    the planar Laplace distribution has density

        D_eps(r, theta) = (eps^2 / 2*pi) * exp(-eps * r)

    where r is radial distance from the true point. To sample, we draw
    theta ~ Uniform(0, 2*pi) and r from the inverse CDF of the radial
    component, which yields

        r = -(1/eps) * (W_{-1}((p - 1)/e) + 1)

    where `p ~ Uniform(0, 1)` and `W_{-1}` is the lower branch of the
    Lambert W function. We then convert (r, theta) into a small lat/lon
    offset and add it to the original coordinate.

    Smaller `epsilon` means looser privacy guarantee on the algorithm
    side but more noise in metres. By convention the paper reports
    `epsilon` in radians-per-distance; here the units are 1/m for clarity.
    """
    if epsilon <= 0:
        raise ValueError(f"epsilon must be positive; got {epsilon}")
    rng = make_rng(seed)
    out: list[pd.DataFrame] = []
    total_displacement = 0.0
    total_points = 0
    for trace in traces:
        if not len(trace):
            out.append(trace)
            continue
        n = len(trace)
        # Radial distances via inverse-CDF method
        u = rng.uniform(0.0, 1.0, size=n)
        # Lambert W lower-branch input: (u - 1) / e
        w = lambertw((u - 1.0) / math.e, k=-1)
        r = (-1.0 / epsilon) * (np.real(w) + 1.0)  # in metres
        theta = rng.uniform(0.0, 2 * math.pi, size=n)

        # Convert (r metres, theta radians) to delta lat / delta lon
        # using a flat-earth approximation, valid for our 0-300 m noise scale
        d_lat = (r * np.cos(theta)) / EARTH_RADIUS_M  # radians
        # Local longitude scale at each row's latitude
        lat_rad = np.radians(trace["latitude"].to_numpy())
        d_lon = (r * np.sin(theta)) / (EARTH_RADIUS_M * np.cos(lat_rad))

        new = trace.copy()
        new["latitude"] = trace["latitude"].to_numpy() + np.degrees(d_lat)
        new["longitude"] = trace["longitude"].to_numpy() + np.degrees(d_lon)
        out.append(new)

        total_displacement += float(np.sum(np.abs(r)))
        total_points += n

    mean_disp = total_displacement / total_points if total_points else 0.0
    summary = GeoIndistResult(
        epsilon=epsilon,
        n_users=len(traces),
        n_points=total_points,
        mean_displacement_m=mean_disp,
    )
    logger.info(
        "geo-indist eps=%.3f: mean displacement %.0f m over %d points",
        epsilon, mean_disp, total_points,
    )
    return out, summary


# -----------------------------------------------------------------------------
# Spatial cloaking (used in defense evaluation)
# -----------------------------------------------------------------------------

def spatial_cloak(
    traces: list[pd.DataFrame],
    cloak_radius_m: float,
) -> list[pd.DataFrame]:
    """Snap every coordinate to the centre of a `cloak_radius_m` grid cell.

    This is the deterministic cloaking baseline. It does not provide
    differential privacy (it is purely k-anonymity-flavoured) but is a
    useful reference because it is what some commercial brokers actually
    deploy. The paper notes that 500 m cloaking ``renders location-based
    services unusable for navigation,'' which is the tradeoff to highlight.
    """
    if cloak_radius_m <= 0:
        raise ValueError(f"cloak_radius_m must be positive; got {cloak_radius_m}")
    lat_step = cloak_radius_m / EARTH_RADIUS_M  # radians, so we convert
    lat_step_deg = math.degrees(lat_step)
    out: list[pd.DataFrame] = []
    for trace in traces:
        if not len(trace):
            out.append(trace)
            continue
        lat = trace["latitude"].to_numpy()
        lon = trace["longitude"].to_numpy()
        # Longitude step depends on latitude
        lon_step_deg = lat_step_deg / np.cos(np.radians(lat))
        snapped_lat = (np.floor(lat / lat_step_deg) + 0.5) * lat_step_deg
        snapped_lon = (np.floor(lon / lon_step_deg) + 0.5) * lon_step_deg
        new = trace.copy()
        new["latitude"] = snapped_lat
        new["longitude"] = snapped_lon
        out.append(new)
    return out
