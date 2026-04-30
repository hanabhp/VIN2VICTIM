"""Statistical helpers used across the pipeline.

Three things live here. First, Wilson 95% confidence intervals for
binomial proportions, which the paper uses for every cluster-yield and
unicity number. Second, a deterministic RNG factory so that every stage
gets a reproducible seeded `numpy.random.Generator`. Third, a synthetic
"random baseline" trajectory generator that strips driving structure
while preserving population size and resolution; the paper uses this
to argue that the unicity result is not an artifact of small N.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from vin2victim import DEFAULT_SEED


@dataclass(frozen=True)
class WilsonCI:
    """Two-sided Wilson score interval for a binomial proportion.

    The Wilson interval is the recommended default for small-N proportions
    (Agresti and Coull, 1998). Unlike the normal approximation, it stays
    inside [0, 1] and behaves well at the edges (k=0 or k=n).
    """

    point: float        # k / n
    low: float          # lower bound at the chosen confidence level
    high: float         # upper bound
    n: int              # sample size
    k: int              # successes
    confidence: float   # e.g. 0.95


def wilson_ci(k: int, n: int, confidence: float = 0.95) -> WilsonCI:
    """Wilson score CI for k successes out of n trials.

    Parameters
    ----------
    k : int
        Number of successes. Must satisfy 0 <= k <= n.
    n : int
        Number of trials. Must be positive.
    confidence : float
        Two-sided confidence level, default 0.95.

    Returns
    -------
    WilsonCI
    """
    if n <= 0:
        raise ValueError(f"n must be positive; got {n}")
    if k < 0 or k > n:
        raise ValueError(f"k must satisfy 0 <= k <= n; got k={k}, n={n}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1); got {confidence}")
    z = _z_score(confidence)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    low = max(0.0, centre - half)
    high = min(1.0, centre + half)
    # Clamp exactly to bounds when point estimate is at an edge, to avoid
    # 1.0 - 1e-16 surprises in downstream comparisons.
    if k == 0:
        low = 0.0
    if k == n:
        high = 1.0
    return WilsonCI(
        point=p,
        low=low,
        high=high,
        n=n,
        k=k,
        confidence=confidence,
    )


def make_rng(seed: int | None = None) -> np.random.Generator:
    """Return a fresh seeded NumPy Generator.

    Use this everywhere instead of `numpy.random.default_rng()` so that
    runs are reproducible. Passing `None` falls back to the global
    `DEFAULT_SEED`, which respects `VIN2VICTIM_SEED` if set.
    """
    return np.random.default_rng(DEFAULT_SEED if seed is None else seed)


def random_baseline_trace(
    n_points: int,
    *,
    lat_range: tuple[float, float],
    lon_range: tuple[float, float],
    time_range: tuple[pd.Timestamp, pd.Timestamp],
    user_id: str = "rand",
    seed: int | None = None,
) -> pd.DataFrame:
    """Generate a structureless synthetic trajectory.

    Latitude, longitude, and timestamps are sampled uniformly inside the
    given bounds. The output uses the same schema as real datasets so it
    can be fed directly into `trajlink.unicity` for the paper's random
    baseline comparison.
    """
    rng = make_rng(seed)
    lats = rng.uniform(lat_range[0], lat_range[1], size=n_points)
    lons = rng.uniform(lon_range[0], lon_range[1], size=n_points)
    t0, t1 = time_range
    span_seconds = (t1 - t0).total_seconds()
    offsets = rng.uniform(0.0, span_seconds, size=n_points)
    timestamps = pd.to_datetime([t0 + pd.Timedelta(seconds=float(s)) for s in offsets])
    if timestamps.tz is None:
        timestamps = timestamps.tz_localize("UTC")
    df = pd.DataFrame({
        "user_id": [user_id] * n_points,
        "timestamp": timestamps,
        "latitude": lats,
        "longitude": lons,
    })
    return df.sort_values("timestamp").reset_index(drop=True)


def random_baseline_dataset(
    n_users: int,
    n_points_per_user: int,
    *,
    lat_range: tuple[float, float],
    lon_range: tuple[float, float],
    time_range: tuple[pd.Timestamp, pd.Timestamp],
    seed: int | None = None,
) -> list[pd.DataFrame]:
    """Generate a list of structureless traces, one per synthetic user."""
    rng = make_rng(seed)
    traces = []
    for u in range(n_users):
        # Each user gets a derived seed so that calling this with the same
        # top-level seed always produces the same per-user data.
        user_seed = int(rng.integers(0, 2**31 - 1))
        traces.append(random_baseline_trace(
            n_points_per_user,
            lat_range=lat_range,
            lon_range=lon_range,
            time_range=time_range,
            user_id=f"rand_{u:03d}",
            seed=user_seed,
        ))
    return traces


# -----------------------------------------------------------------------------
# Internal
# -----------------------------------------------------------------------------

# Inverse standard-normal CDF at a few common confidence levels. Hardcoded so
# we do not pull scipy into a hot path for a single z-score lookup.
_Z_TABLE: dict[float, float] = {
    0.80: 1.2815515655446004,
    0.90: 1.6448536269514722,
    0.95: 1.959963984540054,
    0.98: 2.3263478740408408,
    0.99: 2.5758293035489004,
}


def _z_score(confidence: float) -> float:
    """Return the two-sided z-score for a given confidence level.

    Common levels are exact; arbitrary levels fall back to scipy.stats.norm
    if it is available, otherwise raise.
    """
    if confidence in _Z_TABLE:
        return _Z_TABLE[confidence]
    try:
        from scipy.stats import norm  # local import to keep stats.py cheap
    except ImportError as exc:  # pragma: no cover
        raise ValueError(
            f"confidence={confidence} requires scipy; "
            f"install scipy or use one of {sorted(_Z_TABLE)}"
        ) from exc
    return float(norm.ppf((1.0 + confidence) / 2.0))
