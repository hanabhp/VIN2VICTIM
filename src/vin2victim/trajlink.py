"""S2 TrajLink: trajectory re-identification via Monte Carlo unicity.

Implements the unicity protocol from de Montjoye, Hidalgo, Verleysen, and
Blondel (Scientific Reports, 2013). Given a set of users with GPS traces,
sample p random spatio-temporal points from one target user's trace,
discretise them into resolution cells of (Delta_s km, Delta_t min), and
count how many other users in the dataset share all p points within the
same cells. If exactly one user matches (the target itself), the target
is uniquely identified.

The estimator runs n_trials Monte Carlo trials per user and reports the
mean unicity rate across all users. Defaults match the paper:
    p = 2, Delta_s = 0.5 km, Delta_t = 60 min, n_trials = 200.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import tqdm

from vin2victim import (
    DEFAULT_DELTA_S_KM,
    DEFAULT_DELTA_T_MIN,
    DEFAULT_MC_TRIALS,
    DEFAULT_SEED,
)
from vin2victim.stats import WilsonCI, make_rng, wilson_ci

logger = logging.getLogger(__name__)

# Approximate kilometers per degree at Beijing's latitude. Good enough at
# the 0.5 km resolution we use; we are not navigating, we are bucketing.
_KM_PER_DEG_LAT = 111.0
_KM_PER_DEG_LON_BEIJING = 85.0  # cos(40 degrees) * 111


@dataclass(frozen=True)
class UnicityResult:
    """Outcome of a unicity experiment.

    Attributes
    ----------
    p : int
        Number of spatio-temporal points sampled per trial.
    delta_s_km : float
        Spatial cell size used.
    delta_t_min : int
        Temporal cell size used.
    n_trials : int
        Monte Carlo trials per user.
    n_users : int
        Total users in the dataset.
    fraction_unique : float
        Mean unicity across all users and trials, in [0, 1].
    ci : WilsonCI
        Wilson 95% CI on the unicity proportion.
    per_user : dict[str, float]
        Per-user unicity rate (averaged over n_trials).
    """

    p: int
    delta_s_km: float
    delta_t_min: int
    n_trials: int
    n_users: int
    fraction_unique: float
    ci: WilsonCI
    per_user: dict[str, float]


def unicity(
    traces: list[pd.DataFrame],
    p: int = 2,
    *,
    delta_s_km: float = DEFAULT_DELTA_S_KM,
    delta_t_min: int = DEFAULT_DELTA_T_MIN,
    n_trials: int = DEFAULT_MC_TRIALS,
    seed: int = DEFAULT_SEED,
    progress: bool = True,
) -> UnicityResult:
    """Estimate the unicity rate for a set of GPS traces.

    Parameters
    ----------
    traces : list of pd.DataFrame
        Each DataFrame holds one user's trace with the standard schema
        `[user_id, timestamp, latitude, longitude]`.
    p : int
        Number of spatio-temporal points to sample per trial. Defaults to 2.
    delta_s_km, delta_t_min : float, int
        Spatial and temporal cell sizes for discretisation.
    n_trials : int
        Number of Monte Carlo trials per user.
    seed : int
        RNG seed for reproducibility.
    progress : bool
        Show a progress bar across users.

    Returns
    -------
    UnicityResult
    """
    if p < 1:
        raise ValueError(f"p must be >= 1; got {p}")
    if not traces:
        raise ValueError("traces must contain at least one user")

    bucketed = [_bucketise(t, delta_s_km, delta_t_min) for t in traces]
    n_users = len(bucketed)
    rng = make_rng(seed)

    # For each user u, run n_trials. In each trial, sample p random rows
    # from u's bucketed trace, then check how many *other* users in the
    # dataset have at least one row matching every sampled bucket. If zero
    # other users match, u is unique in that trial.
    per_user_rates: dict[str, float] = {}
    total_unique = 0
    total_trials = 0

    iterator = enumerate(bucketed)
    if progress:
        iterator = tqdm(list(iterator), desc=f"unicity p={p}", unit="user")

    for u_idx, target in iterator:
        if len(target) < p:
            # Not enough points; skip this user but record zero unicity
            per_user_rates[str(target["user_id"].iloc[0]) if len(target) else f"u{u_idx}"] = 0.0
            continue
        user_id = str(target["user_id"].iloc[0])
        wins = 0
        for _ in range(n_trials):
            sampled_idx = rng.choice(len(target), size=p, replace=False)
            cells = set(zip(
                target.iloc[sampled_idx]["s_cell"].values,
                target.iloc[sampled_idx]["t_cell"].values,
            ))
            unique = True
            for o_idx, other in enumerate(bucketed):
                if o_idx == u_idx:
                    continue
                if _has_all_cells(other, cells):
                    unique = False
                    break
            if unique:
                wins += 1
        rate = wins / n_trials
        per_user_rates[user_id] = rate
        total_unique += wins
        total_trials += n_trials

    if total_trials == 0:
        raise RuntimeError("No user had >= p points; cannot estimate unicity")

    fraction = total_unique / total_trials
    # CI is computed on a per-user-trial basis.
    ci = wilson_ci(total_unique, total_trials)
    return UnicityResult(
        p=p,
        delta_s_km=delta_s_km,
        delta_t_min=delta_t_min,
        n_trials=n_trials,
        n_users=n_users,
        fraction_unique=fraction,
        ci=ci,
        per_user=per_user_rates,
    )


def unicity_curve(
    traces: list[pd.DataFrame],
    p_values: list[int],
    *,
    delta_s_km: float = DEFAULT_DELTA_S_KM,
    delta_t_min: int = DEFAULT_DELTA_T_MIN,
    n_trials: int = DEFAULT_MC_TRIALS,
    seed: int = DEFAULT_SEED,
) -> dict[int, UnicityResult]:
    """Run unicity for several p values and return a {p: UnicityResult} map.

    The paper reports p in {1, 2, 3, 4}. This is a convenience wrapper that
    threads the same seed through each call.
    """
    return {
        p: unicity(
            traces,
            p=p,
            delta_s_km=delta_s_km,
            delta_t_min=delta_t_min,
            n_trials=n_trials,
            seed=seed,
            progress=False,
        )
        for p in p_values
    }


def birthday_bound(
    n_users: int,
    p: int,
    *,
    delta_s_km: float = DEFAULT_DELTA_S_KM,
    grid_cells: int = 4_800,
) -> float:
    """Analytical bound on unicity from a uniform-distribution model.

    Returns the probability that a given user is unique across `p` sampled
    points in a grid of `grid_cells` spatio-temporal cells, against
    `n_users-1` other users assumed to be uniformly distributed:

        Pr[unique] = (1 - grid_cells^(-p))^(n_users - 1)

    This is the textbook formula and assumes spatial-temporal independence,
    which real road networks badly violate. Vehicles are funneled through
    corridors and follow daily commute regularity, both of which compress
    the effective cell count well below the grid size and concentrate
    visits on a small subset of cells. As a result this formula
    overestimates unicity at moderate-to-large `n_users` for small `p`.

    The paper uses a more sophisticated extrapolation that incorporates
    spatial entropy (de Montjoye et al., 2013, eq. 1) which yields the
    94.2% at N=10,000 figure. This function provides only the simpler
    bound; treat its output as a reference, not a substitute for that
    extrapolation.
    """
    if n_users < 1 or p < 1 or grid_cells < 1:
        raise ValueError("n_users, p, grid_cells must all be positive")
    _ = delta_s_km  # accepted for symmetry; grid_cells already encodes it
    return (1.0 - grid_cells ** (-p)) ** (n_users - 1)


# -----------------------------------------------------------------------------
# Internal: discretisation
# -----------------------------------------------------------------------------

def _bucketise(
    trace: pd.DataFrame,
    delta_s_km: float,
    delta_t_min: int,
) -> pd.DataFrame:
    """Add (s_cell, t_cell) columns that hash each row into a resolution cell.

    Spatial cells are an integer (row, col) pair derived from latitude and
    longitude relative to the dataset's bounding box. Temporal cells are
    integer minute-of-epoch buckets.
    """
    if not len(trace):
        return trace.assign(s_cell=pd.Series(dtype=object), t_cell=pd.Series(dtype="int64"))

    lat = trace["latitude"].to_numpy()
    lon = trace["longitude"].to_numpy()
    lat_step = delta_s_km / _KM_PER_DEG_LAT
    lon_step = delta_s_km / _KM_PER_DEG_LON_BEIJING
    s_row = np.floor(lat / lat_step).astype(np.int64)
    s_col = np.floor(lon / lon_step).astype(np.int64)
    s_cell = [f"{r},{c}" for r, c in zip(s_row, s_col)]

    minutes = (trace["timestamp"].astype("int64") // 10**9 // 60).to_numpy()
    t_cell = (minutes // delta_t_min).astype(np.int64)

    out = trace.copy()
    out["s_cell"] = s_cell
    out["t_cell"] = t_cell
    return out


def _has_all_cells(other: pd.DataFrame, cells: set[tuple[str, int]]) -> bool:
    """Return True if `other` contains a row in every (s_cell, t_cell) in `cells`."""
    if not len(other):
        return False
    other_cells = set(zip(other["s_cell"].values, other["t_cell"].values))
    return cells.issubset(other_cells)
