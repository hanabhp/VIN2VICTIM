"""VIN2VICTIM: a four-stage attack pipeline from VIN to physical surveillance.

This package implements the pipeline described in the VehicleSec 2026 short
paper. Each stage lives in its own module and is independently importable:

    from vin2victim import vinresolve, trajlink, locpin, schedpredict, brokertest

The recommended entry points for reviewers are `scripts/02_run_pipeline.py`
and the `make reproduce` target.

Default parameters here match the paper exactly. Changing them will produce
different numbers; the test suite asserts the defaults.
"""

from __future__ import annotations

__version__ = "0.1.0"

# Default pipeline parameters, matching the paper.
# These are read by every stage; do not change unless you know why.
DEFAULT_DELTA_S_KM: float = 0.5          # spatial cell size for unicity
DEFAULT_DELTA_T_MIN: int = 60            # temporal cell size for unicity
DEFAULT_DBSCAN_EPS_M: float = 500.0      # DBSCAN epsilon, meters
DEFAULT_DBSCAN_MIN_SAMPLES: int = 3      # DBSCAN min_samples
DEFAULT_STAY_RADIUS_M: float = 200.0     # stay-point radius
DEFAULT_STAY_DURATION_MIN: int = 10      # minimum stay duration
DEFAULT_NIGHT_HOURS: tuple[int, int] = (20, 6)   # 20:00 - 06:00
DEFAULT_DAY_HOURS: tuple[int, int] = (9, 17)     # 09:00 - 17:00
DEFAULT_MC_TRIALS: int = 200             # Monte Carlo trials for unicity
DEFAULT_SCHED_BIN_MIN: int = 30          # departure-time bin width
DEFAULT_SCHED_TOLERANCE_MIN: int = 60    # +/- tolerance for predictability

# Random seed; respects VIN2VICTIM_SEED if set in the environment.
import os as _os

DEFAULT_SEED: int = int(_os.environ.get("VIN2VICTIM_SEED", "42"))

__all__ = [
    "__version__",
    "DEFAULT_DELTA_S_KM",
    "DEFAULT_DELTA_T_MIN",
    "DEFAULT_DBSCAN_EPS_M",
    "DEFAULT_DBSCAN_MIN_SAMPLES",
    "DEFAULT_STAY_RADIUS_M",
    "DEFAULT_STAY_DURATION_MIN",
    "DEFAULT_NIGHT_HOURS",
    "DEFAULT_DAY_HOURS",
    "DEFAULT_MC_TRIALS",
    "DEFAULT_SCHED_BIN_MIN",
    "DEFAULT_SCHED_TOLERANCE_MIN",
    "DEFAULT_SEED",
]

