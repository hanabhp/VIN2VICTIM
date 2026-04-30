"""Tests for vin2victim.schedpredict."""

from __future__ import annotations

import pandas as pd
import pytest

from vin2victim import datasets, locpin, schedpredict


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------

def _home_cluster(lat: float = 40.0, lon: float = 116.4) -> locpin.Cluster:
    return locpin.Cluster(
        user_id="u",
        label="home",
        centroid_lat=lat,
        centroid_lon=lon,
        n_stays=5,
        night_fraction=0.9,
        day_fraction=0.1,
        total_dwell_minutes=600.0,
    )


def _trace_with_daily_departures(
    home: tuple[float, float],
    away: tuple[float, float],
    departure_hour: int,
    n_days: int = 7,
) -> pd.DataFrame:
    """Build a trace where the user leaves home at `departure_hour` every day."""
    rows = []
    for d in range(n_days):
        # Sit at home overnight
        for h in range(0, departure_hour):
            rows.append(("u", pd.Timestamp(f"2024-01-{1+d:02d} {h:02d}:00:00", tz="UTC"),
                         home[0], home[1]))
        # Depart
        rows.append(("u", pd.Timestamp(f"2024-01-{1+d:02d} {departure_hour:02d}:00:00", tz="UTC"),
                     away[0], away[1]))
        # Stay away for the afternoon
        for h in range(departure_hour + 1, 18):
            rows.append(("u", pd.Timestamp(f"2024-01-{1+d:02d} {h:02d}:00:00", tz="UTC"),
                         away[0], away[1]))
        # Return home in evening
        for h in range(18, 24):
            rows.append(("u", pd.Timestamp(f"2024-01-{1+d:02d} {h:02d}:00:00", tz="UTC"),
                         home[0], home[1]))
    return pd.DataFrame(rows, columns=["user_id", "timestamp", "latitude", "longitude"])


# -----------------------------------------------------------------------------
# Departure detection
# -----------------------------------------------------------------------------

class TestFindDepartures:
    def test_regular_commuter_yields_one_departure_per_day(self) -> None:
        trace = _trace_with_daily_departures(
            home=(40.0, 116.4), away=(40.05, 116.45),
            departure_hour=8, n_days=5,
        )
        home = _home_cluster()
        deps = schedpredict.find_departures(trace, home, home_radius_m=500)
        # 5 days, one transition each
        assert len(deps) == 5
        for d in deps:
            assert d.hour == 8

    def test_user_who_never_leaves_home_yields_zero(self) -> None:
        rows = [
            ("u", pd.Timestamp(f"2024-01-01 {h:02d}:00:00", tz="UTC"), 40.0, 116.4)
            for h in range(24)
        ]
        trace = pd.DataFrame(rows, columns=["user_id", "timestamp", "latitude", "longitude"])
        home = _home_cluster()
        deps = schedpredict.find_departures(trace, home)
        assert deps == []

    def test_empty_trace_yields_empty(self) -> None:
        trace = pd.DataFrame(columns=["user_id", "timestamp", "latitude", "longitude"])
        home = _home_cluster()
        assert schedpredict.find_departures(trace, home) == []


# -----------------------------------------------------------------------------
# Predictability
# -----------------------------------------------------------------------------

class TestPredict:
    def test_regular_commuter_is_highly_predictable(self) -> None:
        trace = _trace_with_daily_departures(
            home=(40.0, 116.4), away=(40.05, 116.45),
            departure_hour=8, n_days=7,
        )
        home = _home_cluster()
        pred = schedpredict.predict(trace, home)
        assert pred.has_prediction is True
        assert pred.n_departures == 7
        assert pred.predictability == 1.0

    def test_too_few_departures_returns_no_prediction(self) -> None:
        trace = _trace_with_daily_departures(
            home=(40.0, 116.4), away=(40.05, 116.45),
            departure_hour=8, n_days=2,
        )
        home = _home_cluster()
        pred = schedpredict.predict(trace, home, min_departures=5)
        assert pred.has_prediction is False
        assert pred.predictability == 0.0

    def test_irregular_departures_lower_predictability(self) -> None:
        # Mix early and late departures
        rows = []
        for d, hour in enumerate([6, 9, 14, 7, 11, 8, 16]):
            for h in range(0, hour):
                rows.append(("u", pd.Timestamp(f"2024-01-{1+d:02d} {h:02d}:00:00", tz="UTC"), 40.0, 116.4))
            rows.append(("u", pd.Timestamp(f"2024-01-{1+d:02d} {hour:02d}:00:00", tz="UTC"), 40.1, 116.5))
            for h in range(hour + 1, 24):
                rows.append(("u", pd.Timestamp(f"2024-01-{1+d:02d} {h:02d}:00:00", tz="UTC"), 40.1, 116.5))
        trace = pd.DataFrame(rows, columns=["user_id", "timestamp", "latitude", "longitude"])
        home = _home_cluster()
        pred = schedpredict.predict(trace, home, tolerance_minutes=60)
        assert pred.has_prediction is True
        # With 7 departures spread across many hours, predictability should
        # be modest, well below 1.0
        assert pred.predictability < 0.7

    def test_none_home_raises(self) -> None:
        trace = _trace_with_daily_departures(
            home=(40.0, 116.4), away=(40.05, 116.45), departure_hour=8,
        )
        with pytest.raises(ValueError, match="home_cluster"):
            schedpredict.predict(trace, None)  # type: ignore[arg-type]


# -----------------------------------------------------------------------------
# Yield aggregator
# -----------------------------------------------------------------------------

class TestPredictabilityYield:
    def test_only_users_with_home_contribute(self) -> None:
        traces = [
            _trace_with_daily_departures((40.0, 116.4), (40.05, 116.45), 8, n_days=5),
            _trace_with_daily_departures((40.0, 116.4), (40.05, 116.45), 8, n_days=5),
        ]
        homes = [_home_cluster(), None]
        scores, n_with_home = schedpredict.predictability_yield(traces, homes)
        assert n_with_home == 1
        assert len(scores) == 1
        assert scores[0] == 1.0

    def test_mismatched_lengths_raise(self) -> None:
        traces = [_trace_with_daily_departures((40.0, 116.4), (40.05, 116.45), 8)]
        homes = [_home_cluster(), _home_cluster()]
        with pytest.raises(ValueError, match="same length"):
            schedpredict.predictability_yield(traces, homes)
