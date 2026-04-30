"""Tests for vin2victim.locpin."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vin2victim import datasets, locpin


# -----------------------------------------------------------------------------
# Fixture helpers
# -----------------------------------------------------------------------------

def _build_trace(
    user_id: str,
    points: list[tuple[float, float, str]],
) -> pd.DataFrame:
    """points: list of (lat, lon, ISO-timestamp)."""
    rows = [
        (user_id, pd.Timestamp(t, tz="UTC"), lat, lon)
        for lat, lon, t in points
    ]
    return pd.DataFrame(rows, columns=["user_id", "timestamp", "latitude", "longitude"])


# -----------------------------------------------------------------------------
# Stay-point extraction
# -----------------------------------------------------------------------------

class TestExtractStayPoints:
    def test_empty_trace_returns_empty(self) -> None:
        empty = pd.DataFrame(columns=["user_id", "timestamp", "latitude", "longitude"])
        assert locpin.extract_stay_points(empty) == []

    def test_single_stationary_dwell(self) -> None:
        trace = _build_trace("u", [
            (40.0, 116.4, "2024-01-01 22:00:00"),
            (40.0001, 116.4, "2024-01-01 22:15:00"),
            (40.0, 116.4001, "2024-01-01 22:30:00"),
            (40.0, 116.4, "2024-01-01 22:45:00"),
        ])
        stays = locpin.extract_stay_points(trace, radius_m=200, min_duration_min=10)
        assert len(stays) == 1
        s = stays[0]
        assert s.user_id == "u"
        assert s.duration_minutes >= 30.0
        assert s.n_points == 4

    def test_short_dwell_below_threshold_skipped(self) -> None:
        trace = _build_trace("u", [
            (40.0, 116.4, "2024-01-01 22:00:00"),
            (40.0001, 116.4, "2024-01-01 22:05:00"),
        ])
        stays = locpin.extract_stay_points(trace, radius_m=200, min_duration_min=10)
        assert stays == []

    def test_two_separated_dwells_both_emitted(self) -> None:
        # Dwell A near (40.0, 116.4) for 30 min, then jump to (40.1, 116.5)
        # for another 30 min.
        trace = _build_trace("u", [
            (40.0, 116.4, "2024-01-01 22:00:00"),
            (40.0, 116.4, "2024-01-01 22:30:00"),
            (40.1, 116.5, "2024-01-01 23:30:00"),
            (40.1, 116.5, "2024-01-02 00:00:00"),
        ])
        stays = locpin.extract_stay_points(trace, radius_m=200, min_duration_min=10)
        assert len(stays) == 2
        assert stays[0].latitude == pytest.approx(40.0, abs=1e-3)
        assert stays[1].latitude == pytest.approx(40.1, abs=1e-3)


# -----------------------------------------------------------------------------
# Clustering
# -----------------------------------------------------------------------------

class TestClusterStayPoints:
    def test_empty_input(self) -> None:
        assert locpin.cluster_stay_points([]) == []

    def test_single_dense_cluster(self) -> None:
        # Three night-time stays at the same spot
        stays = [
            locpin.StayPoint(
                user_id="u",
                latitude=40.0 + 1e-5 * i,
                longitude=116.4,
                arrived=pd.Timestamp(f"2024-01-{1+i:02d} 22:00:00", tz="UTC"),
                departed=pd.Timestamp(f"2024-01-{1+i:02d} 23:00:00", tz="UTC"),
                n_points=10,
            )
            for i in range(3)
        ]
        clusters = locpin.cluster_stay_points(stays, eps_m=500, min_samples=2)
        assert len(clusters) == 1
        assert clusters[0].n_stays == 3
        assert clusters[0].night_fraction == 1.0

    def test_two_separated_clusters(self) -> None:
        stays = []
        # Three home stays around (40.0, 116.4), at night
        for i in range(3):
            stays.append(locpin.StayPoint(
                user_id="u", latitude=40.0, longitude=116.4,
                arrived=pd.Timestamp(f"2024-01-{1+i:02d} 22:00:00", tz="UTC"),
                departed=pd.Timestamp(f"2024-01-{1+i:02d} 23:00:00", tz="UTC"),
                n_points=10,
            ))
        # Three work stays around (40.05, 116.45), during day
        for i in range(3):
            stays.append(locpin.StayPoint(
                user_id="u", latitude=40.05, longitude=116.45,
                arrived=pd.Timestamp(f"2024-01-{1+i:02d} 10:00:00", tz="UTC"),
                departed=pd.Timestamp(f"2024-01-{1+i:02d} 11:00:00", tz="UTC"),
                n_points=10,
            ))
        clusters = locpin.cluster_stay_points(stays, eps_m=500, min_samples=2)
        assert len(clusters) == 2

    def test_below_min_samples_yields_no_cluster(self) -> None:
        stays = [
            locpin.StayPoint(
                user_id="u", latitude=40.0, longitude=116.4,
                arrived=pd.Timestamp("2024-01-01 22:00:00", tz="UTC"),
                departed=pd.Timestamp("2024-01-01 23:00:00", tz="UTC"),
                n_points=10,
            )
        ]
        clusters = locpin.cluster_stay_points(stays, eps_m=500, min_samples=3)
        assert clusters == []


# -----------------------------------------------------------------------------
# End-to-end inference
# -----------------------------------------------------------------------------

class TestInferHomeWork:
    def test_synthetic_user_yields_home(self) -> None:
        ds = datasets.synthetic_dataset(n_users=1, n_points_per_user=300, seed=42)
        result = locpin.infer_home_work(ds.traces[0])
        # Synthetic trace is dense at home (night) and work (day)
        assert result.home is not None
        assert result.home.label == "home"
        assert result.home.night_fraction > 0.5

    def test_empty_trace(self) -> None:
        empty = pd.DataFrame(columns=["user_id", "timestamp", "latitude", "longitude"])
        result = locpin.infer_home_work(empty)
        assert result.home is None
        assert result.work is None
        assert result.n_stay_points == 0


class TestClusterYield:
    def test_synthetic_yield_is_high(self) -> None:
        ds = datasets.synthetic_dataset(n_users=10, n_points_per_user=300, seed=42)
        k, n = locpin.cluster_yield(ds.traces, kind="home")
        assert n == 10
        assert k >= 8  # generous; synthetic is well-conditioned

    def test_invalid_kind_raises(self) -> None:
        ds = datasets.synthetic_dataset(n_users=2, n_points_per_user=50)
        with pytest.raises(ValueError, match="kind must be"):
            locpin.cluster_yield(ds.traces, kind="garage")


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

class TestHelpers:
    def test_haversine_known_distance(self) -> None:
        # Distance between (40.0, 116.4) and (40.0, 116.40898) at lat 40
        # is approximately 765 m (one arc-minute of longitude)
        d = locpin._haversine_m(40.0, 116.4, 40.0, 116.40898)
        assert 750 <= d <= 800

    def test_haversine_zero_for_same_point(self) -> None:
        assert locpin._haversine_m(40.0, 116.4, 40.0, 116.4) == 0.0

    def test_night_window_wraps_midnight(self) -> None:
        ts_2200 = pd.Timestamp("2024-01-01 22:00:00", tz="UTC")
        ts_0300 = pd.Timestamp("2024-01-01 03:00:00", tz="UTC")
        ts_1200 = pd.Timestamp("2024-01-01 12:00:00", tz="UTC")
        assert locpin._hour_in_window(ts_2200, (20, 6))
        assert locpin._hour_in_window(ts_0300, (20, 6))
        assert not locpin._hour_in_window(ts_1200, (20, 6))

    def test_day_window_no_wrap(self) -> None:
        ts_1000 = pd.Timestamp("2024-01-01 10:00:00", tz="UTC")
        ts_2000 = pd.Timestamp("2024-01-01 20:00:00", tz="UTC")
        assert locpin._hour_in_window(ts_1000, (9, 17))
        assert not locpin._hour_in_window(ts_2000, (9, 17))
