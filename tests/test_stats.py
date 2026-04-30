"""Tests for vin2victim.stats."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vin2victim import stats


class TestWilsonCI:
    def test_basic_proportion(self) -> None:
        ci = stats.wilson_ci(k=8, n=10, confidence=0.95)
        assert ci.point == 0.8
        assert 0 <= ci.low < 0.8 < ci.high <= 1

    def test_zero_successes_clamps_to_zero(self) -> None:
        ci = stats.wilson_ci(k=0, n=20)
        assert ci.point == 0.0
        assert ci.low == 0.0
        assert ci.high < 1.0

    def test_all_successes_clamps_to_one(self) -> None:
        ci = stats.wilson_ci(k=20, n=20)
        assert ci.point == 1.0
        assert ci.high == 1.0
        assert ci.low > 0.0

    def test_paper_geolife_home_inference(self) -> None:
        # Paper: 11/11 home cluster yield, Wilson 95% CI
        ci = stats.wilson_ci(k=11, n=11)
        # Reported as [74.1, 100]
        assert 0.70 <= ci.low <= 0.78
        assert ci.high == 1.0

    def test_paper_geolife_residential_overlap(self) -> None:
        # 10/11 inside residential polygon = 90.9%
        ci = stats.wilson_ci(k=10, n=11)
        assert 0.85 <= ci.point <= 0.95

    def test_invalid_n_raises(self) -> None:
        with pytest.raises(ValueError):
            stats.wilson_ci(k=0, n=0)

    def test_invalid_k_raises(self) -> None:
        with pytest.raises(ValueError):
            stats.wilson_ci(k=-1, n=10)
        with pytest.raises(ValueError):
            stats.wilson_ci(k=11, n=10)

    def test_invalid_confidence_raises(self) -> None:
        with pytest.raises(ValueError):
            stats.wilson_ci(k=5, n=10, confidence=0.0)
        with pytest.raises(ValueError):
            stats.wilson_ci(k=5, n=10, confidence=1.0)

    @pytest.mark.parametrize("conf", [0.80, 0.90, 0.95, 0.98, 0.99])
    def test_confidence_levels_widen_intervals(self, conf: float) -> None:
        # Wider confidence -> wider CI
        ci80 = stats.wilson_ci(k=5, n=20, confidence=0.80)
        ci_q = stats.wilson_ci(k=5, n=20, confidence=conf)
        if conf > 0.80:
            assert ci_q.high - ci_q.low >= ci80.high - ci80.low - 1e-12


class TestRng:
    def test_default_seed_is_deterministic(self) -> None:
        a = stats.make_rng().integers(0, 1_000_000, size=10)
        b = stats.make_rng().integers(0, 1_000_000, size=10)
        assert (a == b).all()

    def test_explicit_seed_overrides_default(self) -> None:
        a = stats.make_rng(seed=1).integers(0, 1_000_000, size=10)
        b = stats.make_rng(seed=2).integers(0, 1_000_000, size=10)
        assert (a != b).any()


class TestRandomBaseline:
    def _bounds(self):
        return {
            "lat_range": (39.8, 40.0),
            "lon_range": (116.3, 116.5),
            "time_range": (
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-08", tz="UTC"),
            ),
        }

    def test_single_trace_shape(self) -> None:
        df = stats.random_baseline_trace(100, **self._bounds(), seed=0)
        assert len(df) == 100
        assert list(df.columns) == ["user_id", "timestamp", "latitude", "longitude"]
        assert (df["latitude"].between(39.8, 40.0)).all()
        assert (df["longitude"].between(116.3, 116.5)).all()
        assert df["timestamp"].is_monotonic_increasing

    def test_dataset_size(self) -> None:
        traces = stats.random_baseline_dataset(
            n_users=5, n_points_per_user=50, **self._bounds(), seed=42,
        )
        assert len(traces) == 5
        assert all(len(t) == 50 for t in traces)

    def test_dataset_seed_determinism(self) -> None:
        a = stats.random_baseline_dataset(3, 20, **self._bounds(), seed=7)
        b = stats.random_baseline_dataset(3, 20, **self._bounds(), seed=7)
        for ta, tb in zip(a, b):
            pd.testing.assert_frame_equal(ta, tb)
