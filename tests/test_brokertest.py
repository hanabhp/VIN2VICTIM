"""Tests for vin2victim.brokertest."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from vin2victim import brokertest, datasets, trajlink


@pytest.fixture
def synthetic_traces():
    return datasets.synthetic_dataset(n_users=4, n_points_per_user=200, seed=42).traces


# -----------------------------------------------------------------------------
# Temporal coarsening
# -----------------------------------------------------------------------------

class TestCoarsenTemporal:
    def test_one_minute_is_no_op(self, synthetic_traces) -> None:
        # Synthetic traces are already at 15-minute intervals, so coarsening
        # to 1 min should leave the count unchanged.
        out, summary = brokertest.coarsen_temporal(synthetic_traces, interval_minutes=1)
        for orig, coarse in zip(synthetic_traces, out):
            assert len(coarse) == len(orig)
        assert summary.reduction == 0.0

    def test_60_min_reduces_15_min_data_by_75_percent(self, synthetic_traces) -> None:
        # 15-min source -> 60-min coarsening keeps 1 of every 4 points.
        out, summary = brokertest.coarsen_temporal(synthetic_traces, interval_minutes=60)
        # Allow off-by-one alignment slack
        assert 0.70 <= summary.reduction <= 0.80

    def test_aggressive_coarsening_preserves_order(self, synthetic_traces) -> None:
        out, _ = brokertest.coarsen_temporal(synthetic_traces, interval_minutes=120)
        for trace in out:
            if len(trace) > 1:
                assert trace["timestamp"].is_monotonic_increasing

    def test_invalid_interval_raises(self, synthetic_traces) -> None:
        with pytest.raises(ValueError):
            brokertest.coarsen_temporal(synthetic_traces, interval_minutes=0)

    def test_empty_trace_passes_through(self) -> None:
        empty = pd.DataFrame(columns=["user_id", "timestamp", "latitude", "longitude"])
        out, summary = brokertest.coarsen_temporal([empty], interval_minutes=60)
        assert len(out) == 1
        assert len(out[0]) == 0
        assert summary.n_points_after == 0


# -----------------------------------------------------------------------------
# Geo-indistinguishability
# -----------------------------------------------------------------------------

class TestPlanarLaplaceNoise:
    def test_schema_preserved(self, synthetic_traces) -> None:
        out, _ = brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=0.01, seed=42)
        for orig, noisy in zip(synthetic_traces, out):
            assert list(noisy.columns) == list(orig.columns)
            assert len(noisy) == len(orig)
            assert (noisy["user_id"] == orig["user_id"]).all()
            pd.testing.assert_series_equal(
                noisy["timestamp"], orig["timestamp"], check_names=False,
            )

    def test_smaller_epsilon_means_larger_displacement(self, synthetic_traces) -> None:
        _, lo = brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=0.001, seed=42)
        _, hi = brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=0.1, seed=42)
        # Smaller epsilon (less privacy budget) -> more noise on average
        assert lo.mean_displacement_m > hi.mean_displacement_m

    def test_seed_determinism(self, synthetic_traces) -> None:
        a, _ = brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=0.01, seed=7)
        b, _ = brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=0.01, seed=7)
        for ta, tb in zip(a, b):
            pd.testing.assert_frame_equal(ta, tb)

    def test_invalid_epsilon_raises(self, synthetic_traces) -> None:
        with pytest.raises(ValueError):
            brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=0.0)
        with pytest.raises(ValueError):
            brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=-1.0)

    def test_displacement_scales_inversely_with_epsilon(self, synthetic_traces) -> None:
        # Doubling epsilon should roughly halve mean displacement
        _, e1 = brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=0.01, seed=42)
        _, e2 = brokertest.add_planar_laplace_noise(synthetic_traces, epsilon=0.02, seed=42)
        ratio = e1.mean_displacement_m / e2.mean_displacement_m
        assert 1.5 <= ratio <= 2.5


# -----------------------------------------------------------------------------
# Spatial cloaking
# -----------------------------------------------------------------------------

class TestSpatialCloak:
    def test_cloaking_rounds_to_grid(self, synthetic_traces) -> None:
        out = brokertest.spatial_cloak(synthetic_traces, cloak_radius_m=500.0)
        for orig, cloaked in zip(synthetic_traces, out):
            assert len(cloaked) == len(orig)
            # Every cloaked point should differ from the original by at most
            # roughly the cloak radius
            for o, c in zip(orig.itertuples(), cloaked.itertuples()):
                d_lat = abs(o.latitude - c.latitude)
                d_lon = abs(o.longitude - c.longitude)
                # 500 m is roughly 0.0045 deg latitude
                assert d_lat <= 0.01
                assert d_lon <= 0.02

    def test_cloaking_creates_grid(self, synthetic_traces) -> None:
        out = brokertest.spatial_cloak(synthetic_traces, cloak_radius_m=500.0)
        # All points within one trace should have at most a few unique
        # lat values once cloaked, since users dwell at a couple of locations
        for cloaked in out:
            n_unique = cloaked["latitude"].nunique()
            assert n_unique <= 10

    def test_invalid_radius_raises(self, synthetic_traces) -> None:
        with pytest.raises(ValueError):
            brokertest.spatial_cloak(synthetic_traces, cloak_radius_m=0.0)


# -----------------------------------------------------------------------------
# Integration: noise should reduce unicity
# -----------------------------------------------------------------------------

class TestNoiseReducesUnicity:
    def test_strong_noise_lowers_unicity_or_keeps_ceiling(self) -> None:
        ds = datasets.synthetic_dataset(n_users=6, n_points_per_user=200, seed=42)
        clean = trajlink.unicity(ds.traces, p=2, n_trials=50, seed=42, progress=False)
        noisy_traces, _ = brokertest.add_planar_laplace_noise(
            ds.traces, epsilon=0.0005, seed=42,
        )
        noisy = trajlink.unicity(noisy_traces, p=2, n_trials=50, seed=42, progress=False)
        # Strong noise can only reduce or preserve unicity (never increase it)
        assert noisy.fraction_unique <= clean.fraction_unique + 0.01
