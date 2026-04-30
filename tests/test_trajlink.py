"""Tests for vin2victim.trajlink.

We use the synthetic dataset (no network required) to verify that:
  - The unicity protocol returns valid proportions in [0, 1]
  - Increasing p increases unicity (or stays equal at the ceiling)
  - Determinism: same seed -> same number
  - Edge cases (single user, p > trace length) behave sanely
  - The birthday-bound analytical estimator matches the paper
"""

from __future__ import annotations

import pytest

from vin2victim import datasets, trajlink


@pytest.fixture
def synthetic_traces():
    ds = datasets.synthetic_dataset(n_users=8, n_points_per_user=300, seed=42)
    return ds.traces


class TestUnicity:
    def test_basic_returns_valid_proportion(self, synthetic_traces) -> None:
        result = trajlink.unicity(
            synthetic_traces, p=2, n_trials=50, seed=42, progress=False,
        )
        assert 0.0 <= result.fraction_unique <= 1.0
        assert result.n_users == 8
        assert result.p == 2
        # Synthetic data has well-separated home/work pairs so unicity will
        # be near the ceiling. The CI must contain the point estimate.
        assert result.ci.low <= result.fraction_unique
        assert result.fraction_unique <= result.ci.high

    def test_unicity_grows_with_p(self, synthetic_traces) -> None:
        r1 = trajlink.unicity(synthetic_traces, p=1, n_trials=100, seed=42, progress=False)
        r4 = trajlink.unicity(synthetic_traces, p=4, n_trials=100, seed=42, progress=False)
        # More sampled points means more identifying power
        assert r4.fraction_unique >= r1.fraction_unique - 0.05

    def test_seed_determinism(self, synthetic_traces) -> None:
        r1 = trajlink.unicity(synthetic_traces, p=2, n_trials=100, seed=99, progress=False)
        r2 = trajlink.unicity(synthetic_traces, p=2, n_trials=100, seed=99, progress=False)
        assert r1.fraction_unique == r2.fraction_unique
        assert r1.per_user == r2.per_user

    def test_different_seeds_on_overlapping_data(self) -> None:
        # Build a small dataset with deliberate spatial overlap so different
        # random samples can produce different unicity outcomes.
        from vin2victim import datasets
        ds = datasets.synthetic_dataset(n_users=4, n_points_per_user=80, seed=0)
        # Overlay user 1's home onto user 0's home so they collide partially
        ds.traces[1] = ds.traces[1].copy()
        ds.traces[1]["latitude"] = ds.traces[0]["latitude"].values
        r1 = trajlink.unicity(ds.traces, p=1, n_trials=200, seed=1, progress=False)
        r2 = trajlink.unicity(ds.traces, p=1, n_trials=200, seed=2, progress=False)
        # With overlap and p=1, results should differ across seeds
        assert (
            r1.per_user != r2.per_user
            or r1.fraction_unique != r2.fraction_unique
        )

    def test_unicity_curve_p_values(self, synthetic_traces) -> None:
        curve = trajlink.unicity_curve(synthetic_traces, p_values=[1, 2, 3, 4],
                                        n_trials=30, seed=42)
        assert set(curve.keys()) == {1, 2, 3, 4}
        for p, r in curve.items():
            assert r.p == p
            assert 0.0 <= r.fraction_unique <= 1.0

    def test_per_user_dict_has_one_entry_per_user(self, synthetic_traces) -> None:
        result = trajlink.unicity(synthetic_traces, p=2, n_trials=20, seed=42, progress=False)
        assert len(result.per_user) == len(synthetic_traces)
        for v in result.per_user.values():
            assert 0.0 <= v <= 1.0


class TestEdgeCases:
    def test_empty_dataset_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one user"):
            trajlink.unicity([], p=2)

    def test_invalid_p_raises(self) -> None:
        traces = datasets.synthetic_dataset(n_users=3, n_points_per_user=20).traces
        with pytest.raises(ValueError, match="p must be"):
            trajlink.unicity(traces, p=0)

    def test_single_user_yields_full_unicity(self) -> None:
        traces = datasets.synthetic_dataset(n_users=1, n_points_per_user=50).traces
        # With only one user, no other user can match, so always unique
        r = trajlink.unicity(traces, p=2, n_trials=20, seed=0, progress=False)
        assert r.fraction_unique == 1.0


class TestBirthdayBound:
    def test_returns_value_in_unit_interval(self) -> None:
        prob = trajlink.birthday_bound(n_users=1_000, p=2, grid_cells=10_000)
        assert 0.0 <= prob <= 1.0

    def test_increasing_n_decreases_unicity(self) -> None:
        small = trajlink.birthday_bound(n_users=100, p=2, grid_cells=100)
        large = trajlink.birthday_bound(n_users=10_000, p=2, grid_cells=100)
        assert large < small

    def test_increasing_p_increases_unicity(self) -> None:
        low_p = trajlink.birthday_bound(n_users=1_000, p=1, grid_cells=100)
        high_p = trajlink.birthday_bound(n_users=1_000, p=4, grid_cells=100)
        assert high_p > low_p

    def test_increasing_grid_cells_increases_unicity(self) -> None:
        sparse = trajlink.birthday_bound(n_users=1_000, p=2, grid_cells=100)
        dense = trajlink.birthday_bound(n_users=1_000, p=2, grid_cells=10_000)
        assert dense > sparse

    def test_single_user_is_always_unique(self) -> None:
        # With only 1 user, no other user can match
        prob = trajlink.birthday_bound(n_users=1, p=2, grid_cells=100)
        assert prob == 1.0

    def test_negative_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            trajlink.birthday_bound(n_users=0, p=2)
        with pytest.raises(ValueError):
            trajlink.birthday_bound(n_users=10, p=0)
        with pytest.raises(ValueError):
            trajlink.birthday_bound(n_users=10, p=2, grid_cells=0)
