"""Tests for vin2victim.datasets.

These tests use the synthetic generator only. The real-data loaders are
exercised when reviewers run `make download` and the integration scripts;
unit-testing them would require committing several GB of GPS data, which
we do not do.
"""

from __future__ import annotations

import pandas as pd
import pytest

from vin2victim import datasets


class TestSyntheticDataset:
    def test_default_size(self) -> None:
        ds = datasets.synthetic_dataset()
        assert ds.n_users == 10
        assert ds.n_points == 10 * 200
        assert ds.name == "Synthetic"

    def test_custom_size(self) -> None:
        ds = datasets.synthetic_dataset(n_users=3, n_points_per_user=50)
        assert ds.n_users == 3
        assert ds.n_points == 150

    def test_schema_columns(self) -> None:
        ds = datasets.synthetic_dataset(n_users=2, n_points_per_user=10)
        for trace in ds.traces:
            assert list(trace.columns) == ["user_id", "timestamp", "latitude", "longitude"]
            assert pd.api.types.is_datetime64_any_dtype(trace["timestamp"])
            assert (trace["latitude"].between(-90, 90)).all()
            assert (trace["longitude"].between(-180, 180)).all()

    def test_user_ids_are_unique(self) -> None:
        ds = datasets.synthetic_dataset(n_users=5)
        ids = [t["user_id"].iloc[0] for t in ds.traces]
        assert len(set(ids)) == 5

    def test_timestamps_are_monotone_per_user(self) -> None:
        ds = datasets.synthetic_dataset(n_users=3, n_points_per_user=50)
        for trace in ds.traces:
            assert trace["timestamp"].is_monotonic_increasing

    def test_seed_is_deterministic(self) -> None:
        a = datasets.synthetic_dataset(seed=123, n_users=2, n_points_per_user=20)
        b = datasets.synthetic_dataset(seed=123, n_users=2, n_points_per_user=20)
        for ta, tb in zip(a.traces, b.traces):
            pd.testing.assert_frame_equal(ta, tb)

    def test_different_seed_gives_different_data(self) -> None:
        a = datasets.synthetic_dataset(seed=1, n_users=2, n_points_per_user=20)
        b = datasets.synthetic_dataset(seed=2, n_users=2, n_points_per_user=20)
        # Latitudes will differ
        assert (a.traces[0]["latitude"].values != b.traces[0]["latitude"].values).any()


class TestDatasetSummary:
    def test_summary_keys(self) -> None:
        ds = datasets.synthetic_dataset(n_users=2, n_points_per_user=20)
        s = ds.summary()
        assert set(s.keys()) == {"name", "n_users", "n_points", "min_time", "max_time"}

    def test_summary_values(self) -> None:
        ds = datasets.synthetic_dataset(n_users=2, n_points_per_user=20)
        s = ds.summary()
        assert s["name"] == "Synthetic"
        assert s["n_users"] == 2
        assert s["n_points"] == 40
        assert s["min_time"] is not None
        assert s["max_time"] >= s["min_time"]


@pytest.mark.needs_data
class TestRealLoaders:
    """Stubs for real-data loaders.

    Marked with `needs_data` so they are skipped in `make test-fast`.
    Reviewers running `make test` after `make download` will execute these.
    Each test checks that the expected data directory already exists; if
    it does not, the test is skipped rather than triggering a download.
    """

    def _require_dataset(self, name: str) -> None:
        from vin2victim.datasets import DEFAULT_DATA_DIR
        path = DEFAULT_DATA_DIR / name
        if not path.exists() or not any(path.rglob("*")):
            pytest.skip(f"{name} data not downloaded; run `make download` first")

    def test_tdrive_loads_18_taxis(self) -> None:
        self._require_dataset("tdrive")
        ds = datasets.load_tdrive()
        assert ds.n_users == 18

    def test_geolife_loads_11_users(self) -> None:
        self._require_dataset("geolife")
        ds = datasets.load_geolife()
        assert ds.n_users == 11

    def test_porto_loads_50_taxis(self) -> None:
        self._require_dataset("porto")
        ds = datasets.load_porto()
        assert ds.n_users == 50
