"""Tests for vin2victim.osm.

The osm module's real path needs network access and the optional `osm`
extras. Most tests verify graceful behaviour when those are absent or
when input is empty.
"""

from __future__ import annotations

import pytest

from vin2victim import osm


class TestOverlapResult:
    def test_fraction_zero_when_empty(self) -> None:
        r = osm.OverlapResult(n_homes=0, n_inside=0, bbox=(0, 0, 0, 0))
        assert r.fraction == 0.0

    def test_fraction_basic(self) -> None:
        r = osm.OverlapResult(n_homes=11, n_inside=10, bbox=(0, 0, 0, 0))
        assert 0.90 <= r.fraction <= 0.92  # paper's 90.9% number


class TestResidentialOverlap:
    def test_empty_homes_returns_zero(self) -> None:
        r = osm.residential_overlap([])
        assert r is not None
        assert r.n_homes == 0
        assert r.n_inside == 0
        assert r.fraction == 0.0

    @pytest.mark.needs_data
    def test_real_query_returns_result_or_none(self) -> None:
        # Beijing GeoLife user 000's approximate home centroid.
        # If osm extras are missing or network fails, function returns None.
        r = osm.residential_overlap([(39.984, 116.318)], margin_deg=0.02)
        if r is None:
            pytest.skip("osm extras not installed or network unavailable")
        assert r.n_homes == 1
        assert r.n_inside in (0, 1)
