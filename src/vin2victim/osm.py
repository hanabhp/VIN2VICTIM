"""OpenStreetMap residential land-use polygon overlap.

For shepherd point S4 we report what fraction of inferred home cells fall
inside an OSM residential polygon (`landuse=residential`). This is the
paper's proxy for residential ground truth, since the public datasets
do not ship per-user home addresses.

The optional dependency on `osmnx` and `geopandas` is gated. If the
extras are not installed, `residential_overlap` returns `None` and prints
a one-line note rather than failing the whole pipeline. Reviewers who
care about this metric install the optional `osm` extras:

    pip install -e ".[osm]"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OverlapResult:
    """Outcome of a residential-polygon overlap check.

    Attributes
    ----------
    n_homes : int
        Number of home cells tested.
    n_inside : int
        Number of home cells inside any residential polygon.
    bbox : tuple[float, float, float, float]
        Bounding box used to fetch OSM polygons (south, west, north, east).
    """

    n_homes: int
    n_inside: int
    bbox: tuple[float, float, float, float]

    @property
    def fraction(self) -> float:
        if self.n_homes == 0:
            return 0.0
        return self.n_inside / self.n_homes


def residential_overlap(
    homes: list[tuple[float, float]],
    *,
    margin_deg: float = 0.05,
    cache_dir: Path | None = None,
) -> OverlapResult | None:
    """Test how many of `homes` fall inside an OSM residential polygon.

    Parameters
    ----------
    homes : list of (lat, lon) tuples
        Inferred home centroids. Empty list returns a zero result.
    margin_deg : float
        Padding around the home bounding box when fetching OSM. 0.05 deg
        is roughly 5 km, enough to cover Beijing's residential zones for
        the GeoLife users.
    cache_dir : Path or None
        If given, OSM responses are cached here to avoid repeated network
        calls during reviewer reproduction.

    Returns
    -------
    OverlapResult or None
        Returns `None` if the optional `osm` extras (`osmnx`, `geopandas`)
        are not installed.
    """
    if not homes:
        return OverlapResult(n_homes=0, n_inside=0, bbox=(0.0, 0.0, 0.0, 0.0))

    try:
        import geopandas as gpd  # type: ignore[import-not-found]
        import osmnx as ox  # type: ignore[import-not-found]
        from shapely.geometry import Point
    except ImportError:
        logger.warning(
            "OSM overlap requires the optional 'osm' extras: "
            "pip install -e '.[osm]'. Skipping residential overlap."
        )
        return None

    lats = [h[0] for h in homes]
    lons = [h[1] for h in homes]
    south = min(lats) - margin_deg
    north = max(lats) + margin_deg
    west = min(lons) - margin_deg
    east = max(lons) + margin_deg
    bbox = (south, west, north, east)

    if cache_dir is not None:
        ox.settings.cache_folder = str(cache_dir)
        ox.settings.use_cache = True

    logger.info("Fetching OSM residential polygons for bbox %s", bbox)
    try:
        gdf = ox.features_from_bbox(
            bbox=(west, south, east, north),
            tags={"landuse": "residential"},
        )
    except Exception as exc:  # network or quota issue
        logger.warning("OSM fetch failed: %s. Skipping overlap.", exc)
        return None

    polygons = gdf[gdf.geometry.type.isin(["Polygon", "MultiPolygon"])]
    if polygons.empty:
        logger.warning("No residential polygons found in bbox; returning 0 overlap")
        return OverlapResult(n_homes=len(homes), n_inside=0, bbox=bbox)

    home_points = gpd.GeoSeries(
        [Point(lon, lat) for lat, lon in homes],
        crs="EPSG:4326",
    )
    inside = home_points.apply(lambda pt: polygons.geometry.contains(pt).any())
    n_inside = int(inside.sum())
    return OverlapResult(n_homes=len(homes), n_inside=n_inside, bbox=bbox)
