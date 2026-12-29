"""Geospatial utility functions for COMFORT data."""
from __future__ import annotations

__all__ = [
    "along_track_distance",
    "classify_from_grid",
    "distance_to_coast",
    "load_basins",
    "load_biomes",
    "load_jenniges_provinces",
    "load_longhurst",
    "region_bbox",
    "select_regions",
    "water_mass_masks",
    "water_mass_statistics",
]

import logging
from pathlib import Path
from typing import TYPE_CHECKING
import gsw
import numpy as np
import pandas as pd

from .util.columns import find_col, resolve_param_columns
from .util.optional import import_optional
from .util.paths import resolve_path

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)


# Mean Earth radius, converts arc lengths on the unit sphere to distances
_EARTH_RADIUS_KM = 6371.0


def distance_to_coast(df: pd.DataFrame, lon_col: str = "LONGITUDE",
                      lat_col: str = "LATITUDE", resolution: str = "110m",
                      coastline_geom: object = None) -> pd.Series:
    """Approximates the distance of each observation to the nearest coastline.

    Uses Natural Earth coastlines (cached via cartopy) unless a custom
    geometry is provided. Nearest-neighbour search runs on a unit-sphere
    KDTree (works at any latitude and across ±180°). The distance
    is to the nearest coastline vertex, not segment. Use a finer
    *resolution* to reduce the overestimate. Rows with missing or
    out-of-range coordinates get NaN.

    The default Natural Earth coastlines need cartopy
    (``pip install "comfort-db[geo]"``), which downloads them on first use.

    Args:
        df: DataFrame with longitude and latitude columns.
        lon_col: Longitude column [°E].
        lat_col: Latitude column [°N].
        resolution: Natural Earth resolution (``'110m'``, ``'50m'`` or ``'10m'``).
            Ignored when ``coastline_geom`` is provided.
        coastline_geom: Pre-loaded coastline as a shapely geometry, list
            of geometries or geopandas GeoSeries/GeoDataFrame.
    Returns:
        pandas.Series: Distance to nearest coastline [km], same index as df.
    """
    # Resolve column names (insensitive to casing)
    lon_col = find_col(df, lon_col)
    lat_col = find_col(df, lat_col)

    from scipy.spatial import cKDTree

    # Load coastline vertices
    coast_pts = _get_coast_points(resolution, coastline_geom)
    if coast_pts is None or len(coast_pts) == 0:
        logger.error("distance_to_coast: No coastline points could be loaded")
        return pd.Series(np.nan, index=df.index)

    # Get observed lon/lat
    obs_lon = df[lon_col].values.astype(float)
    obs_lat = df[lat_col].values.astype(float)

    # Rows with unusable coordinates stay NaN
    valid = (np.isfinite(obs_lon) & np.isfinite(obs_lat) & (np.abs(obs_lon) <= 180) & (np.abs(obs_lat) <= 90))
    if not valid.all():
        # Log count of invalid coordinates
        logger.warning("distance_to_coast: %d of %d rows have missing or invalid "
                        "coordinates and get NaN", int((~valid).sum()), len(valid))

    result = np.full(len(df), np.nan)
    if valid.any():
        # Build the k-d tree on unit sphere coordinates
        tree = cKDTree(_to_unit_sphere(coast_pts[:, 0], coast_pts[:, 1]))
        euclidean_dist, _ = tree.query(_to_unit_sphere(obs_lon[valid], obs_lat[valid]), k=1)

        # Euclidean length on the unit sphere back to arc length (clip to prevent float overshoot)
        result[valid] = 2 * _EARTH_RADIUS_KM * np.arcsin(np.clip(euclidean_dist / 2, 0.0, 1.0))

    return pd.Series(result, index=df.index)


def _to_unit_sphere(lon_deg, lat_deg) -> np.ndarray:
    """Return an (N, 3) array of unit-sphere xyz coordinates."""
    lon_r = np.radians(lon_deg)
    lat_r = np.radians(lat_deg)
    return np.column_stack([np.cos(lat_r) * np.cos(lon_r),
                            np.cos(lat_r) * np.sin(lon_r),
                            np.sin(lat_r)])


def along_track_distance(df: pd.DataFrame, lon_col: str = "LONGITUDE",
                         lat_col: str = "LATITUDE", order_col: str | None = None,
                         station_col: str | list[str] | None = None) -> pd.Series:
    """Cumulative great-circle distance along a track [km].

    Orders the stations by *order_col* (or by first appearance in *df* if ``None``) and sums
    ``gsw.distance`` between consecutive stations.

    Args:
        df: DataFrame with longitude/latitude columns.
        lon_col: Longitude column [°E].
        lat_col: Latitude column [°N].
        order_col: Column to sort stations by (e.g. ``DATEANDTIME``).
            Defaults to first-appearance order.
        station_col: Column(s) identifying a station
            (e.g. ``"ID"``). Defaults to ``None``, i.e. stations at identical
            ``(lon_col, lat_col)`` are treated as one.
    Returns:
        pandas.Series: Cumulative distance [km] from the first station,
        same index as df.
    """
    # Resolve column names (insensitive to casing)
    lon_col = find_col(df, lon_col)
    lat_col = find_col(df, lat_col)
    order_col = find_col(df, order_col)
    station_col = find_col(df, station_col)

    # Label each row with its station
    if station_col is None:
        # Use lon/lat as station key
        key = [lon_col, lat_col]
    else:
        # Use passed station column(s) as station key
        key = [station_col] if isinstance(station_col, str) else list(station_col)
    station_id = df.groupby(key, sort=False, dropna=False).ngroup().values  # give each station a unique int key

    # Reduce to one row per station, ordered along the track
    per_row = pd.DataFrame({"lon": df[lon_col].values, "lat": df[lat_col].values, "station": station_id})
    agg = {"lon": "first", "lat": "first"}
    if order_col is not None:
        # Add column to order by to per_row and define aggregation
        per_row["order"] = df[order_col].values
        agg["order"] = "min"  # take earliest value
    stations = per_row.groupby("station").agg(agg)  # collapse to one row per station
    if order_col is not None:
        # Apply optional station ordering ("stable" -> ties keep existing order)
        stations = stations.sort_values("order", kind="stable")

    # Great-circle distance between consecutive stations
    if len(stations) < 2:
        # Fewer than two stations: No distance
        cum_km = np.zeros(len(stations))
    else:
        # Step lengths [km] between consecutive stations
        step_km = gsw.distance(
            stations["lon"].values.astype(float), stations["lat"].values.astype(float)
        ) / 1000.0
        cum_km = np.concatenate([[0.0], np.cumsum(step_km)])

    # Broadcast each station's cumulative distance back onto every row of that station
    lookup = pd.Series(cum_km, index=stations.index)
    return pd.Series(lookup.reindex(station_id).values, index=df.index)


def _get_coast_points(resolution, coastline_geom):
    """Return an (N, 2) float array of [lon, lat] coastline vertices."""
    coords = []

    if coastline_geom is None:
        # Load cartopy coastlines
        shpreader = import_optional("cartopy.io.shapereader", "geo", "distance_to_coast")
        path = shpreader.natural_earth(
            resolution=resolution, category="physical", name="coastline"
        )
        for geom in shpreader.Reader(path).geometries():
            _extract_coords(geom, coords)

    else:
        # Load custom coastlines
        try:
            import geopandas as gpd
            if isinstance(coastline_geom, (gpd.GeoDataFrame, gpd.GeoSeries)):
                geoms = (coastline_geom.geometry
                         if isinstance(coastline_geom, gpd.GeoDataFrame)
                         else coastline_geom)
                for geom in geoms:
                    _extract_coords(geom, coords)
                return np.array(coords) if coords else None
        except ImportError:
            pass

        # Collect the vertices
        if hasattr(coastline_geom, "__iter__") and not hasattr(coastline_geom, "geoms"):
            for geom in coastline_geom:
                _extract_coords(geom, coords)
        else:
            _extract_coords(coastline_geom, coords)

    return np.array(coords) if coords else None


def _extract_coords(geom, coords):
    """Recursively extract (lon, lat) coordinates from a shapely geometry."""
    if hasattr(geom, "geoms"):  # Multi* or GeometryCollection
        for part in geom.geoms:
            _extract_coords(part, coords)
    elif hasattr(geom, "exterior"):  # Polygon
        coords.extend(geom.exterior.coords)
    elif hasattr(geom, "coords"):  # LineString / Point
        coords.extend(geom.coords)


def load_longhurst(path: str | Path | None = None, code_col: str | None = None,
                   region_name_col: str | None = None) -> gpd.GeoDataFrame:
    """Load Longhurst province boundaries from a shapefile.

    Returns a GeoDataFrame with columns ``province_code``,
    ``province_name`` and ``geometry``. VLIZ column names
    (``ProvCode`` / ``ProvDescr``) are detected automatically.

    Requires geopandas (``pip install "comfort-db[geo]"``).

    Args:
        path: Path to the Longhurst ``.shp`` file. ``None`` uses the path in
            ``LONGHURST_SHP_PATH`` (environment variable or ``.env`` file).
        code_col: Province code column. Auto-detected when ``None``.
        region_name_col: Province description column. Auto-detected when ``None``.
    Returns:
        geopandas.GeoDataFrame: Standardised province boundaries.
    Raises:
        EnvironmentError: If no path is given and ``LONGHURST_SHP_PATH`` is not set.
    """
    gpd = import_optional("geopandas", "geo", "load_longhurst")

    # Read shapefile
    gdf = gpd.read_file(resolve_path(path, "LONGHURST_SHP_PATH", "Longhurst shapefile"))

    _CODE_CANDIDATES = ["ProvCode", "PROVCODE", "code", "CODE"]
    _NAME_CANDIDATES = ["ProvDescr", "PROVDESCR", "LongName", "name", "NAME"]

    # Define province code and name columns
    if code_col is None:
        code_col = next((c for c in _CODE_CANDIDATES if c in gdf.columns), None)
    if region_name_col is None:
        region_name_col = next((c for c in _NAME_CANDIDATES if c in gdf.columns), None)

    # Both a code and a name column are needed
    if code_col is None or region_name_col is None:
        raise ValueError(
            f"Could not detect code/name columns in {list(gdf.columns)}. "
            "Pass code_col and region_name_col explicitly."
        )

    # Resolve column names (insensitive to casing)
    code_col = find_col(gdf, code_col)
    region_name_col = find_col(gdf, region_name_col)

    return gdf[[code_col, region_name_col, "geometry"]].rename(
        columns={code_col: "province_code", region_name_col: "province_name"}
    )


def load_basins(path: str | Path | None = None, region_name_col: str | None = None) -> gpd.GeoDataFrame:
    """Load "Global Oceans and Seas" basin boundaries from a shapefile
    (Flanders Marine Institute (2021). Global Oceans and Seas, version 1.
    Available online at https://www.marineregions.org/. https://doi.org/10.14284/542).

    Requires geopandas (``pip install "comfort-db[geo]"``).

    Args:
        path: Path to the basins ``.shp`` file. ``None`` uses the path in
            ``BASINS_SHP_PATH`` (environment variable or ``.env`` file).
        region_name_col: Basin name column. Auto-detected when ``None``.
    Returns:
        geopandas.GeoDataFrame: Basin boundaries with columns ``basin_name`` and ``geometry``.
    Raises:
        EnvironmentError: If no path is given and ``BASINS_SHP_PATH`` is not set.
    """
    gpd = import_optional("geopandas", "geo", "load_basins")

    # Read shapefile
    gdf = gpd.read_file(resolve_path(path, "BASINS_SHP_PATH", "basins shapefile"))

    # Define basin name column (case-insensitive match)
    if region_name_col is None:
        cols_lower = {c.lower(): c for c in gdf.columns}
        region_name_col = cols_lower.get("name")
    if region_name_col is None:
        raise ValueError(f"Could not detect name column in {list(gdf.columns)}. Pass region_name_col explicitly.")
    region_name_col = find_col(gdf, region_name_col)

    return gdf[[region_name_col, "geometry"]].rename(columns={region_name_col: "basin_name"})


def load_biomes(path: str | Path | None = None, *, biome_var: str) -> pd.DataFrame:
    """Load Fay and McKinley (2014) global ocean biomes from a gridded NetCDF file.

    Reference: Fay, A. R. and McKinley, G. A.: Global open-ocean biomes:
    mean and temporal variability, Earth Syst. Sci. Data, 6, 273–284,
    https://doi.org/10.5194/essd-6-273-2014, 2014.

    Requires xarray (``pip install "comfort-db[grid]"``).

    Args:
        path: Path to the biomes NetCDF file. ``None`` uses the path in
            ``FAY_NC_PATH`` (environment variable or ``.env`` file).
        biome_var: Biome-ID variable (``"MeanBiomes"``, ``"CoreBiomes"`` or
            ``"TimeVaryingBiomes"``). Keyword-only.
    Returns:
        pandas.DataFrame: Columns ``LONGITUDE``, ``LATITUDE``, ``label``
        (and ``YEAR`` if *biome_var* is ``"TimeVaryingBiomes"``).
    Raises:
        EnvironmentError: If no path is given and ``FAY_NC_PATH`` is not set.
    """
    xr = import_optional("xarray", "grid", "load_biomes")

    # Read NetCDF file
    with xr.open_dataset(resolve_path(path, "FAY_NC_PATH", "biomes NetCDF file")) as ds:
        # Filter for the requested biome data
        if biome_var not in ds.data_vars:
            raise ValueError(
                f"biome_var {biome_var!r} not found in {list(ds.data_vars)}. "
                "Pass one of these explicitly."
            )
        da = ds[biome_var]

        # Extract time dimension
        extra_dims = [d for d in da.dims if d not in ("lon", "lat")]
        time_dim = extra_dims[0] if extra_dims else None

        # Read the data into a DataFrame
        df = da.to_dataframe(name="label").reset_index()

    # Formatting
    df = df.rename(columns={"lon": "LONGITUDE", "lat": "LATITUDE"})  # rename to library convention
    df = df.dropna(subset=["label"])  # drop land/no-biome cells
    out_cols = ["LONGITUDE", "LATITUDE", "label"]
    if time_dim is not None:
        # Add time dimension if present
        df = df.rename(columns={time_dim: time_dim.upper()})
        out_cols = ["LONGITUDE", "LATITUDE", time_dim.upper(), "label"]
    return df[out_cols].reset_index(drop=True)


def water_mass_masks(df: pd.DataFrame, regions: dict | str | Path | gpd.GeoDataFrame,
                     lon_col: str = "LONGITUDE", lat_col: str = "LATITUDE",
                     region_name_col: str = "name",
                     output_col: str = "region", *, assign_nearest: bool = False) -> pd.DataFrame:
    """Assign each observation to a 2d geographic region.

    Points on a region boundary count as inside. For overlapping regions
    (including a boundary shared by two regions) the first match wins
    (dict order / GeoDataFrame row order). Observations outside every
    region get ``NaN`` by default.

    ``regions`` may be any of:

    * **dict** ``{name: [(lon, lat), ...]}`` or ``{name: shapely.Polygon}``
      - requires ``shapely``.
    * **CSV path** with columns ``name`` (or *region_name_col*) and
      ``geometry`` (WKT) - requires ``shapely``.
    * **Shapefile path** (``.shp``) - requires ``geopandas``.
    * **GeoDataFrame** / **GeoSeries** - requires ``geopandas``. A GeoSeries names its regions by its index.

    Args:
        df: DataFrame with longitude and latitude columns.
        regions: Region definitions in any format listed above.
        lon_col: Longitude column [°E].
        lat_col: Latitude column [°N].
        region_name_col: Region name column in GeoDataFrame / CSV.
            Ignored for dict input. Default ``"name"``.
        output_col: Name of the new column. Default ``"region"``.
        assign_nearest: For observations outside all polygons, use the nearest
            boundary, e.g. to fill coastal gaps in Global Oceans and Seas.
            Distance is approximated on a sphere using short boundary segments.
            Ties follow input order. There is no distance limit, so leave this
            off when filtering to a subset of regions. Missing or out-of-range
            coordinates remain unassigned.
    Returns:
        pandas.DataFrame: Copy of df with an added ``output_col`` column.
    """
    # Resolve column names (insensitive to casing)
    lon_col = find_col(df, lon_col)
    lat_col = find_col(df, lat_col)

    # Get regions and their polygons
    named_regions = _parse_regions(regions, region_name_col)

    # Normalise nullable columns once for both spatial backends.
    lon = df[lon_col].to_numpy(dtype=float, na_value=np.nan)
    lat = df[lat_col].to_numpy(dtype=float, na_value=np.nan)
    valid = (np.abs(lon) <= 180) & (np.abs(lat) <= 90)

    # Fast path: geopandas spatial join
    try:
        import geopandas as gpd

        # Init the observations geo df
        obs_gdf = gpd.GeoDataFrame(
            index=np.flatnonzero(valid),
            geometry=gpd.points_from_xy(lon[valid], lat[valid]),
            crs="EPSG:4326",
        )

        # Init regions geo df (_parse_regions guarantees lon/lat degrees)
        regions_gdf = gpd.GeoDataFrame(
            {"_pos": range(len(named_regions)),
             "geometry": [g for _, g in named_regions]},
            crs="EPSG:4326",
        )

        # Join (use "intersects" (not within) so points on a region boundary are assigned)
        joined = gpd.sjoin(obs_gdf, regions_gdf, how="left", predicate="intersects")
        joined = joined.sort_values("_pos", kind="stable")  # sort by region position
        joined = joined[~joined.index.duplicated(keep="first")]  # for multiple matching regions, assign to the first
        positions = joined["_pos"].reindex(range(len(df))).fillna(-1).to_numpy(dtype=int, copy=True)

    except ImportError:
        # Fallback: Pure shapely containment test
        Point = import_optional("shapely.geometry", "geo", "water_mass_masks").Point
        positions = np.full(len(df), -1, dtype=int)
        for i in np.flatnonzero(valid):
            pt = Point(lon[i], lat[i])
            positions[i] = next((j for j, (_, poly) in enumerate(named_regions) if poly.intersects(pt)), -1)

    if assign_nearest and named_regions:
        missing = (positions < 0) & valid
        if missing.any():
            # A station can have many observations at different times and depths.
            sites, inverse = np.unique(np.column_stack((lon[missing], lat[missing])), axis=0, return_inverse=True)
            nearest = _nearest_regions(sites, named_regions)
            positions[missing] = nearest[inverse.ravel()]

    # Reindex by position so that unmatched rows (-1) get NaN even for repeated input indices.
    names = pd.Series([name for name, _ in named_regions])
    result = df.copy()
    result[output_col] = names.reindex(positions).values
    return result


def _nearest_regions(sites, named_regions):
    """Return region positions for lon/lat sites outside all polygons."""
    import shapely
    from scipy.spatial import cKDTree

    # Approximate each boundary by short chords on the unit sphere. Keep
    # adjacent rings separate, including holes and parts of a MultiPolygon.
    step = 0.05  # degrees
    boundaries = shapely.boundary([poly for _, poly in named_regions])
    rings, owners = shapely.get_parts(shapely.segmentize(boundaries, step), return_index=True)
    coords, ring = shapely.get_coordinates(rings, return_index=True)
    starts = np.flatnonzero(ring[:-1] == ring[1:])
    if not len(starts):
        return np.full(len(sites), -1, dtype=int)

    vertices = _to_unit_sphere(*coords.T)
    midpoints = (vertices[starts] + vertices[starts + 1]) / 2
    tree = cKDTree(midpoints)
    points = _to_unit_sphere(*sites.T)
    distances, _ = tree.query(points)

    # A closer segment's midpoint can be at most half a segment length
    # beyond the nearest midpoint. Compare the actual chords in that ball.
    result = np.empty(len(points), dtype=int)
    for i, (point, distance) in enumerate(zip(points, distances)):
        candidates = tree.query_ball_point(point, distance + np.deg2rad(step) / 2, return_sorted=True)
        indices = starts[candidates]
        offset = point - vertices[indices]
        edge = vertices[indices + 1] - vertices[indices]
        length_sq = np.sum(edge * edge, axis=1)
        t = np.divide(np.sum(offset * edge, axis=1), length_sq,
                      out=np.zeros_like(length_sq), where=length_sq > 0)
        gap = np.linalg.norm(offset - np.clip(t, 0, 1)[:, None] * edge, axis=1)
        # Candidates are in input order. Allow for round-off in a tie.
        first = np.flatnonzero(gap <= gap.min() + 1e-12)[0]
        result[i] = owners[ring[indices[first]]]
    return result


def water_mass_statistics(df: pd.DataFrame, parameters: list[str] | str,
                          region_col: str = "region") -> pd.DataFrame:
    """Compute per-region descriptive statistics for one or more parameters.

    Args:
        df: DataFrame with region assignments
            (from :func:`water_mass_masks`) and parameter columns.
        parameters: Parameter columns to aggregate. Insensitive to casing and ``P_`` prefix.
        region_col: Region column. Default ``"region"``.
    Returns:
        pandas.DataFrame: MultiIndex columns ``(parameter, statistic)``
            with count, mean, std, min, max. Rows are regions.
    """
    parameters = resolve_param_columns(df, parameters)
    return df.groupby(region_col)[parameters].agg(["count", "mean", "std", "min", "max"])


def region_bbox(regions: dict | str | Path | gpd.GeoDataFrame,
                region_name_col: str = "name") -> tuple[float, float, float, float]:
    """Return the lon/lat bounding box of one or more regions.

    Intended to derive a bounding box for a cheap SQL query before the exact polygon search,
    see ``region=`` on :func:`comfort.io.load_comfort`/:func:`~comfort.io.read_parameter`/:func:`~comfort.io.subset_region`.

    A region that crosses the antimeridian (+-180°) must be stored as one polygon per side.
    The box then wraps around, i.e. ``lon_min > lon_max``.

    Args:
        regions: Region definition(s), same formats as water_mass_masks.
        region_name_col: Region name column. See water_mass_masks.
    Returns:
        tuple[float, float, float, float]: ``(lon_min, lon_max, lat_min, lat_max)``.
    """
    # Get a list of (region_name, polygon)
    named_regions = _parse_regions(regions, region_name_col)

    # Bounds (lon_min, lat_min, lon_max, lat_max) of every polygon part of every region
    from shapely import get_parts
    bounds = [part.bounds for _, poly in named_regions for part in get_parts(poly)]

    # Longitude intervals of the parts, sorted west to east
    intervals = sorted((b[0], b[2]) for b in bounds)

    # Longitude range: Leave out the widest empty gap between the parts, so that the shortest range remains
    hi = intervals[0][1]  # eastern end of the intervals merged so far
    lon_min, lon_max = intervals[0][0], max(h for _, h in intervals)  # plain range
    widest = lon_min + 360 - lon_max  # gap from the easternmost end around to the westernmost start
    for lo, h in intervals[1:]:  # walk the intervals west to east
        # Gap between the merged intervals so far and this one (<= 0 if they overlap)
        if lo - hi > widest:
            widest = lo - hi  # new widest gap
            lon_min, lon_max = lo, hi
        hi = max(hi, h)  # extend the merged intervals

    # Find latitude range (plain min/max over all parts)
    lat_min = min(b[1] for b in bounds)
    lat_max = max(b[3] for b in bounds)

    # Return ranges
    return lon_min, lon_max, lat_min, lat_max


def select_regions(regions: dict | str | Path | gpd.GeoDataFrame,
                   names: str | list[str], region_name_col: str = "name") -> dict:
    """Filter a water_mass_masks-compatible regions source for named region(s).

    Args:
        regions: Region definition(s), same format as water_mass_masks.
        names: Region name(s) to keep.
        region_name_col: Region name column. See water_mass_masks.
    Returns:
        dict[str, shapely.Polygon]: Only the requested region(s).
    Raises:
        ValueError: If any requested name is not found.
    """
    # Ensure that region names are a list
    if isinstance(names, str):
        names = [names]

    # Get (region-name, polygon) dict
    named_regions = _parse_regions(regions, region_name_col)

    # Filter for the requested regions
    selected = {region_name: poly for region_name, poly in named_regions if region_name in names}

    # Raise if a region name was not found
    missing = set(names) - set(selected)
    if missing:
        raise ValueError(f"Region name(s) not found: {sorted(missing)}")

    return selected


def _check_lonlat(named_regions):
    """Raise ValueError if any region coordinate is outside lon/lat range."""
    for region_name, poly in named_regions:
        # Skip empty polygons
        if poly.is_empty:
            continue

        # Get lon/lat bounds
        lon_min, lat_min, lon_max, lat_max = poly.bounds

        # Check if bounds are valid
        if lon_min < -180 or lon_max > 180 or lat_min < -90 or lat_max > 90:
            raise ValueError(
                f"Region {region_name!r} has coordinates outside lon/lat range (bounds "
                f"{poly.bounds}); regions must be in degrees, longitude in [-180, 180]. For a "
                "GeoDataFrame with an unknown CRS, set it first with gdf.set_crs(...)."
            )
    return named_regions


def _to_lonlat(geo):
    """Reproject a GeoDataFrame/GeoSeries to EPSG:4326. If no CRS is given, assume lon/lat."""
    if geo.crs is None:
        # No CRS given -> warn and use lon/lat
        logger.warning("Regions have no CRS; assuming lon/lat degrees (EPSG:4326)")
        _check_lonlat(list(zip(range(len(geo)), geo.geometry)))
        return geo

    if geo.crs != "EPSG:4326":
        # Convert all CRS to lon/lat (EPSG:4326)
        return geo.to_crs("EPSG:4326")
    return geo


def _parse_regions(regions, region_name_col):
    """Return a list of ``(name, shapely.Polygon)`` tuples from any input format."""
    Polygon = import_optional("shapely.geometry", "geo", "regions").Polygon

    # Regions as dict
    if isinstance(regions, dict):
        result = []
        for region_name, geom in regions.items():
            poly = geom if hasattr(geom, "contains") else Polygon(geom)
            result.append((region_name, poly))
        return _check_lonlat(result)

    # Regions as CSV
    path = Path(regions) if isinstance(regions, (str, Path)) else None
    if path is not None and path.suffix.lower() == ".csv":
        wkt = import_optional("shapely.wkt", "geo", "regions")
        csv_df = pd.read_csv(path)
        name_col = find_col(csv_df, region_name_col)
        return _check_lonlat([
            (row[name_col], wkt.loads(row["geometry"]))
            for _, row in csv_df.iterrows()
        ])

    # Regions as shapefile
    if path is not None and path.suffix.lower() == ".shp":
        gpd = import_optional("geopandas", "geo", "reading shapefile regions")
        gdf = _to_lonlat(gpd.read_file(path))
        name_col = find_col(gdf, region_name_col)
        return [(row[name_col], row.geometry) for _, row in gdf.iterrows()]

    # Regions as gpd
    try:
        import geopandas as gpd
        if isinstance(regions, gpd.GeoSeries):
            return list(_to_lonlat(regions).items())
        if isinstance(regions, gpd.GeoDataFrame):
            gdf = _to_lonlat(regions)
            name_col = find_col(gdf, region_name_col)
            return [(row[name_col], row.geometry) for _, row in gdf.iterrows()]
    except ImportError:
        pass

    raise ValueError(
        f"Cannot parse regions of type {type(regions).__name__}. "
        "Expected dict, CSV path, shapefile path, or GeoDataFrame."
    )


def load_jenniges_provinces(path: str | Path | None = None, depth: float | None = None) -> pd.DataFrame:
    """Load Jenniges biogeochemical provinces from a cluster CSV file.

    The CSV must have columns ``LONGITUDE``, ``LATITUDE``,
    ``LEV_M`` and ``label``. The standard file is ``cluster_set.csv``
    from `Zenodo record 15201767 <https://zenodo.org/records/15201767>`_.

    Args:
        path: Path to the cluster CSV file. ``None`` uses the path in
            ``JENNIGES_CSV_PATH`` (environment variable or ``.env`` file).
        depth: Depth level [m] to select. When ``None`` all depths
            are returned. Uses closest available level if exact match
            is unavailable.
    Returns:
        pandas.DataFrame: The grid cells with ``LONGITUDE``, ``LATITUDE``, ``LEV_M`` and ``label``
            (one depth level if *depth* is given).
    Raises:
        EnvironmentError: If no path is given and ``JENNIGES_CSV_PATH`` is not set.
        FileNotFoundError: If the file does not exist.
    """
    # Check if file exists
    path = Path(resolve_path(path, "JENNIGES_CSV_PATH", "Jenniges provinces CSV file"))
    if not path.exists():
        raise FileNotFoundError(f"Jenniges provinces file not found: {path}")

    # Load Jenniges regions
    df = pd.read_csv(path)
    for col in ("LONGITUDE", "LATITUDE", "label"):
        if col not in df.columns:
            raise ValueError(f"Expected column {col!r} not found in {path.name}")
    if depth is not None and "LEV_M" in df.columns:
        available = df["LEV_M"].unique()
        closest = float(available[np.abs(available - depth).argmin()])
        if closest != depth:
            logger.info(
                "load_jenniges_provinces: Requested depth %.1f m, "
                "using closest available %.1f m", depth, closest,
            )
        df = df[df["LEV_M"] == closest].copy()
    return df


def classify_from_grid(df: pd.DataFrame, grid_df: pd.DataFrame,
                       lon_col: str = "LONGITUDE", lat_col: str = "LATITUDE",
                       grid_lon_col: str = "LONGITUDE",
                       grid_lat_col: str = "LATITUDE",
                       label_col: str = "label",
                       output_col: str = "label",
                       time_col: str | None = None,
                       grid_time_col: str | None = None) -> pd.DataFrame:
    """Classify observations against a labelled grid by nearest-neighbour lookup.

    Finds the closest grid point (unit-sphere k-d tree, works at any latitude
    and across +-180°) and copies its label.

    If *time_col* is given, each sample is first matched to its nearest
    time step in *grid_time_col*. Then, spatial neighbours are searched
    only in that time step.

    Args:
        df: Observation DataFrame with lon/lat columns.
        grid_df: Labelled grid (e.g. from
            :func:`load_jenniges_provinces` or :func:`load_biomes`).
        lon_col: Longitude column in *df*.
        lat_col: Latitude column in *df*.
        grid_lon_col: Longitude column in *grid_df*.
        grid_lat_col: Latitude column in *grid_df*.
        label_col: Label column in *grid_df*.
        output_col: Name of the new column added to the result.
        time_col: Time column in *df* (e.g. year) to match against
            *grid_time_col*. Omit for a purely spatial grid.
        grid_time_col: Time column in *grid_df*. Defaults to
            *time_col* if *time_col* is given.
    Returns:
        pandas.DataFrame: Copy of *df* with an added *output_col* column.
    """
    # Resolve column names (insensitive to casing)
    lon_col = find_col(df, lon_col)
    lat_col = find_col(df, lat_col)
    time_col = find_col(df, time_col)
    grid_lon_col = find_col(grid_df, grid_lon_col)
    grid_lat_col = find_col(grid_df, grid_lat_col)
    label_col = find_col(grid_df, label_col)

    result = df.copy()

    # Spatial nearest neighbours (if no time_col is given)
    if time_col is None:
        result[output_col] = _nearest_labels(
            obs_lon=df[lon_col].values,
            obs_lat=df[lat_col].values,
            grid_lon=grid_df[grid_lon_col].values,
            grid_lat=grid_df[grid_lat_col].values,
            grid_labels=grid_df[label_col].values,
        )
        return result

    # Temporal nearest neighbours
    grid_time_col = find_col(grid_df, grid_time_col or time_col)
    grid_times = np.sort(grid_df[grid_time_col].unique().astype(float))  # all sorted grid times
    obs_times = df[time_col].values.astype(float)  # all observation times
    nearest_times = grid_times[np.abs(obs_times[:, None] - grid_times[None, :]).argmin(axis=1)]

    # Compute spatial nearest neighbours per time step
    labels = np.empty(len(df), dtype=grid_df[label_col].values.dtype)
    for t in grid_times:
        # Check if current time step has data
        mask = nearest_times == t
        if not mask.any():
            continue

        # Filter for current time step
        grid_slice = grid_df[grid_df[grid_time_col] == t]

        # Spatial nearest neighbours
        labels[mask] = _nearest_labels(
            obs_lon=df.loc[mask, lon_col].values,
            obs_lat=df.loc[mask, lat_col].values,
            grid_lon=grid_slice[grid_lon_col].values,
            grid_lat=grid_slice[grid_lat_col].values,
            grid_labels=grid_slice[label_col].values,
        )
    result[output_col] = labels
    return result


def _nearest_labels(obs_lon, obs_lat, grid_lon, grid_lat, grid_labels):
    """Nearest-neighbour label lookup on the unit sphere (works at any latitude and across +-180°)."""
    from scipy.spatial import cKDTree

    # Build a k-d tree on unit sphere coordinates
    tree = cKDTree(_to_unit_sphere(grid_lon.astype(float), grid_lat.astype(float)))

    # Return the one nearest neighbour for each observation
    _, idxs = tree.query(_to_unit_sphere(obs_lon.astype(float), obs_lat.astype(float)), k=1)
    return grid_labels[idxs]
