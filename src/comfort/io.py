"""High-level I/O helpers for reading and subsetting COMFORT parameter data."""
from __future__ import annotations

__all__ = [
    "connect",
    "describe_variables",
    "info",
    "iter_comfort",
    "list_cruises",
    "list_parameters",
    "load_comfort",
    "plan_chunks",
    "read_parameter",
    "read_station",
    "subset_region",
]

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import xarray as xr
    import geopandas as gpd

from .profile_analysis import interpolate_depth_levels
from .database.information import get_names_of_all_parameter_tables, param_label, param_table_name
from .geo import region_bbox, water_mass_masks
from .qc import QualityFlags, build_where_clause, qc_conditions
from .util.columns import find_col
from .util.optional import import_optional
from .util.paths import resolve_path
from .util.sqlite_utils import validate_identifier
from .util.types import DensityFallback, InterpMethod, LoadOutput, OnMissing, check_choice, check_timestamp, parse_timestamps

logger = logging.getLogger(__name__)


def _refine_to_region(df, region, region_name_col):
    """Drop rows outside the exact region polygon(s), e.g. after SQL-level bounding box filtering."""
    # Nothing to refine without a region or data
    if region is None or df.empty:
        return df

    # Filter for exact regions
    return df[water_mass_masks(df, region, region_name_col=region_name_col)["region"].notna()]


@contextmanager
def connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Open a connection to the COMFORT SQLite database and close it on exit.

    Args:
        db_path: Path to the COMFORT SQLite database. ``None`` uses the path in ``COMFORT_DB_PATH``.
    Yields:
        sqlite3.Connection
    Raises:
        EnvironmentError: If no path is given and ``COMFORT_DB_PATH`` is not set.
        FileNotFoundError: If the database file does not exist.
    """
    # Get the database path
    db_path = resolve_path(db_path, "COMFORT_DB_PATH", "COMFORT database")

    # Check if the DB file exists
    if not Path(db_path).is_file():
        raise FileNotFoundError(f"COMFORT database not found: {db_path}")
    conn = sqlite3.connect(db_path)
    try:
        yield conn
    finally:
        conn.close()


def _open(db_path_or_conn: str | Path | sqlite3.Connection | None = None):
    """Context manager that yields an open connection to the DB.

    A path (or ``None``, see :func:`connect`) is opened with :func:`connect` and closed on exit.
    A connection given by the caller is yielded as is and stays open.
    """
    if isinstance(db_path_or_conn, sqlite3.Connection):
        return nullcontext(db_path_or_conn)
    return connect(db_path_or_conn)


# Columns of the info()/describe_variables() summaries (used for empty results)
_INFO_COLUMNS = ["parameter", "n_samples", "depth_min_m", "depth_max_m", "date_min", "date_max"]
_DESCRIBE_COLUMNS = ["parameter", "n_samples", "n_stations", "n_profiles", "n_instruments",
                     "depth_min_m", "depth_max_m", "val_min", "val_max",
                     "units", "instruments", "platforms"]


def info(db_path_or_conn: str | Path | sqlite3.Connection | None = None) -> pd.DataFrame:
    """Return and log a quick summary of the COMFORT database without loading data.

    Shows parameter names, row counts, depth range and date range.

    Args:
        db_path_or_conn: Path to the COMFORT SQLite database or an existing open connection.
            ``None`` uses the path in ``COMFORT_DB_PATH`` (environment variable or ``.env`` file).
    Returns:
        pandas.DataFrame: Summary table (one row per parameter).
    Raises:
        EnvironmentError: If no path is given and ``COMFORT_DB_PATH`` is not set.
        FileNotFoundError: If a path is given and the database file does not exist.
    """
    with _open(db_path_or_conn) as conn:
        params = list_parameters(conn)
        if not params:
            logger.warning("info: No parameter tables found")
            return pd.DataFrame(columns=_INFO_COLUMNS)

        # Collect sample count and depth/date range per parameter
        rows = []
        for param in params:
            validate_identifier(param)
            table = param_table_name(param)
            cur = conn.cursor()

            # Count rows and get the depth range
            cur.execute(
                f"SELECT COUNT(*), MIN(LEV_M), MAX(LEV_M) FROM {table};"
            )
            n, dmin, dmax = cur.fetchone()

            # Get date range via station join
            cur.execute(
                f"SELECT MIN(s.DATEANDTIME), MAX(s.DATEANDTIME) "
                f"FROM {table} p JOIN station s ON p.ID = s.ID;"
            )
            date_min, date_max = cur.fetchone()

            rows.append({
                "parameter": param,
                "n_samples": n,
                "depth_min_m": dmin,
                "depth_max_m": dmax,
                "date_min": date_min,
                "date_max": date_max,
            })

        result = pd.DataFrame(rows)
        logger.info(result.to_string(index=False))
        return result


def list_parameters(db_path_or_conn: str | Path | sqlite3.Connection | None = None) -> list[str]:
    """Return the names of all ``P_*`` parameter tables (without the ``P_`` prefix).

    Args:
        db_path_or_conn: Path to the COMFORT SQLite database or an existing open connection.
            ``None`` uses the path in ``COMFORT_DB_PATH``.
    Returns:
        list[str]: Parameter names, e.g. ``['NITRATE', 'OXYGEN', ...]``.
    Raises:
        EnvironmentError: If no path is given and ``COMFORT_DB_PATH`` is not set.
        FileNotFoundError: If a path is given and the database file does not exist.
    """
    with _open(db_path_or_conn) as conn:
        return [param_label(table_name) for table_name in get_names_of_all_parameter_tables(conn)]


def list_cruises(db_path_or_conn: str | Path | sqlite3.Connection | None = None, *,
                 lon_min: float | None = None, lon_max: float | None = None,
                 lat_min: float | None = None, lat_max: float | None = None,
                 date_min: str | None = None, date_max: str | None = None) -> pd.DataFrame:
    """List the cruises with stations in an area and time range, e.g. to pick ``cruise_ids``
    for :func:`load_comfort`.

    Args:
        db_path_or_conn: Path to the COMFORT SQLite database or an existing open connection.
            ``None`` uses the path in ``COMFORT_DB_PATH``.
        lon_min: Minimum longitude [°E].
        lon_max: Maximum longitude [°E].
        lat_min: Minimum latitude [°N].
        lat_max: Maximum latitude [°N].
        date_min: Start (inclusive) as 'YYYY-MM-DD HH:MM:SS' or a datetime-like object.
        date_max: End (inclusive, the whole second counts) as 'YYYY-MM-DD HH:MM:SS' or a
            datetime-like object.
    Returns:
        pandas.DataFrame: One row per cruise with columns ``CRUISE_ID``, ``EXPOCODE``,
            ``CRUISE_NUMBER``, ``n_stations``, ``date_min`` and ``date_max``, sorted by
            ``date_min``.
    Raises:
        ValueError: If a date string is invalid.
        EnvironmentError: If no path is given and ``COMFORT_DB_PATH`` is not set.
        FileNotFoundError: If a path is given and the database file does not exist.
    """
    # Filter the stations (not the CRUISE bounding box, which can include the query rectangle without a station contained)
    conditions: list[str] = []
    params: list = []
    _append_geo_conditions(
        conditions, params, "s.", "s.", "p.", "s.",
        lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max,
        depth_min=None, depth_max=None, date_min=date_min, date_max=date_max,
    )
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    # Aggregate the stations per cruise, then add the cruise names
    query = (
        f"SELECT a.CRUISE_ID, c.EXPOCODE, c.CRUISE_NUMBER, a.n_stations, a.date_min, a.date_max "
        f"FROM (SELECT s.CRUISE_ID, COUNT(*) AS n_stations, "
        f"strftime('%Y-%m-%d %H:%M:%S', MIN(s.DATEANDTIME)) AS date_min, "
        f"strftime('%Y-%m-%d %H:%M:%S', MAX(s.DATEANDTIME)) AS date_max "
        f"FROM station s {where} GROUP BY s.CRUISE_ID) a "
        f"LEFT JOIN CRUISE c ON c.ID = a.CRUISE_ID "
        f"ORDER BY a.date_min, a.CRUISE_ID"
    )
    with _open(db_path_or_conn) as conn:
        return pd.read_sql_query(query, conn, params=params)


def read_parameter(conn: sqlite3.Connection, parameter: str, *,
                   quality_flags: QualityFlags | None = None,
                   profiles: list[int] | None = None,
                   cruise_ids: int | list[int] | None = None,
                   lon_min: float | None = None, lon_max: float | None = None,
                   lat_min: float | None = None, lat_max: float | None = None,
                   depth_min: float | None = None, depth_max: float | None = None,
                   date_min: str | None = None, date_max: str | None = None,
                   region: dict | str | Path | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
                   region_name_col: str = "name",
                   limit: int | None = None,
                   extra_station_cols: list[str] | None = None) -> pd.DataFrame:
    """Read a P_* parameter table as a DataFrame with optional QC filtering.

    The ``station`` table is always joined, so the ``LONGITUDE``, ``LATITUDE``,
    ``DATEANDTIME`` and ``CRUISE_ID`` columns are always included.

    Args:
        conn: Connection to the database.
        parameter: Parameter name. Insensitive to casing and ``P_`` prefix.
        quality_flags: QC filters, e.g. ``QC_GOOD``.
        profiles: Profile numbers to load. ``None`` loads all.
        cruise_ids: One or more cruise IDs. ``None`` (default) loads all cruises, an empty list loads none.
        lon_min: Minimum longitude [degrees E].
        lon_max: Maximum longitude [degrees E].
        lat_min: Minimum latitude [degrees N].
        lat_max: Maximum latitude [degrees N].
        depth_min: Minimum depth [m].
        depth_max: Maximum depth [m].
        date_min: Start (inclusive) as 'YYYY-MM-DD HH:MM:SS' or a datetime-like object.
        date_max: End (inclusive, the whole second counts) as 'YYYY-MM-DD HH:MM:SS' or a
            datetime-like object.
        region: Restrict to an arbitrary polygon (e.g. an ocean basin or a
            Longhurst province) instead of or in addition to the lon/lat box above.
            Use :func:`comfort.geo.select_regions` to select one or more named regions.
        region_name_col: Region name column for *region*.
        limit: Maximum number of rows to return (the first rows in
            table order). ``None`` returns all. Useful as a safeguard for
            large tables. A warning is logged when rows were cut.
        extra_station_cols: Additional ``station`` columns to
            include (e.g. ``["ST_NUMBER_ORIGIN"]``).
    Returns:
        pandas.DataFrame: One row per sample with columns ``P_*``, ``LONGITUDE``, ``LATITUDE``,
            ``DATEANDTIME``, ``CRUISE_ID`` (and *extra_station_cols*).
    """
    # Bounding box of the region (ANDed with the explicit bounds in the SQL query)
    region_box = region_bbox(region, region_name_col) if region is not None else None

    # Get the data from the database
    df = _read_with_geo(conn, parameter, quality_flags,
                        lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max,
                        depth_min=depth_min, depth_max=depth_max, date_min=date_min, date_max=date_max,
                        limit=limit, region_box=region_box, cruise_ids=cruise_ids,
                        profiles=profiles, extra_station_cols=extra_station_cols)

    # Refine SQL's bbox to exact region polygon
    return _refine_to_region(df, region, region_name_col)


def read_station(conn: sqlite3.Connection) -> pd.DataFrame:
    """Read the station metadata table as a DataFrame.

    Args:
        conn: Connection to the database.
    Returns:
        pandas.DataFrame: One row per station, ``DATEANDTIME`` cut to seconds.
    """
    df = pd.read_sql_query("SELECT * FROM STATION;", conn)
    if "DATEANDTIME" in df.columns:
        df["DATEANDTIME"] = df["DATEANDTIME"].str.slice(0, 19)
    return df


def describe_variables(db_path_or_conn: str | Path | sqlite3.Connection | None = None,
                       parameters: list[str] | None = None,
                       quality_flags: QualityFlags | None = None) -> pd.DataFrame:
    """Summarise available parameters: sample counts, depth range, value range,
    units, instruments and platforms.

    Lookup tables (``UNITS``, ``INSTRUMENT``, ``PLATFORM``) resolve IDs to
    human-readable names when present; otherwise IDs are shown as strings.
    Parameters with multiple distinct values show all names separated by ``/``.

    Args:
        db_path_or_conn: Path to the COMFORT SQLite database or an existing open connection.
            ``None`` uses the path in ``COMFORT_DB_PATH``.
        parameters: Parameter names. Insensitive to casing and ``P_`` prefix.
            ``None`` describes all available parameters.
        quality_flags: Optional QC filters applied
            when counting samples and computing ranges.
    Returns:
        pandas.DataFrame: One row per parameter with columns
            ``[parameter, n_samples, n_stations, n_profiles, n_instruments,
            depth_min_m, depth_max_m, val_min, val_max,
            units, instruments, platforms]``.
    Raises:
        EnvironmentError: If no path is given and ``COMFORT_DB_PATH`` is not set.
        FileNotFoundError: If a path is given and the database file does not exist.
        ValueError: If a requested parameter has no table in the database.
    """
    with _open(db_path_or_conn) as conn:
        # Get a list of all parameters
        all_params = list_parameters(conn)

        # Iterate over given parameters
        if parameters is not None:
            # Canonical names (case and P_ prefix do not matter), each only once
            params = list(dict.fromkeys(param_label(p) for p in parameters))

            # Fail if parameters are unknown
            unknown = set(params) - set(all_params)
            if unknown:
                raise ValueError(f"Unknown parameters: {sorted(unknown)}")
        else:
            params = all_params

        # Warn if no parameter left
        if not params:
            logger.warning("describe_variables: No parameter tables found")
            return pd.DataFrame(columns=_DESCRIBE_COLUMNS)

        # Compute aggregate statistics per parameter
        where = build_where_clause(quality_flags)
        qc_where_aliased = build_where_clause(quality_flags, "p")
        has_platform_id = _station_has_column(conn, "PLATFORM_ID")

        rows = []
        for param in params:
            # Validate identifier
            validate_identifier(param)

            # Define table name
            table = param_table_name(param)

            # Fetch parameter statistics
            cur = conn.cursor()
            cur.execute(
                f"SELECT COUNT(*), COUNT(DISTINCT ID), "
                f"COUNT(DISTINCT INSTRUMENT_ID), "
                f"MIN(LEV_M), MAX(LEV_M), MIN(VAL), MAX(VAL) "
                f"FROM {table} {where};"
            )
            n, n_sta, n_inst, dmin, dmax, vmin, vmax = cur.fetchone()

            # Count distinct (ID, PROFILE_NUMBER) pairs - PROFILE_NUMBER is only unique within a station
            cur.execute(
                f"SELECT COUNT(*) FROM "
                f"(SELECT DISTINCT ID, PROFILE_NUMBER FROM {table} {where});"
            )
            n_prof = cur.fetchone()[0]

            # Get IDs of units and instruments
            cur.execute(f"SELECT DISTINCT UNITS_ID FROM {table} {where};")
            unit_ids = [row[0] for row in cur.fetchall() if row[0] is not None]
            cur.execute(f"SELECT DISTINCT INSTRUMENT_ID FROM {table} {where};")
            inst_ids = [row[0] for row in cur.fetchall() if row[0] is not None]

            # Get platform IDs via station join
            platform_ids: list[int] = []
            if has_platform_id:
                cur.execute(
                    f"SELECT DISTINCT s.PLATFORM_ID "
                    f"FROM {table} p JOIN station s ON p.ID = s.ID "
                    f"{qc_where_aliased};"
                )
                platform_ids = [row[0] for row in cur.fetchall() if row[0] is not None]

            rows.append({
                "parameter": param,
                "n_samples": n,
                "n_stations": n_sta,
                "n_profiles": n_prof,
                "n_instruments": n_inst,
                "depth_min_m": dmin,
                "depth_max_m": dmax,
                "val_min": vmin,
                "val_max": vmax,
                "units_ids": unit_ids,
                "instrument_ids": inst_ids,
                "platform_ids": platform_ids,
            })
        result = pd.DataFrame(rows)

        # Resolve unit IDs to names
        id_to_unit = _load_lookup_map(conn, "UNITS", "ID", "NAME_SHORT")
        result["units"] = result["units_ids"].apply(lambda ids: _join_names(ids, id_to_unit))
        # Warn about mixed units
        for _, row in result.iterrows():
            if len(row["units_ids"]) > 1:
                logger.warning(
                    "%s contains %d different units (%s) - values may not be comparable",
                    row["parameter"], len(row["units_ids"]), row["units"],
                )
        result = result.drop(columns="units_ids")

        # Resolve instrument IDs to names
        id_to_instrument = _load_lookup_map(conn, "INSTRUMENT")
        result["instruments"] = result["instrument_ids"].apply(lambda ids: _join_names(ids, id_to_instrument))
        result = result.drop(columns="instrument_ids")

        # Resolve platform IDs to names
        id_to_platform = _load_lookup_map(conn, "PLATFORM")
        result["platforms"] = result["platform_ids"].apply(lambda ids: _join_names(ids, id_to_platform))
        result = result.drop(columns="platform_ids")

        return result


def _load_lookup_map(conn, table: str, id_col: str = "ID", name_col: str = "NAME") -> dict:
    """Return a dict mapping id_col -> name_col, or {} when the table is absent."""
    from .database.information import does_table_exist

    # Check if table exists
    if not does_table_exist(conn, table):
        return {}
    cur = conn.cursor()

    # Get table info
    cur.execute(f"PRAGMA table_info({table});")
    columns = {row[1].upper() for row in cur.fetchall()}

    # Check for missing columns
    if id_col.upper() not in columns or name_col.upper() not in columns:
        logger.debug("_load_lookup_map: %s lacks %s/%s", table, id_col, name_col)
        return {}

    cur.execute(f"SELECT {id_col}, {name_col} FROM {table};")
    return {row[0]: row[1] for row in cur.fetchall()}


def _station_has_column(conn, column: str) -> bool:
    """Check whether the station table has a given column."""
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(station);")
    return any(row[1].upper() == column.upper() for row in cur.fetchall())


class _Lookups(NamedTuple):
    """Name maps for the xarray coordinates and unit attributes of load_comfort."""
    instrument: dict
    platform: dict
    units: dict
    station_platform: dict


def _load_lookups(conn) -> _Lookups:
    """Read the instrument, platform and unit ID->name maps and the station->platform_id map."""
    # Station -> platform_id mapping (if column exists)
    station_platform: dict[int, int] = {}
    if _station_has_column(conn, "PLATFORM_ID"):
        cur = conn.cursor()
        cur.execute("SELECT ID, PLATFORM_ID FROM station;")
        station_platform = {row[0]: row[1] for row in cur.fetchall() if row[1] is not None}

    return _Lookups(
        instrument=_load_lookup_map(conn, "INSTRUMENT"),
        platform=_load_lookup_map(conn, "PLATFORM"),
        units=_load_lookup_map(conn, "UNITS", "ID", "NAME_SHORT"),
        station_platform=station_platform,
    )


def subset_region(df: pd.DataFrame, *,
                  lon_min: float | None = None, lon_max: float | None = None,
                  lat_min: float | None = None, lat_max: float | None = None,
                  depth_min: float | None = None, depth_max: float | None = None,
                  date_min: str | None = None, date_max: str | None = None,
                  region: dict | str | Path | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
                  region_name_col: str = "name") -> pd.DataFrame:
    """Filter a DataFrame to a geographic, depth and/or time region.

    Columns are looked up insensitive to casing: LONGITUDE, LATITUDE, LEV_M, DATEANDTIME.

    Args:
        df: Parameter or station DataFrame.
        lon_min: Minimum longitude in degrees E.
        lon_max: Maximum longitude in degrees E.
        lat_min: Minimum latitude in degrees N.
        lat_max: Maximum latitude in degrees N.
        depth_min: Minimum depth in metres.
        depth_max: Maximum depth in metres.
        date_min: Start (inclusive) as 'YYYY-MM-DD HH:MM:SS' or a datetime-like object.
        date_max: End (inclusive, the whole second counts) as 'YYYY-MM-DD HH:MM:SS' or a
            datetime-like object.
        region: Restrict to an arbitrary polygon (e.g. an ocean basin or a
            Longhurst province) instead of or in addition to the lon/lat box above.
            Use :func:`comfort.geo.select_regions` to select one or more named regions.
        region_name_col: Region name column for *region*.
    Returns:
        pandas.DataFrame: Filtered copy.
    Raises:
        KeyError: If a requested bound or *region* needs a column that *df* does not have.
    """
    # Spatial and depth bounds, a missing column raises
    mask = pd.Series(True, index=df.index)
    for col, lower, upper in (("LONGITUDE", lon_min, lon_max),
                              ("LATITUDE", lat_min, lat_max),
                              ("LEV_M", depth_min, depth_max)):
        if lower is None and upper is None:
            # No bounds
            continue

        # Get the required column
        values = df[find_col(df, col)]
        if lower is not None:
            # Apply lower threshold
            mask &= values >= lower
        if upper is not None:
            # Apply upper threshold
            mask &= values <= upper

    # Date range filter
    if date_min is not None or date_max is not None:
        # Check if bounds are valid timestamps
        for name, bound in (("date_min", date_min), ("date_max", date_max)):
            if bound is not None:
                check_timestamp(bound, name)

        # Convert timestamps to datetime format
        dates = parse_timestamps(df[find_col(df, "DATEANDTIME")])
        if date_min is not None:
            # Apply lower threshold
            mask &= dates >= pd.Timestamp(date_min)
        if date_max is not None:
            # Apply upper threshold
            mask &= dates <= pd.Timestamp(date_max)

    # Exact polygon filter (in addition to the explicit bounds above)
    return _refine_to_region(df[mask].copy(), region, region_name_col)


def load_comfort(
        db_path_or_conn: str | Path | sqlite3.Connection | None = None,
        parameters: list[str] | None = None,
        *,
        quality_flags: QualityFlags | None = None,
        lon_min: float | None = None, lon_max: float | None = None,
        lat_min: float | None = None, lat_max: float | None = None,
        depth_min: float | None = None, depth_max: float | None = None,
        date_min: str | None = None, date_max: str | None = None,
        region: dict | str | Path | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
        region_name_col: str = "name",
        cruise_ids: int | list[int] | None = None,
        target_depths: np.ndarray | list[float] | None = None,
        max_gap: float | None = None,
        interp_method: InterpMethod = "pchip",
        output: LoadOutput = "xarray",
        convert_units: bool = False,
        use_density: bool = False,
        on_missing: OnMissing = "drop",
        density_fallback: DensityFallback = "constant",
        limit: int | None = None,
) -> xr.Dataset | dict[str, pd.DataFrame]:
    """Load COMFORT data into a filtered xarray Dataset or dict of DataFrames.

    All filtering (QC flags, spatial bounds, date range and cruises) is pushed to SQL
    so only the requested rows are loaded into memory (``P_* JOIN station``).

    If *target_depths* is specified, the profiles are interpolated onto
    those depths using the specified interpolation method *interp_method*
    and a maximum gap between depth *max_gap*.

    Args:
        db_path_or_conn: Path to the COMFORT
            SQLite database or an existing open connection. When a path is
            given, the connection is opened and closed automatically. When a
            connection is passed, it is left open. ``None`` uses the path in
            ``COMFORT_DB_PATH`` (environment variable or ``.env`` file).
        parameters: Parameter names. Insensitive to casing and ``P_`` prefix.
            The result uses the upper case name without prefix.
            ``None`` loads all available parameters.
        quality_flags: QC filter preset, e.g. :data:`comfort.qc.QC_GOOD`.
            ``None`` means no filtering.
        lon_min: Minimum longitude [degrees E].
        lon_max: Maximum longitude [degrees E].
        lat_min: Minimum latitude [degrees N].
        lat_max: Maximum latitude [degrees N].
        depth_min: Minimum depth [m].
        depth_max: Maximum depth [m].
        date_min: Start (inclusive) as 'YYYY-MM-DD HH:MM:SS' or a datetime-like object.
        date_max: End (inclusive, the whole second counts) as 'YYYY-MM-DD HH:MM:SS' or a
            datetime-like object.
        region: Restrict to an arbitrary polygon (e.g. an ocean basin or a
            Longhurst province) instead of or in addition to the lon/lat box above.
            Use :func:`comfort.geo.select_regions` to select one or more named regions.
        region_name_col: Region name column for *region*. See
            :func:`comfort.geo.water_mass_masks`.
        cruise_ids: One or more cruise IDs to filter for. ``None`` (default) loads all cruises, an empty list loads none.
        target_depths: Depth levels [m] to interpolate onto.
            ``None`` (default) skips interpolation.
        max_gap: Maximum allowed distance [m] between the two
            measured depths bracketing a target depth, forwarded to
            :func:`~comfort.profile_analysis.interpolate_depth_levels`.
            ``None`` (default) disables the check. Ignored when
            *target_depths* is ``None``.
        interp_method: Depth-interpolation method forwarded to
            :func:`~comfort.profile_analysis.interpolate_depth_levels`:
            ``"pchip"`` (default) or ``"linear"``. Ignored when
            *target_depths* is ``None``.
        output: ``"xarray"`` (default) returns an ``xr.Dataset``, ``"dict"``
            returns ``dict[parameter, pandas.DataFrame]``.
        convert_units: When ``True``, convert each parameter's values
            to its default unit using :class:`comfort.units.UnitsConverter`.
            The co-located ``temperature`` and/or ``salinity`` that the parameter's
            conversions need (see :meth:`comfort.units.UnitsConverter.required_inputs`)
            stay in the output as lower-case columns: Mean per station and depth, ``NaN``
            where absent.
        use_density: When ``True`` and ``convert_units=True``, use
            computed density for volumetric conversions instead of the
            constant 1.025 kg/L (COMFORT report Appendix C conventions:
            lab density at 22 °C for most parameters, in-situ-temperature
            density for chlorophyll and oxygen mL/L, both at atmospheric
            pressure. Needs temperature/salinity).
        on_missing: Policy for rows that cannot be converted when
            ``convert_units=True``: ``'drop'`` (default),
            ``'keep'`` (retain original value and UNITS_ID) or ``'raise'``.
        density_fallback: With ``use_density=True``, policy for rows whose
            density cannot be computed (missing/NaN salinity, temperature or
            position): ``'constant'`` (default, use 1.025 kg/L), ``'drop'`` or
            ``'raise'``. Counts are logged.
        limit: Maximum number of rows to return (the first rows in
            table order). ``None`` returns all. Useful as a safeguard for
            large tables. Applied to each parameter separately. A warning is
            logged when rows were cut.
    Returns:
        xarray.Dataset or dict[str, pandas.DataFrame].
        For the dict path each DataFrame has the measurement column named
        after the parameter (e.g. ``"NITRATE"``), not ``"VAL"``.
        The cruise of each sample is in the column ``CRUISE_ID`` (dict) or the
        coordinate ``cruise_id`` (xarray, prefixed like the others in the scattered case).
        For the scattered xarray path (``output="xarray",
        target_depths=None``), each parameter's coordinates are prefixed
        with its name (e.g. ``NITRATE_depth``, ``NITRATE_latitude``) since
        different parameters have independent observation dimensions.
        With *target_depths* and ``output="xarray"`` all parameters share one grid: every
        variable has the dimensions ``(profile, depth)``.
    Raises:
        ValueError: If a parameter is unknown, an option or date string is invalid or a
            conversion fails with ``on_missing='raise'`` or ``density_fallback='raise'``.
        ImportError: If ``output="xarray"`` and xarray is not installed (extra ``[grid]``).
        FileNotFoundError: If a path is given and the database file does not exist.
    """
    # Fail early on unknown options
    check_choice(output, LoadOutput, "output")
    check_choice(interp_method, InterpMethod, "interp_method")
    check_choice(on_missing, OnMissing, "on_missing")
    check_choice(density_fallback, DensityFallback, "density_fallback")

    # Fail before loading any data if xarray is needed but missing
    if output == "xarray":
        import_optional("xarray", "grid", 'load_comfort(output="xarray")')

    # Collect geo/temporal filter arguments (the region bounding box is ANDed with the explicit bounds in SQL)
    geo_kwargs = dict(
        lon_min=lon_min, lon_max=lon_max,
        lat_min=lat_min, lat_max=lat_max,
        depth_min=depth_min, depth_max=depth_max,
        date_min=date_min, date_max=date_max,
        region_box=region_bbox(region, region_name_col) if region is not None else None,
        cruise_ids=cruise_ids,
    )

    with _open(db_path_or_conn) as conn:
        parameters = _resolve_parameters(conn, parameters)

        # Resolve lookup tables for xarray coordinates
        lookups = _load_lookups(conn)

        # Build unit converter when requested
        _converter = None
        if convert_units:
            from .units import UnitsConverter
            _converter = UnitsConverter.from_connection(conn)

        # Track per-parameter unit IDs for xarray attrs
        _param_unit_ids: dict[str, set] = {}

        # Load each parameter with SQL-level filtering
        dfs = {}
        for param in parameters:
            loaded = _load_parameter(
                conn, param, converter=_converter, lookups=lookups, quality_flags=quality_flags,
                limit=limit, use_density=use_density, on_missing=on_missing,
                density_fallback=density_fallback, region=region, region_name_col=region_name_col,
                geo_kwargs=geo_kwargs,
            )
            if loaded is not None:
                dfs[param], _param_unit_ids[param] = loaded

    if not dfs:
        # No data was found
        logger.warning("load_comfort: No data found for the given filters")
        if output == "xarray":
            import xarray as xr
            return xr.Dataset()
        return {}

    # Return each profile at its native measured depths (if no target_depths given)
    if target_depths is None:
        if output == "dict":
            return dfs
        return _build_scattered_dataset(dfs, lookups=lookups, param_unit_ids=_param_unit_ids)

    # target_depths given: Project every parameter onto it
    depths = np.asarray(target_depths, dtype=float)
    interp_dfs = {
        param: interpolate_depth_levels(df, depths, value_col=param, depth_col="LEV_M", max_gap=max_gap, method=interp_method)
        for param, df in dfs.items()
    }
    if output == "dict":
        # Return dfs
        return interp_dfs

    # Build and return xarray dataset
    return _build_profile_dataset(dfs, interp_dfs=interp_dfs, depths=depths, lookups=lookups, param_unit_ids=_param_unit_ids)


def plan_chunks(
        db_path_or_conn: str | Path | sqlite3.Connection | None = None,
        parameters: list[str] | None = None,
        *,
        chunk_rows: int = 5_000_000,
        lon_min: float | None = None, lon_max: float | None = None,
        lat_min: float | None = None, lat_max: float | None = None,
        date_min: str | None = None, date_max: str | None = None,
        region: dict | str | Path | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
        region_name_col: str = "name",
        cruise_ids: int | list[int] | None = None,
) -> list[np.ndarray]:
    """Split the stations into chunks that can be loaded one at a time, see :func:`iter_comfort`.

    Stations with the same position and time (to the second) are always in the same chunk.
    Chunking is deterministic, so an interrupted run can continue at the chunk where it stopped.

    Args:
        db_path_or_conn: Path to the COMFORT SQLite database or an existing open connection.
            ``None`` uses the path in ``COMFORT_DB_PATH``.
        parameters: Parameter names used to estimate the size of a chunk. ``None`` uses all.
        chunk_rows: Target number of rows per chunk, summed over *parameters* and counted before
            QC and depth filtering. A group of stations with more rows gets its own chunk.
        lon_min, lon_max, lat_min, lat_max, date_min, date_max, region, region_name_col,
            cruise_ids: Station filters, as in :func:`load_comfort`.
    Returns:
        list[numpy.ndarray]: One array of station IDs per chunk, stations without data left out.
    Raises:
        ValueError: If *chunk_rows* is smaller than 1 or a parameter is unknown.
    """
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be >= 1, got {chunk_rows}")

    # Prepare to filter the stations in SQL
    conditions: list[str] = []
    params: list = []
    _append_geo_conditions(
        conditions, params, "s.", "s.", "s.", "s.",
        lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max,
        depth_min=None, depth_max=None, date_min=date_min, date_max=date_max,
        region_box=region_bbox(region, region_name_col) if region is not None else None,
        cruise_ids=cruise_ids,
    )
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    with _open(db_path_or_conn) as conn:
        parameters = _resolve_parameters(conn, parameters)

        # Read ID, longitude, latitude and time of all matching stations, ordered by ID
        # (same time formatting as in _read_with_geo, so that equal times there are equal here)
        stations = pd.read_sql_query(
            f"SELECT s.ID, s.LONGITUDE, s.LATITUDE, "
            f"strftime('%Y-%m-%d %H:%M:%S', s.DATEANDTIME) AS DATEANDTIME FROM station s {where} ORDER BY s.ID",
            conn, params=params,
        )

        # Count rows per station
        n_rows = pd.Series(0, index=stations["ID"].to_numpy(), dtype=np.int64)  # init count df
        station_filter, filter_params = "", []

        if conditions and len(stations) < 100_000:
            # Few stations survived the filter -> Count only the rows belonging to those stations
            station_filter = "WHERE ID IN (SELECT value FROM json_each(?))"
            filter_params = [json.dumps(stations["ID"].tolist())]

        for param in parameters:
            logger.info("plan_chunks: Counting %s rows...", param)
            table = param_table_name(param)
            validate_identifier(table)
            # Count rows per station
            counts = pd.read_sql_query(f"SELECT ID, COUNT(*) AS n FROM {table} {station_filter} GROUP BY ID",
                                       conn, params=filter_params)
            # Summing row counts per station
            n_rows = n_rows.add(counts.set_index("ID")["n"].reindex(n_rows.index, fill_value=0))

    if stations.empty:
        return []

    # Stations sharing position and time get into the same group
    stations["group"] = stations.groupby(["LONGITUDE", "LATITUDE", "DATEANDTIME"], sort=False, dropna=False).ngroup()
    stations["n_rows"] = n_rows.to_numpy()

    # Fill the chunks for every group of stations
    chunk_of_group = []
    chunk, size = 0, 0
    for group_rows in stations.groupby("group")["n_rows"].sum().to_numpy():
        if size and size + group_rows > chunk_rows:
            # Start new chunk if the number of rows exceeds chunk_rows
            chunk, size = chunk + 1, 0
        # Append rows to chunk
        chunk_of_group.append(chunk)
        size += group_rows
    stations["chunk"] = np.asarray(chunk_of_group)[stations["group"]]

    # Leave out chunks and stations without any data
    stations = stations[stations["n_rows"] > 0]
    return [group["ID"].to_numpy() for _, group in stations.groupby("chunk")]


def iter_comfort(
        db_path_or_conn: str | Path | sqlite3.Connection | None = None,
        parameters: list[str] | None = None,
        *,
        chunks: list[np.ndarray] | None = None,
        chunk_rows: int = 5_000_000,
        quality_flags: QualityFlags | None = None,
        lon_min: float | None = None, lon_max: float | None = None,
        lat_min: float | None = None, lat_max: float | None = None,
        depth_min: float | None = None, depth_max: float | None = None,
        date_min: str | None = None, date_max: str | None = None,
        region: dict | str | Path | gpd.GeoDataFrame | gpd.GeoSeries | None = None,
        region_name_col: str = "name",
        cruise_ids: int | list[int] | None = None,
        convert_units: bool = False,
        use_density: bool = False,
        on_missing: OnMissing = "drop",
        density_fallback: DensityFallback = "constant",
) -> Iterator[dict[str, pd.DataFrame]]:
    """Like :func:`load_comfort` (``output="dict"``), but one chunk at a time.
    A station, and stations with the same position and time, are never split between chunks.
    Every parameter is in every chunk, as an empty DataFrame if there is no data.

    Args:
        chunks: From :func:`plan_chunks` (or a slice of it, to resume). ``None`` plans them.
        chunk_rows: See :func:`plan_chunks`. Ignored if *chunks* is given.
        Other arguments: As in :func:`load_comfort`.
    Yields:
        dict[str, pandas.DataFrame]: Parameter name -> DataFrame.
    """
    # Fail early on unknown options
    check_choice(on_missing, OnMissing, "on_missing")
    check_choice(density_fallback, DensityFallback, "density_fallback")

    with _open(db_path_or_conn) as conn:
        parameters = _resolve_parameters(conn, parameters)

        # If no chunks (chunk=list of station IDs) are given, plan them
        if chunks is None:
            chunks = plan_chunks(
                conn, parameters, chunk_rows=chunk_rows, lon_min=lon_min, lon_max=lon_max,
                lat_min=lat_min, lat_max=lat_max, date_min=date_min, date_max=date_max,
                region=region, region_name_col=region_name_col, cruise_ids=cruise_ids,
            )

        # Read lookup tables and init units converter
        lookups = _load_lookups(conn)
        converter = None
        if convert_units:
            from .units import UnitsConverter
            converter = UnitsConverter.from_connection(conn)

        # Filters that are the same for all chunks
        geo_kwargs = dict(
            lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max,
            depth_min=depth_min, depth_max=depth_max, date_min=date_min, date_max=date_max,
            region_box=region_bbox(region, region_name_col) if region is not None else None,
            cruise_ids=cruise_ids,
        )

        # Iterate over chunks
        for i, station_ids in enumerate(chunks):
            logger.info("iter_comfort: Chunk %d of %d (%d stations)", i + 1, len(chunks), len(station_ids))

            # Load rows of the chunk's stations per parameter
            # (yield -> wait until caller requests next chunk -> only one chunk is in memory)
            yield {
                param: _load_parameter(
                    conn, param, converter=converter, lookups=lookups, quality_flags=quality_flags,
                    limit=None, use_density=use_density, on_missing=on_missing,
                    density_fallback=density_fallback, region=region, region_name_col=region_name_col,
                    geo_kwargs={**geo_kwargs, "station_ids": station_ids},
                    keep_empty=True,  # empty parameters get an empty df
                )[0]
                for param in parameters
            }


def _resolve_parameters(conn, parameters: list[str] | None) -> list[str]:
    """Return the canonical parameter names (None returns all parameter names), raise for unknown ones."""
    # Default to all available parameters
    available = list_parameters(conn)

    # If None, return all parameters
    if parameters is None:
        return available

    # Canonical names (case and P_ prefix do not matter), each only once
    parameters = list(dict.fromkeys(param_label(p) for p in parameters))

    # Fail (before loading anything) if a requested parameter table is missing
    unknown = {p for p in parameters if p not in available}
    if unknown:
        raise ValueError(f"Unknown parameters: {sorted(unknown)}")

    return parameters


def _load_parameter(conn, param, *, converter, lookups, quality_flags, limit, use_density,
                    on_missing, density_fallback, region, region_name_col, geo_kwargs, keep_empty=False):
    """Load one parameter for :func:`load_comfort`: Read, refine to the region, convert units, rename.
    Returns ``(df, unit_ids)`` or ``None`` if no rows are left (unless *keep_empty*).
    """
    logger.info("load_comfort: Loading %s...", param)

    # Check if temperature and/or salinity are required for unit conversions
    with_temperature, with_salinity = (
        converter.required_inputs(param_table_name(param), use_density) if converter else (False, False))

    # Load param with space, time and optionally T and S columns
    df = _read_with_geo(conn, param, quality_flags, limit=limit,
                        with_temperature=with_temperature,
                        with_salinity=with_salinity, **geo_kwargs)

    # Refine to the exact polygon (SQL only filters for the region bbox)
    df = _refine_to_region(df, region, region_name_col)
    if df.empty and not keep_empty:
        return None

    # Track distinct units
    unit_ids: set = set()
    if "UNITS_ID" in df.columns:
        unit_ids = set(df["UNITS_ID"].dropna().unique())
        if len(unit_ids) > 1 and converter is None:
            logger.warning(
                "%s contains %d different units (%s) - "
                "values may not be comparable; consider convert_units=True",
                param, len(unit_ids), _join_names(unit_ids, lookups.units, sep=", "),
            )

    # Convert to default unit before renaming VAL
    if converter is not None and "VAL" in df.columns:
        df = converter.convert_dataframe(df, param_table_name(param),
                                         use_density=use_density,
                                         on_missing=on_missing,
                                         density_fallback=density_fallback)
        # Warn and skip when no rows are left
        if df.empty and not keep_empty:
            logger.warning("load_comfort: No %s rows left after unit conversion", param)
            return None

        # Update unit IDs
        if "UNITS_ID" in df.columns:
            unit_ids = set(df["UNITS_ID"].dropna().unique())

    # Rename generic VAL column to parameter name
    if "VAL" in df.columns:
        df = df.rename(columns={"VAL": param})
    return df, unit_ids


def _build_profile_dataset(dfs, interp_dfs, depths, lookups, param_unit_ids):
    """Build an xr.Dataset on a shared (profile, depth) grid from depth-interpolated parameters.

    Profiles are identified by (station ID, profile number). Their coordinates (position, time,
    instrument, platform) come from the first row of each profile in the un-interpolated *dfs*.
    """
    # Imported here as xarray is an optional dependency
    import xarray as xr

    # Collect unique (station_id, profile_number) pairs as canonical profile identities
    all_profiles = sorted(
        set().union(*[
            set(zip(df["ID"], df["PROFILE_NUMBER"]))
            if "ID" in df.columns and "PROFILE_NUMBER" in df.columns
            else {(None, pn) for pn in df["PROFILE_NUMBER"].unique()}
            for df in dfs.values()
        ])
    )
    n_profiles = len(all_profiles)
    n_depths = len(depths)

    # Extract station metadata from first row of each (ID, PROFILE_NUMBER) pair
    meta: dict = {}
    for df in dfs.values():
        group_keys = ["ID", "PROFILE_NUMBER"] if "ID" in df.columns else ["PROFILE_NUMBER"]
        for pid, group in df.groupby(group_keys):
            key = pid if isinstance(pid, tuple) else (None, pid)
            if key not in meta:
                row = group.iloc[0]
                sid = int(row["ID"]) if "ID" in row.index and pd.notna(row["ID"]) else np.nan
                meta[key] = {
                    "longitude": row.get("LONGITUDE", np.nan),
                    "latitude": row.get("LATITUDE", np.nan),
                    "time": row.get("DATEANDTIME", None),
                    "station_id": sid,
                    "profile_number": int(row["PROFILE_NUMBER"]),
                    "instrument_id": row.get("INSTRUMENT_ID", np.nan),
                    "platform_id": lookups.station_platform.get(sid, np.nan),
                    "cruise_id": int(row["CRUISE_ID"]),
                }

    # Pivot each parameter's interpolated values onto the shared grid
    data_vars = {}
    for param, interp in interp_dfs.items():
        if interp.empty:
            arr = np.full((n_profiles, n_depths), np.nan)
        else:
            # Build composite key column for pivot; auto-detected profile key matches all_profiles tuples
            if "ID" in interp.columns and "PROFILE_NUMBER" in interp.columns:
                interp = interp.assign(
                    _profile_key=list(zip(interp["ID"], interp["PROFILE_NUMBER"]))
                )
            else:
                interp = interp.assign(
                    _profile_key=[(None, pn) for pn in interp["PROFILE_NUMBER"]]
                )
            pivot = interp.pivot_table(
                index="_profile_key", columns="LEV_M",
                values=param, aggfunc="first",
            )
            pivot = pivot.reindex(index=all_profiles, columns=depths, fill_value=np.nan)
            arr = pivot.to_numpy(dtype=float)
        data_vars[param] = (["profile", "depth"], arr)

    # Build coordinate arrays from profile metadata
    lons = np.array([meta.get(p, {}).get("longitude", np.nan) for p in all_profiles])
    lats = np.array([meta.get(p, {}).get("latitude", np.nan) for p in all_profiles])
    station_ids = np.array([meta.get(p, {}).get("station_id", np.nan) for p in all_profiles])
    profile_numbers = np.array([meta[p]["profile_number"] for p in all_profiles])
    cruise_ids = np.array([meta[p]["cruise_id"] for p in all_profiles])
    instrument_ids = [meta.get(p, {}).get("instrument_id", np.nan) for p in all_profiles]
    platform_ids = [meta.get(p, {}).get("platform_id", np.nan) for p in all_profiles]
    raw_times = [meta.get(p, {}).get("time") for p in all_profiles]
    try:
        times = pd.to_datetime(raw_times)
    except (ValueError, TypeError):
        times = np.array(raw_times, dtype=object)

    # Resolve instrument and platform IDs to names
    instruments = _id_names(instrument_ids, lookups.instrument)
    platforms = _id_names(platform_ids, lookups.platform)

    # Assemble xarray Dataset
    ds = xr.Dataset(
        data_vars,
        coords={
            "depth": depths,
            "profile_number": ("profile", profile_numbers),
            "station_id": ("profile", station_ids),
            "cruise_id": ("profile", cruise_ids),
            "instrument": ("profile", instruments),
            "platform": ("profile", platforms),
            "longitude": ("profile", lons),
            "latitude": ("profile", lats),
            "time": ("profile", times),
        },
    )

    # Attach resolved unit names as variable attributes
    _attach_unit_attrs(ds, params=data_vars, param_unit_ids=param_unit_ids, units_map=lookups.units)

    # Climate and Forecast (CF) compliant metadata
    ds["depth"].attrs.update({"units": "m", "positive": "down"})
    ds["longitude"].attrs["units"] = "degrees_east"
    ds["latitude"].attrs["units"] = "degrees_north"
    return ds


def _join_names(ids, lookup: dict, sep: str = " / ") -> str | None:
    """Join the names of *ids* (sorted, falling back to its stringified ID). ``None`` without IDs."""
    if len(ids) == 0:
        return None
    return sep.join(lookup.get(int(i), str(int(i))) for i in sorted(ids))


def _attach_unit_attrs(ds, params, param_unit_ids, units_map) -> None:
    """Set each parameter's ``units`` attribute to the resolved name(s) of the units found in its data."""
    # Iterate over params
    for param in params:
        uid_set = param_unit_ids.get(param, set())  # get unit ids of the parameter
        if uid_set:
            # Resolve unit ID names
            ds[param].attrs["units"] = _join_names(ids=uid_set, lookup=units_map)


def _id_names(ids, lookup: dict) -> np.ndarray:
    """Resolve IDs to names: ``"unknown"`` for a missing ID, the stringified ID if not in *lookup*."""
    return np.array([
        "unknown" if pd.isna(i) else lookup.get(int(i), str(int(i))) for i in ids
    ])


def _build_scattered_dataset(dfs, lookups, param_unit_ids):
    """Build an xr.Dataset with each parameter on its own observation
    dimension, at native measured depths (no interpolation, no shared grid).

    Different parameters have independent numbers of observations at
    independent depths, so they need independent dimensions. Therefore,
    each parameter's coordinates are namespaced with its own name (e.g. ``NITRATE_depth``).
    """
    import xarray as xr

    data_vars = {}
    coords = {}
    for param, df in dfs.items():
        dim = f"{param}_obs"
        n = len(df)
        data_vars[param] = (dim, df[param].to_numpy(dtype=float))

        # Define coordinates
        coords[f"{param}_depth"] = (dim, df["LEV_M"].to_numpy(dtype=float))
        coords[f"{param}_longitude"] = (dim, df["LONGITUDE"].to_numpy(dtype=float))
        coords[f"{param}_latitude"] = (dim, df["LATITUDE"].to_numpy(dtype=float))
        try:
            times = pd.to_datetime(df["DATEANDTIME"]).to_numpy()
        except (ValueError, TypeError):
            times = df["DATEANDTIME"].to_numpy(dtype=object)
        coords[f"{param}_time"] = (dim, times)

        # Get station IDs and profile numbers
        station_ids = df["ID"].to_numpy(dtype=int)
        coords[f"{param}_station_id"] = (dim, station_ids)
        coords[f"{param}_cruise_id"] = (dim, df["CRUISE_ID"].to_numpy(dtype=int))
        coords[f"{param}_profile_number"] = (dim, df["PROFILE_NUMBER"].to_numpy(dtype=int))

        # Get instrument IDs
        instrument_ids = df["INSTRUMENT_ID"] if "INSTRUMENT_ID" in df.columns else np.full(n, np.nan)
        coords[f"{param}_instrument"] = (dim, _id_names(instrument_ids, lookups.instrument))

        # Get platform IDs
        platform_ids = [lookups.station_platform.get(int(sid), np.nan) for sid in station_ids]
        coords[f"{param}_platform"] = (dim, _id_names(platform_ids, lookups.platform))

    ds = xr.Dataset(data_vars, coords=coords)

    # Attach resolved unit names as variable attributes
    _attach_unit_attrs(ds, dfs, param_unit_ids, lookups.units)

    # Metadata per parameter
    for param in dfs:
        ds[f"{param}_depth"].attrs.update({"units": "m", "positive": "down"})
        ds[f"{param}_longitude"].attrs["units"] = "degrees_east"
        ds[f"{param}_latitude"].attrs["units"] = "degrees_north"

    return ds


def _read_with_geo(conn, parameter, quality_flags,
                   lon_min=None, lon_max=None, lat_min=None, lat_max=None,
                   depth_min=None, depth_max=None, date_min=None, date_max=None,
                   limit=None, with_temperature=False, with_salinity=False, region_box=None,
                   profiles=None, extra_station_cols=None, cruise_ids=None, station_ids=None):
    """Read a parameter table with lon/lat/time, pushing all filters to SQL.

    Joins ``P_*`` with ``station``. *with_temperature*/*with_salinity* additionally
    attach the co-located temperature/salinity (needed for unit conversions).
    *region_box* is the bounding box of a region (see :func:`_append_geo_conditions`).
    *profiles* restricts to profile numbers, *cruise_ids* to cruises, *extra_station_cols*
    adds ``station`` columns, *station_ids* restricts to stations.
    The ``station`` column ``CRUISE_ID`` is always selected.
    This is the query behind both :func:`read_parameter` and :func:`load_comfort`.
    """
    from .database.information import does_table_exist

    # Validate identifiers
    table = param_table_name(parameter)
    validate_identifier(table)
    for col in extra_station_cols or []:
        validate_identifier(col)

    # Join P_* with station to get geo columns
    params = []
    conditions = qc_conditions(quality_flags, "p")
    if profiles is not None:
        # Filter for profile numbers
        placeholders = ",".join("?" * len(profiles))
        conditions.append(f"p.PROFILE_NUMBER IN ({placeholders})")
        params.extend(profiles)
    _append_geo_conditions(
        conditions, params, "s.", "s.", "p.", "s.",
        lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max,
        depth_min=depth_min, depth_max=depth_max, date_min=date_min, date_max=date_max,
        region_box=region_box, cruise_ids=cruise_ids, station_ids=station_ids,
    )
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    # Optionally attach T/S for unit conversion (QC + space + time filtered)
    ts_select, ts_join = "", ""
    ts_params: list = []
    if with_temperature and does_table_exist(conn, "P_TEMPERATURE"):
        t_conditions = qc_conditions(quality_flags, "t")
        t_params: list = []
        _append_geo_conditions(
            t_conditions, t_params, "s2.", "s2.", "t.", "s2.",
            lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max,
            depth_min=depth_min, depth_max=depth_max, date_min=date_min, date_max=date_max,
            region_box=region_box, cruise_ids=cruise_ids, station_ids=station_ids,
        )
        t_where = ("WHERE " + " AND ".join(t_conditions)) if t_conditions else ""
        ts_select += ", tmp.temperature"
        ts_join += (f"LEFT JOIN (SELECT t.ID, t.LEV_M, AVG(t.VAL) AS temperature "
                    f"FROM P_TEMPERATURE t JOIN station s2 ON t.ID = s2.ID {t_where} "
                    f"GROUP BY t.ID, t.LEV_M) tmp "
                    f"ON tmp.ID = p.ID AND tmp.LEV_M = p.LEV_M ")
        ts_params.extend(t_params)

    if with_salinity and does_table_exist(conn, "P_SALINITY"):
        sal_conditions = qc_conditions(quality_flags, "t")
        sal_params: list = []
        _append_geo_conditions(
            sal_conditions, sal_params, "s2.", "s2.", "t.", "s2.",
            lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max,
            depth_min=depth_min, depth_max=depth_max, date_min=date_min, date_max=date_max,
            region_box=region_box, cruise_ids=cruise_ids, station_ids=station_ids,
        )
        sal_where = ("WHERE " + " AND ".join(sal_conditions)) if sal_conditions else ""
        ts_select += ", sal.salinity"
        ts_join += (f"LEFT JOIN (SELECT t.ID, t.LEV_M, AVG(t.VAL) AS salinity "
                    f"FROM P_SALINITY t JOIN station s2 ON t.ID = s2.ID {sal_where} "
                    f"GROUP BY t.ID, t.LEV_M) sal "
                    f"ON sal.ID = p.ID AND sal.LEV_M = p.LEV_M ")
        ts_params.extend(sal_params)

    # Select additional columns from the station table (skip columns that are always selected)
    selected = ("ID", "LONGITUDE", "LATITUDE", "DATEANDTIME", "CRUISE_ID")
    extra_select = "".join(f", s.{col}" for col in (extra_station_cols or []) if col.upper() not in selected)

    # Assemble the query
    query = (
        f"SELECT p.*, s.LONGITUDE, s.LATITUDE, s.CRUISE_ID{extra_select}, "
        f"strftime('%Y-%m-%d %H:%M:%S', s.DATEANDTIME) AS DATEANDTIME{ts_select} "
        f"FROM {table} p JOIN station s ON p.ID = s.ID {ts_join}{where}"
    )
    # T/S sub-query values come first in the SQL text, so they come first in the parameters
    params = ts_params + params

    # Add optional limit, ORDER BY rowid takes the first rows in table order (reproducible)
    # LIMIT+1 rows are fetched to check if the result was cut
    if limit is not None:
        query += f" ORDER BY p.rowid LIMIT {int(limit) + 1}"

    # Execute query with parametrised geo/date values
    df = pd.read_sql_query(query, conn, params=params)
    if limit is not None and len(df) > limit:
        logger.warning("%s: limit=%d cut the result, more rows match the filters", table, limit)
        df = df.iloc[:limit]

    # Convert column type to float (empty ones are read as object, which gsw cannot compute with)
    for col in ("VAL", "LEV_M", "LEV_DBAR", "LONGITUDE", "LATITUDE", "temperature", "salinity"):
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].astype(float)
    return df


def _append_box_conditions(conditions, params, lon_pfx, lat_pfx, *,
                           lon_min, lon_max, lat_min, lat_max):
    """Append lon/lat bounding-box SQL conditions and ? parameter values in-place."""
    if lon_min is not None and lon_max is not None and lon_min > lon_max:
        # Box crosses the antimeridian (see comfort.geo.region_bbox): Use OR
        conditions.append(f"({lon_pfx}LONGITUDE >= ? OR {lon_pfx}LONGITUDE <= ?)")
        params.append(float(lon_min))
        params.append(float(lon_max))
    else:
        # Box does not cross the antimeridian: Use AND
        if lon_min is not None:
            conditions.append(f"{lon_pfx}LONGITUDE >= ?")
            params.append(float(lon_min))
        if lon_max is not None:
            conditions.append(f"{lon_pfx}LONGITUDE <= ?")
            params.append(float(lon_max))
    if lat_min is not None:
        conditions.append(f"{lat_pfx}LATITUDE >= ?")
        params.append(float(lat_min))
    if lat_max is not None:
        conditions.append(f"{lat_pfx}LATITUDE <= ?")
        params.append(float(lat_max))


def _append_geo_conditions(conditions, params, lon_pfx, lat_pfx, depth_pfx, date_pfx, *,
                           lon_min, lon_max, lat_min, lat_max,
                           depth_min, depth_max, date_min, date_max, region_box=None,
                           cruise_ids=None, station_ids=None):
    """Append spatial/temporal/cruise/station SQL conditions and ? parameter values in-place."""
    # Append lon/lat conditions
    _append_box_conditions(conditions, params, lon_pfx, lat_pfx,
                           lon_min=lon_min, lon_max=lon_max, lat_min=lat_min, lat_max=lat_max)

    # Append region bbox conditions
    if region_box is not None:
        lon_lo, lon_hi, lat_lo, lat_hi = region_box
        _append_box_conditions(conditions, params, lon_pfx, lat_pfx,
                               lon_min=lon_lo, lon_max=lon_hi, lat_min=lat_lo, lat_max=lat_hi)

    # Append depth conditions
    if depth_min is not None:
        conditions.append(f"{depth_pfx}LEV_M >= ?")
        params.append(float(depth_min))
    if depth_max is not None:
        conditions.append(f"{depth_pfx}LEV_M <= ?")
        params.append(float(depth_max))

    # Append time conditions
    if date_min is not None:
        check_timestamp(date_min, "date_min")
        conditions.append(f"{date_pfx}DATEANDTIME >= ?")
        params.append(pd.Timestamp(date_min).isoformat(sep=" ", timespec="seconds"))
    if date_max is not None:
        check_timestamp(date_max, "date_max")
        # Stations with fractional seconds ('...:02.000970') sort after '...:02', so compare with the next second
        conditions.append(f"{date_pfx}DATEANDTIME < ?")
        next_second = pd.Timestamp(date_max).floor("s") + pd.Timedelta(seconds=1)
        params.append(next_second.isoformat(sep=" ", timespec="seconds"))

    # Append cruise condition
    if cruise_ids is not None:
        # Filter for stations that are part of the cruise(s)
        conditions.append(f"{depth_pfx}ID IN (SELECT ID FROM station WHERE CRUISE_ID IN "
                          "(SELECT value FROM json_each(?)))")
        params.append(json.dumps([int(i) for i in np.atleast_1d(cruise_ids)]))

    # Append station condition (used by iter_comfort)
    if station_ids is not None:
        conditions.append(f"{depth_pfx}ID IN (SELECT value FROM json_each(?))")
        params.append(json.dumps(np.asarray(station_ids).tolist()))
