"""Classes and functions for spatiotemporal gridding of parameter values.

Adapted from Jenniges (2025), doi:10.5281/zenodo.15827777
"""
from __future__ import annotations

__all__ = [
    "Grid",
    "GridAccumulator",
    "average_duplicates_by_location",
    "get_missing_value_info",
    "seasonal_mean",
]

import logging
import os
from collections.abc import Callable
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from dateutil.relativedelta import relativedelta

from .util.columns import find_col, resolve_param_columns
from .util.optional import import_optional
from .util.paths import resolve_path
from .util.types import Aggregation, GridMode, check_choice, check_timestamp, parse_timestamps
from .database.information import param_label, param_table_name

logger = logging.getLogger(__name__)


def _is_multiple(span: float, step: float) -> bool:
    """Return True if *span* is a whole number of *step*s, within floating-point tolerance.

    A plain ``span % step == 0`` fails for floats, e.g. ``1 % 0.1`` is ``0.0999...``.
    """
    n = span / step
    return abs(n - round(n)) < 1e-9


def _axis_cells(lo: float, hi: float, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the cell edges and cell centres of an axis from *lo* to *hi*."""
    n = round((hi - lo) / step)  # number of bins
    return lo + step * np.arange(n + 1), lo + step * (np.arange(n) + 0.5)


def _inclusive_last_edge(edges: np.ndarray) -> np.ndarray:
    """Return a float copy of *edges* whose last edge is adapted so that the last bin includes the maximum."""
    edges = np.asarray(edges, dtype=float).copy()  # copy the edges
    edges[-1] = np.nextafter(edges[-1], np.inf)  # next float above the maximum, so that [a, b) still includes it
    return edges


def _cut_cells(values: pd.Series, edges: np.ndarray, labels: np.ndarray) -> pd.Series:
    """Bin *values* into left-closed cells ``[a, b)`` between *edges*, the maximum edge included and label them."""
    return pd.cut(values, bins=_inclusive_last_edge(edges), right=False, labels=labels)


class Grid:
    """A grid based on a bathymetry file, with or without a time axis.
    Lon/lat cells are labelled by their centre, time steps by the start of their bin.

    The depth axis (``LEV_M``) is defined in one of three ways:

    - ``z_levels``: Depth levels, e.g. the ``target_depths`` of ``load_comfort``, labels each depth cell by its centre
      value (= level). A measured value goes to its nearest level (if in the middle, to the deeper one). E.g. levels
      ``[0, 100, 500]`` give layers between 0, 50, 300 and 700 m.
    - ``z_edges``: Layer boundaries. Each layer is labelled by its upper boundary, e.g.
      edges ``[0, 100, 500]`` give the layers 0 (0 to 100 m) and 100 (100 to 500 m).
    - ``z_min``, ``z_max``, ``dz``: Regular layer boundaries, labelled by the upper boundary.

    A depth on the boundary between two layers belongs to the deeper one, the deepest boundary
    is included and depths outside the layers are dropped.

    The grid has a time axis if the time parameters (``time_min``, ``time_max``,
    ``mode``, ``dtime``) are given. Leave all of them as None for a purely spatial grid.

    ``mode`` selects how the time axis is built, in steps of ``dtime``:

    - ``'Y'``, ``'YM'``, ``'YD'``: Consecutive years, months or days starting at ``time_min``.
    - ``'M'``: Month of the year (01-12), pooling all years.
    - ``'D'``: Day of the month (01-31), pooling all months and years.
    - ``'MD'``: Month and day (MM-DD) of the leap year 2000, pooling all years.
    """

    def __init__(self, *, bathymetry_grid_path: str | os.PathLike | None = None,
                 lon_min: float = -180, lon_max: float = 180, dlon: float = 1,
                 lat_min: float = -90, lat_max: float = 90, dlat: float = 1,
                 z_min: float | None = None, z_max: float | None = None, dz: float | None = None,
                 z_levels: ArrayLike | None = None, z_edges: ArrayLike | None = None,
                 time_min: str | None = None, time_max: str | None = None, mode: GridMode | None = None,
                 dtime: int | None = None, selection: ArrayLike | None = None,
                 lon_variable: str = "lon", lat_variable: str = "lat", depth_variable: str = "elevation"):
        """
        Args:
            lon_min, lon_max, dlon: Longitude range and step [°].
            lat_min, lat_max, dlat: Latitude range and step [°].
            bathymetry_grid_path: Path to a bathymetry NetCDF file. ``None`` uses the path in
                ``BATHYMETRY_PATH`` (environment variable or ``.env`` file).
            z_min, z_max, dz: Depth range and step [m] of regular layers.
            z_levels: Depth levels [m] (at least two).
            z_edges: Layer boundaries [m] (at least two).
            time_min, time_max: Inclusive bounds of the time dimension as 'YYYY-MM-DD HH:MM:SS'.
            mode: Time grouping mode. One of 'Y', 'M', 'D', 'YM', 'YD', 'MD' (see class docstring).
            dtime: Number of time units per cell.
                time_min, time_max, mode and dtime must be given together, or all be
                None for a grid without time axis.
            selection: Boolean mask to sub-select the time array.
                Requires a time axis.
            lon_variable, lat_variable, depth_variable: Variable names in the NetCDF file.
        Raises:
            EnvironmentError: If no bathymetry path is given and ``BATHYMETRY_PATH`` is not set.
            FileNotFoundError: If the bathymetry file does not exist.
        """
        # Init grid params
        self.lon_min = lon_min
        self.lon_max = lon_max
        self.dlon = dlon
        self.lat_min = lat_min
        self.lat_max = lat_max
        self.dlat = dlat
        self.z_min = z_min
        self.z_max = z_max
        self.dz = dz
        self.z_levels = None if z_levels is None else np.sort(np.asarray(z_levels, dtype=float))
        self.z_edges = None if z_edges is None else np.sort(np.asarray(z_edges, dtype=float))
        self.time_min = time_min
        self.time_max = time_max
        self.mode = mode
        self.dtime = dtime
        self.selection = np.array(selection) if selection is not None else None
        self.bathymetry_grid_path = resolve_path(bathymetry_grid_path, "BATHYMETRY_PATH", "bathymetry file")

        self._check_spatial_input()
        self._check_time_input()

        # Create grid
        self.time_array = self._create_time_array() if self.has_time else None
        self.grid = self._create_grid(lon_variable, lat_variable, depth_variable)

    @property
    def has_time(self) -> bool:
        """Whether this grid has a time axis (derived from *mode*)."""
        return self.mode is not None

    def _check_time_input(self) -> None:
        """Consistency checks for time input."""
        # Time parameters are all-or-nothing
        time_params = {"time_min": self.time_min, "time_max": self.time_max, "mode": self.mode, "dtime": self.dtime}
        missing = [param for param, val in time_params.items() if val is None]
        if len(missing) == len(time_params):
            # No time axis, so a time selection has nothing to select from
            if self.selection is not None:
                raise ValueError("selection requires a time axis (time_min, time_max, mode, dtime)")
            return
        if missing:
            raise ValueError(
                f"Grid parameters {missing} must not be None when a time axis is used. "
                "Set all of time_min, time_max, mode and dtime or none of them."
            )

        # Bounds must be in correct format
        check_timestamp(self.time_min, "time_min")
        check_timestamp(self.time_max, "time_max")

        # Time step >=1
        if self.dtime < 1:
            raise ValueError("dtime must be >= 1")

        # Valid modes
        check_choice(self.mode, GridMode, "mode")

        # Type of selection object
        if self.selection is not None and not isinstance(self.selection, (np.ndarray, list)):
            raise ValueError("selection must be a list or numpy array")

    @staticmethod
    def _iter_range(start, end, step):
        """Yield datetimes from start to end (exclusive) by relativedelta step."""
        from dateutil.parser import parse as _parse_dt
        current = _parse_dt(start) if isinstance(start, str) else start
        end_dt = _parse_dt(end) if isinstance(end, str) else end
        while current < end_dt:
            yield current
            current += step

    def _time_nodes(self) -> np.ndarray:
        """Create the time steps of the grid, before ``selection`` is applied."""
        time_array = []

        # Time nodes per mode (M and D are zero-padded numbers, MD uses the leap year 2000)
        if self.mode == "Y":
            time_array = [v.strftime("%Y-%m-%d %H:%M:%S")
                          for v in self._iter_range(self.time_min, self.time_max, relativedelta(years=+self.dtime))]
        elif self.mode == "YM":
            time_array = [v.strftime("%Y-%m-%d %H:%M:%S")
                          for v in self._iter_range(self.time_min, self.time_max, relativedelta(months=+self.dtime))]
        elif self.mode == "YD":
            time_array = [v.strftime("%Y-%m-%d %H:%M:%S")
                          for v in self._iter_range(self.time_min, self.time_max, relativedelta(days=+int(self.dtime)))]
        elif self.mode == "M":
            time_array = np.char.zfill(np.arange(1, 13, self.dtime).astype(str), 2)
        elif self.mode == "MD":
            time_array = [v.strftime("%m-%d %H:%M:%S")
                          for v in self._iter_range("2000-01-01", "2001-01-01", relativedelta(days=+int(self.dtime)))]
        elif self.mode == "D":
            time_array = np.char.zfill(np.arange(1, 32, self.dtime).astype(str), 2)

        return np.array(time_array)

    def _create_time_array(self) -> np.ndarray:
        """Create the time array containing the (selected) time steps for the grid.

        Node format per mode: ``'YYYY-MM-DD HH:MM:SS'`` for Y, YM and YD, ``'MM'`` for M,
        ``'DD'`` for D and ``'MM-DD HH:MM:SS'`` for MD.
        """
        time_array = self._time_nodes()  # all nodes (before the selection)

        # Perform selection
        if self.selection is not None:
            if time_array.shape != self.selection.shape:
                raise ValueError("selection shape must match time_array shape")
            time_array = time_array[self.selection.astype(bool)]

        return time_array

    def _open_bathymetry(self, bathymetry_grid_path: str, lon_variable: str,
                         lat_variable: str, depth_variable: str):
        """Open a bathymetry NetCDF file, load the points nearest to the cell centres and close it.

        Only those points are used (see :meth:`_water_mask`), so that a large file does not have to fit into memory.
        """
        xr = import_optional("xarray", "grid", "gridding")

        # Check if filepath is valid
        if not os.path.isfile(bathymetry_grid_path):
            raise FileNotFoundError(f"Bathymetry file not found: {bathymetry_grid_path}")

        # Load bathymetry dataset
        with xr.open_dataset(bathymetry_grid_path) as ds:
            ds = ds.rename({lon_variable: "LONGITUDE", lat_variable: "LATITUDE", depth_variable: "LEV_M"})

            # Reduce to the points nearest to the cell centres
            for dim, lo, hi, step in (("LONGITUDE", self.lon_min, self.lon_max, self.dlon),
                                      ("LATITUDE", self.lat_min, self.lat_max, self.dlat)):
                nearest = ds.indexes[dim].get_indexer(_axis_cells(lo, hi, step)[1], method="nearest")
                ds = ds.isel({dim: np.unique(nearest)})

            # Positive z points downward (COMFORT convention)
            ds["LEV_M"] = ds["LEV_M"] * -1

            # Read relevant data points
            ds.load()
        return ds

    def _check_spatial_input(self) -> None:
        """Validate spatial grid parameters; raise ValueError on invalid input."""
        required = {
            "lon_min": self.lon_min, "lon_max": self.lon_max, "dlon": self.dlon,
            "lat_min": self.lat_min, "lat_max": self.lat_max, "dlat": self.dlat,
        }
        # The depth axis comes from z_levels, z_edges or z_min/z_max/dz
        z_arrays = {depth_input_name: depth_values for depth_input_name, depth_values
                    in (("z_levels", self.z_levels), ("z_edges", self.z_edges))
                    if depth_values is not None}
        if not z_arrays:
            required.update(z_min=self.z_min, z_max=self.z_max)

        # Check if all params are specified
        for param, val in required.items():
            if val is None:
                raise ValueError(f"Grid parameter {param!r} must not be None")

        # Check min/max values for longitude and latitude
        if not (-180 <= self.lon_min <= 180) or not (-180 <= self.lon_max <= 180):
            raise ValueError("lon_min and lon_max must be in [-180, 180]")
        if not (-90 <= self.lat_min <= 90) or not (-90 <= self.lat_max <= 90):
            raise ValueError("lat_min and lat_max must be in [-90, 90]")

        # The ranges must be non-empty (np.arange would silently return an empty grid otherwise)
        if not self.lon_min < self.lon_max:
            raise ValueError("lon_min must be smaller than lon_max")
        if not self.lat_min < self.lat_max:
            raise ValueError("lat_min must be smaller than lat_max")

        # Steps must be positive
        if self.dlon <= 0 or self.dlat <= 0:
            raise ValueError("dlon and dlat must be > 0")

        # Check depth
        if not z_arrays:
            if not (0 <= self.z_min <= 12000) or not (0 <= self.z_max <= 12000):
                raise ValueError("z_min and z_max must be in [0, 12000]")
            if not self.z_min < self.z_max:
                raise ValueError("z_min must be smaller than z_max")
            if self.dz is None:
                raise ValueError("dz must be provided if neither z_levels nor z_edges is given")
            if self.dz <= 0:
                raise ValueError("dz must be > 0")

            # For a regular grid, we need complete grid cells
            if not _is_multiple(self.lon_max - self.lon_min, self.dlon):
                raise ValueError("Longitude range must be evenly divisible by dlon")
            if not _is_multiple(self.lat_max - self.lat_min, self.dlat):
                raise ValueError("Latitude range must be evenly divisible by dlat")
            if not _is_multiple(self.z_max - self.z_min, self.dz):
                raise ValueError("Depth range must be evenly divisible by dz")
        else:
            # Depth was defined by only one of the three ways
            others = {"z_min": self.z_min, "z_max": self.z_max, "dz": self.dz}
            given = list(z_arrays) + [key for key, val in others.items() if val is not None]
            if len(given) > 1:
                raise ValueError(f"Give either z_levels, z_edges or z_min/z_max/dz, got {given}")

            # At least two distinct depths are needed
            depth_input_name, values = next(iter(z_arrays.items()))
            if values.ndim != 1 or len(values) < 2 or len(np.unique(values)) < len(values):
                raise ValueError(f"{depth_input_name} must contain at least two distinct depths and no duplicates")
            if not np.all((values >= 0) & (values <= 12000)):
                raise ValueError(f"{depth_input_name} must be in [0, 12000]")

    def _depth_cells(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the layer edges of the depth axis and the ``LEV_M`` label of each layer."""
        # Input: z_levels (label is the centre)
        if self.z_levels is not None:
            levels = self.z_levels
            centre = (levels[:-1] + levels[1:]) / 2
            top = max(levels[0] - (centre[0] - levels[0]), 0.0)  # top layer does not extend beyond sea surface
            bottom = levels[-1] + (levels[-1] - centre[-1])  # bottom layer extends symmetrically
            return np.concatenate([[top], centre, [bottom]]), levels

        # Input: z_edges or z_min/z_max/dz (label is the upper boundary)
        edges = self.z_edges if self.z_edges is not None else _axis_cells(self.z_min, self.z_max, self.dz)[0]
        return edges, edges[:-1]

    def _water_mask(self, ds, lon, lat):
        """Return a xarray DataArray that is True where a depth level lies at or above the sea floor."""
        xr = import_optional("xarray", "grid", "gridding")

        # Wrap depth levels into xarray
        z_arr = self._depth_cells()[1]
        z = xr.DataArray(z_arr, dims="LEV_M", coords={"LEV_M": z_arr}, name="LEV_M")

        # Sea floor depth at each cell centre (nearest bathymetry point)
        z_at_grid = ds.LEV_M.sel(LONGITUDE=lon, LATITUDE=lat, method="nearest")
        z_at_grid.coords["LONGITUDE"] = lon
        z_at_grid.coords["LATITUDE"] = lat
        return (z <= z_at_grid).transpose("LEV_M", "LONGITUDE", "LATITUDE").rename("water")

    def _map_lon_lat_depth(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bin LONGITUDE, LATITUDE and LEV_M columns in df to the labels of the grid cells."""
        # Map longitude values into grid cells (labels = cell centres, maximum included)
        lon_edges, lon_centres = _axis_cells(self.lon_min, self.lon_max, self.dlon)
        df["LONGITUDE"] = _cut_cells(df["LONGITUDE"], lon_edges, lon_centres)

        # Map latitude values
        lat_edges, lat_centres = _axis_cells(self.lat_min, self.lat_max, self.dlat)
        df["LATITUDE"] = _cut_cells(df["LATITUDE"], lat_edges, lat_centres)

        # Map depth values into layers (maximum included)
        z_edges, z_labels = self._depth_cells()
        df["LEV_M"] = _cut_cells(df["LEV_M"], z_edges, z_labels)

        return df

    @staticmethod
    def _flatten_bin_agg(grouped: pd.DataFrame, value_col: str, agg) -> pd.DataFrame:
        """Flatten the (column, statistic) column names pandas produces."""
        # Single aggregation (e.g. agg="mean") already has flat columns
        if not isinstance(agg, (list, tuple)):
            return grouped

        # Name the aggregated columns <value_col>_<statistic>, so that several parameters cannot collide on merge
        grouped = grouped.copy()
        grouped.columns = [
            c[0] if c[0] != value_col else f"{value_col}_{c[1]}"
            for c in grouped.columns.to_flat_index()
        ]

        # Rename the first requested stat's column back to value_col
        first_stat = agg[0] if isinstance(agg[0], str) else agg[0].__name__
        return grouped.rename(columns={f"{value_col}_{first_stat}": value_col})

    def bin_space(self, df: pd.DataFrame, value_col: str | None = None, agg: Aggregation | None = None) -> pd.DataFrame:
        """Bin LONGITUDE/LATITUDE/LEV_M in *df* onto this grid's cell centres.

        Works on data already in memory (e.g. after ``load_comfort``).

        Args:
            df: Must contain LONGITUDE, LATITUDE, LEV_M.
            value_col: Column to aggregate. Required if *agg* is given;
                omit both to get back every row of *df* with its coordinates
                snapped to the grid (e.g. to run a custom aggregation like
                ``seasonal_mean`` before further binning).
            agg: Aggregation passed to ``DataFrame.agg``. A string ("mean"),
                a list of strings/callables, or a callable. A list gives one
                column per statistic: the first keeps the name of *value_col*,
                the others are named ``<value_col>_<statistic>``.
        Returns:
            pandas.DataFrame: One row per occupied cell if *agg* is given,
                otherwise one row per input row.
        """
        # Resolve column names (insensitive to casing)
        value_col = find_col(df, value_col)

        # Snap LONGITUDE/LATITUDE/LEV_M onto this grid's cell centres
        df = self._map_lon_lat_depth(df.copy())

        # Drop rows outside the grid's extent
        df = df.dropna(subset=["LONGITUDE", "LATITUDE", "LEV_M"])
        df = df.astype({"LONGITUDE": float, "LATITUDE": float, "LEV_M": float})
        if agg is None:
            # No aggregation requested, return every row with snapped coordinates
            return df

        # Group rows that snapped onto the same cell and aggregate value_col
        grouped = df.groupby(["LONGITUDE", "LATITUDE", "LEV_M"], as_index=False).agg({value_col: agg})
        grouped = self._flatten_bin_agg(grouped, value_col, agg)
        grouped[value_col] = grouped[value_col].astype(float)
        return grouped

    def map_dataframes(self, dfs: dict[str, pd.DataFrame], agg: Aggregation = "mean",
                       bin_fn: Callable[[pd.DataFrame, str], pd.DataFrame] | None = None,
                       dropping_land_cells: bool = True) -> pd.DataFrame:
        """Turn a dict of per-parameter DataFrames into one wide grid table.

        The full workflow is two calls: create the grid, then map data onto it::

            grid = Grid(...)
            df_wide = grid.map_dataframes(raw)

        Args:
            dfs: Parameter name -> DataFrame,
                Each DataFrame must contain LONGITUDE, LATITUDE, LEV_M
                (+ DATEANDTIME for a grid with time axis) and a value column named
                after its parameter key. Insensitive to casing and ``P_`` prefix.
            agg: Aggregation passed to ``self.bin(df, value_col, agg=agg)`` for
                every parameter. A string ("mean"), a list, a callable, or
                (on a grid with time axis) ``"seasonal_mean"`` for monthly-first annual
                averaging before binning onto the grid's time steps. With a list,
                the first statistic is ``P_<name>``, the others ``P_<name>_<statistic>``
                (e.g. ``P_OXYGEN_std``). Ignored when *bin_fn* is given.
            bin_fn: ``(df, value_col) -> DataFrame`` used instead of
                the default ``self.bin(df, value_col, agg=agg)``, for any
                per-parameter aggregation not expressible via *agg*.
            dropping_land_cells: Drop grid cells that are on land and
                never carry a value for any parameter. Default True.
        Returns:
            pandas.DataFrame: This grid's template merged with one ``P_<name>``
                column per input parameter.
        """
        # Default: Bin every parameter with self.bin
        if bin_fn is None:
            def bin_fn(df, value_col):
                return self.bin(df, value_col, agg=agg)

        # Start from the full grid template
        df_wide = self.grid.copy()
        merge_cols = [c for c in ("LONGITUDE", "LATITUDE", "LEV_M", "DATEANDTIME")
                      if c in df_wide.columns]

        # Successively merge each binned parameter onto the grid
        for parameter, df in dfs.items():
            # Rename the value column to P_<parameter> (casing and P_ prefix of the column do not matter)
            col = param_table_name(parameter)
            df = df.rename(columns={resolve_param_columns(df, parameter)[0]: col})
            # Bin this parameter
            binned = bin_fn(df, col)
            # Left merge keeps every grid cell
            df_wide = df_wide.merge(binned, on=merge_cols, how="left")

        if dropping_land_cells:
            # Drop cells that are on land and have no data for any parameter
            n_before = len(df_wide)
            df_wide = _drop_land_cells(df_wide).reset_index(drop=True)
            logger.info("map_dataframes: Dropped %d empty land cells (%d -> %d rows)",
                        n_before - len(df_wide), n_before, len(df_wide))
        return df_wide

    def _create_grid(self, lon_variable: str, lat_variable: str,
                      depth_variable: str) -> pd.DataFrame:
        """Build the grid, one row per cell centre, depth label and time step.

        The ``water`` column is True where the ``LEV_M`` label lies at or above the sea floor of the
        bathymetry file.
        Based on:
        https://github.com/willirath/geomar-open-hacky-hour-2021-04/blob/main/2022-06-23/etopo05_to_grid.ipynb
        """
        xr = import_optional("xarray", "grid", "gridding")

        # Load bathymetry
        ds = self._open_bathymetry(self.bathymetry_grid_path, lon_variable, lat_variable, depth_variable)

        # Define cell-centered lon/lat values
        lon = xr.DataArray(_axis_cells(self.lon_min, self.lon_max, self.dlon)[1], dims="LONGITUDE")
        lat = xr.DataArray(_axis_cells(self.lat_min, self.lat_max, self.dlat)[1], dims="LATITUDE")

        # Add water mask (and time dimension, if the grid has one)
        water_filled = self._water_mask(ds, lon, lat)
        if self.has_time:
            water_filled = water_filled.expand_dims(DATEANDTIME=self.time_array)

        # Convert to df
        df = water_filled.to_dataframe().reset_index()

        dtypes = {"LEV_M": float, "LONGITUDE": float, "LATITUDE": float, "water": bool}
        if self.has_time:
            dtypes["DATEANDTIME"] = str
        return df.astype(dtypes)

    def _filter_time_window(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter *df* for ``[time_min, time_max]``."""
        dates = parse_timestamps(df["DATEANDTIME"])
        in_window = (dates >= pd.Timestamp(self.time_min)) & (dates <= pd.Timestamp(self.time_max))
        return df[in_window].copy()

    def _map_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bin the DATEANDTIME column, according to self.mode."""
        if self.mode in ("Y", "YM", "YD"):
            # Bins from all nodes (also deselected ones), the last edge one second after time_max so that it is included
            last_edge = pd.Timestamp(self.time_max) + pd.Timedelta(seconds=1)
            time_bins = pd.DatetimeIndex(self._time_nodes()).append(pd.DatetimeIndex([last_edge]))
            df["DATEANDTIME"] = pd.cut(
                parse_timestamps(df["DATEANDTIME"]),
                bins=time_bins, labels=time_bins[:-1], right=False,
            )
            df["DATEANDTIME"] = df["DATEANDTIME"].astype("datetime64[ns]").dt.strftime("%Y-%m-%d %H:%M:%S")
        elif self.mode == "M":
            # Snap the month to the first month of its bin
            dates = df["DATEANDTIME"].astype("datetime64[ns]")
            bin_index = (dates.dt.month - 1) // self.dtime
            node = bin_index * self.dtime + 1  # first month of the bin
            df["DATEANDTIME"] = node.astype("Int64").astype(str).str.zfill(2)
        elif self.mode == "MD":
            # Snap month and day to the first day of the bin
            dates = df["DATEANDTIME"].astype("datetime64[ns]")
            # Days index of the year (1 Jan = 0)
            day_index = dates.dt.day_of_year - 1
            # Check if the day is from a non-leap year after February
            after_feb_non_leap = (~dates.dt.is_leap_year) & (dates.dt.month > 2)
            # Add one day for non-leap years after February (to align with leap reference year)
            day_index = day_index + after_feb_non_leap.astype(int)
            # Start of the dtime-day bin the day falls into
            bin_index = day_index // self.dtime
            node_day = bin_index * self.dtime
            # Turn the day number back into a date in 2000 (midnight, so the time of day is dropped)
            node = pd.Timestamp("2000-01-01") + pd.to_timedelta(node_day, unit="D")
            df["DATEANDTIME"] = node.dt.strftime("%m-%d %H:%M:%S")
        elif self.mode == "D":
            # Snap the day to the first day of its bin
            dates = df["DATEANDTIME"].astype("datetime64[ns]")
            bin_idx = (dates.dt.day - 1) // self.dtime
            node = bin_idx * self.dtime + 1
            df["DATEANDTIME"] = node.astype("Int64").astype(str).str.zfill(2)

        return df

    def bin_time(self, df: pd.DataFrame, value_col: str, agg: Aggregation = "mean") -> pd.DataFrame:
        """Bin DATEANDTIME in *df* onto this grid's time steps and aggregate *value_col*.

        LONGITUDE/LATITUDE/LEV_M must already be snapped to grid cell centres (e.g. by calling ``bin_space`` first).
        Rows are then grouped by cell + time bin together.

        Args:
            df: Must contain LONGITUDE, LATITUDE, LEV_M, DATEANDTIME and *value_col*.
            value_col: Column to aggregate.
            agg: Aggregation passed to ``DataFrame.agg``. A list gives one column per statistic: The first keeps
            the name of *value_col*, the others are named ``<value_col>_<statistic>``.
        Returns:
            pandas.DataFrame: One row per occupied cell and time step.
        """
        # Resolve column names (insensitive to casing)
        value_col = find_col(df, value_col)

        if not self.has_time:
            raise ValueError("bin_time requires a grid with time axis (time_min, time_max, mode, dtime)")

        # Drop rows outside the time window, then grid DATEANDTIME
        df = self._map_time(self._filter_time_window(df))

        # Drop rows that fell into a deselected time step
        if self.selection is not None:
            df = df[df["DATEANDTIME"].isin(self.time_array)]

        # Group rows in the same cell and time bin and aggregate value_col
        grouped = df.groupby(
            ["LONGITUDE", "LATITUDE", "LEV_M", "DATEANDTIME"], as_index=False,
        ).agg({value_col: agg})
        grouped = self._flatten_bin_agg(grouped, value_col, agg)
        grouped[value_col] = grouped[value_col].astype(float)
        grouped["DATEANDTIME"] = grouped["DATEANDTIME"].astype(str)
        return grouped

    def bin(self, df: pd.DataFrame, value_col: str, agg: Aggregation = "mean") -> pd.DataFrame:
        """Bin *df* onto this grid's spatial cells and time steps, aggregating
        *value_col* per cell. Usable for data already in memory (e.g. after ``load_comfort``).

        Args:
            df: Must contain LONGITUDE, LATITUDE, LEV_M, *value_col* (+ DATEANDTIME for a grid with time axis).
            value_col: Column to aggregate.
            agg: Aggregation passed to ``DataFrame.agg``. The special
                value ``"seasonal_mean"`` (grid with time axis only) runs
                monthly-first annual averaging before binning onto this
                grid's time steps (common for yearly gridding). A list gives one
                column per statistic: the first keeps the name of *value_col*,
                the others are named ``<value_col>_<statistic>``.
        Returns:
            pandas.DataFrame: One row per occupied cell (and time step).
        """
        # Resolve column names (insensitive to casing)
        value_col = find_col(df, value_col)

        if not self.has_time:
            # No-time grid
            if agg == "seasonal_mean":
                raise ValueError("agg='seasonal_mean' requires a grid with time axis")
            return self.bin_space(df, value_col, agg)
        if agg == "seasonal_mean":
            # Apply seasonal-mean to time grid
            return self._bin_seasonal_mean(df, value_col)
        return self.bin_time(self.bin_space(df), value_col, agg)

    def _bin_seasonal_mean(self, df: pd.DataFrame, value_col: str) -> pd.DataFrame:
        """Average value_col per grid cell per year, monthly-first, then bin onto this grid's time steps.
        Requires ``mode="Y"`` and a ``time_min`` on 1 January.

        Implements ``agg="seasonal_mean"`` on ``bin``. A plain annual mean lets
        months with more observations dominate. Averaging month-by-month first,
        then averaging those (at most 12) monthly means, corrects for that.
        """
        # Check if mode="Y" and time_min is on 1 January
        start = pd.Timestamp(self.time_min)
        if self.mode != "Y" or start != pd.Timestamp(year=start.year, month=1, day=1):
            raise ValueError("agg='seasonal_mean' requires mode='Y' and a time_min on 1 January")

        # Grid space (inside the time window), then compute the monthly-first annual mean per cell
        annual = seasonal_mean(
            self.bin_space(self._filter_time_window(df)), value_col=value_col,
            group_cols=["LONGITUDE", "LATITUDE", "LEV_M"],
        )

        # Convert YEAR returned by seasonal_mean into a time stamp
        annual["DATEANDTIME"] = annual["YEAR"].astype(int).astype(str) + "-01-01 00:00:00"
        annual = annual.drop(columns=["YEAR"])
        annual = annual[pd.to_datetime(annual["DATEANDTIME"]) < pd.Timestamp(self.time_max)]  # Drop years that start at or after time_max
        return self.bin_time(annual, value_col, agg="mean")


class GridAccumulator:
    """Map data to grid chunk-wise (:meth:`Grid.map_dataframes` maps all data at once).

    :meth:`add` keeps the sum and number of values per cell, year and month. :meth:`to_grid`
    turns these into one mean per cell and time step.

    Supported (use :meth:`Grid.map_dataframes` for other cases):

    - ``agg``: ``'mean'`` and ``'seasonal_mean'``
    - Time axis: ``mode="Y"`` with any ``dtime`` and ``selection``, over whole years
      (not ``'M'``, ``'D'``, ``'YM'``, ``'YD'``, ``'MD'`` or grids without time)
    - Longitude, latitude and depth: Any resolution. The grid passed to :meth:`to_grid` must have the same cells as ``cells``

    Example::

        cells = Grid(z_edges=edges)                      # spatial grid, defines the cells
        acc = GridAccumulator(cells)
        for raw in iter_comfort(conn, parameters):
            acc.add(raw)
        df_wide = acc.to_grid(Grid(z_edges=edges, time_min=..., time_max=..., mode="Y", dtime=20))
    """

    _CELL = ["LONGITUDE", "LATITUDE", "LEV_M"]
    _KEYS = _CELL + ["YEAR", "MONTH"]

    def __init__(self, cells: Grid):
        """
        Args:
            cells: Grid with the longitude, latitude and depth cells to bin into. Time axis is ignored.
        """
        self.cells = cells
        self._parts: dict[str, list[pd.DataFrame]] = {}

    def add(self, dfs: dict[str, pd.DataFrame]) -> None:
        """Add one chunk.

        Args:
            dfs: Parameter name -> DataFrame with LONGITUDE, LATITUDE, LEV_M, DATEANDTIME and a value
                column named after the parameter key, as for :meth:`Grid.map_dataframes`.
        """
        # Iterate over parameters
        for parameter, df in dfs.items():
            col = param_table_name(parameter)
            parts = self._parts.setdefault(col, [])  # list of sum/count tables per parameter

            # Skip empty dfs
            if df.empty:
                continue

            # Assign grid cells to data rows and group by cell, year and month
            df = df.rename(columns={resolve_param_columns(df, parameter)[0]: col})  # ensure consistent naming (P_*)
            df = self.cells.bin_space(df)  # replace position and depth with its grid cell, drop rows outside grid
            dates = parse_timestamps(df[find_col(df, "DATEANDTIME")])  # get dates
            df = df.assign(YEAR=dates.dt.year, MONTH=dates.dt.month)  # month and year as separate columns
            # Group rows with same cell, year and month
            parts.append(df.groupby(self._KEYS, as_index=False).agg(SUM=(col, "sum"), N=(col, "count")))

            # Merge sum/count tables when the new tables have more rows than the first (to save memory without merging after every chunk)
            if sum(len(part) for part in parts[1:]) > len(parts[0]):
                self._combine(col)

    def _combine(self, col: str) -> None:
        """Merge the tables of a parameter into one, adding up sums and counts of the same cell and month."""
        # Merge only if there is more than one table
        if len(self._parts[col]) > 1:
            # Stack tables into one df
            merged = pd.concat(self._parts[col], ignore_index=True)

            # Adding sums and counts of the same cells, years and months
            self._parts[col] = [merged.groupby(self._KEYS, as_index=False)[["SUM", "N"]].sum()]

    def year_range(self) -> tuple[int, int]:
        """Return the first and last year of the data added so far (rows inside the cells).

        Raises:
            ValueError: If no data was added.
        """
        years = [part["YEAR"] for parts in self._parts.values() for part in parts if not part.empty]
        if not years:
            raise ValueError("GridAccumulator: No data added")
        return int(min(y.min() for y in years)), int(max(y.max() for y in years))

    def to_grid(self, grid: Grid, agg: str = "mean", dropping_land_cells: bool = True) -> pd.DataFrame:
        """Aggregate the accumulated data onto a grid with time axis.

        Args:
            grid: Grid with time axis and the same spatial cells as ``cells``. It must have ``mode="Y"``,
                start on 1 January and end on 31 December.
            agg: ``'seasonal_mean'`` (monthly means, then annual means, then the mean over the years of a
                time step) or ``'mean'`` (mean over all values of a time step).
            dropping_land_cells: As in :meth:`Grid.map_dataframes`.
        Returns:
            pandas.DataFrame: Data mapped to the grid, as :meth:`Grid.map_dataframes`.
        Raises:
            ValueError: If *agg* or *grid* does not meet the requirements above.
        """
        # Check if aggregation is supported
        if agg not in ("seasonal_mean", "mean"):
            raise ValueError(f"GridAccumulator supports 'seasonal_mean' and 'mean', not {agg!r}")

        # The day of a value is no longer known, so the time range must consist of whole years
        if not grid.has_time or grid.mode != "Y":
            raise ValueError("to_grid requires a grid with mode='Y'")

        start, end = pd.Timestamp(grid.time_min), pd.Timestamp(grid.time_max)
        after_end = end + pd.Timedelta(seconds=1)
        if (start != pd.Timestamp(year=start.year, month=1, day=1)
                or after_end != pd.Timestamp(year=after_end.year, month=1, day=1)):
            raise ValueError("to_grid requires time_min on 1 January and time_max on 31 December 23:59:59")

        # Cells used by add() and the grid cells must be the same
        for axis in self._CELL:
            if not np.array_equal(np.unique(grid.grid[axis]), np.unique(self.cells.grid[axis])):
                raise ValueError(f"to_grid: {axis} cells differ from the accumulator's cells")

        # One table per parameter with the monthly means (sum / count)
        dfs = {}
        for col, parts in self._parts.items():  # iterate over parameters and tables
            if not parts:
                # No data for this parameter: An empty table gives an empty column
                dfs[col] = pd.DataFrame(columns=self._KEYS + ["SUM", "N", col], dtype=float)
                continue

            # Combine all sum/count tables
            self._combine(col)  # -> one row per cell and month
            monthly = self._parts[col][0]  # all data is now combined and lives in the first table in the _parts list
            monthly = monthly[monthly["YEAR"].between(start.year, end.year)]  # drop years outside grid's time range
            dfs[col] = monthly.assign(**{col: monthly["SUM"] / monthly["N"].where(monthly["N"] > 0)})  # monthly mean

        # Turn per-parameter monthly table into one value per cell and time step
        def bin_fn(monthly, col):
            if monthly.empty:
                # Empty table returns empty result
                return monthly[self._CELL + [col]].assign(DATEANDTIME="").astype({"DATEANDTIME": str})

            # Aggregate values (one row per cell and year)
            keys = self._CELL + ["YEAR"]
            if agg == "seasonal_mean":
                annual = monthly.groupby(keys, as_index=False)[col].mean()
            else:
                annual = monthly.groupby(keys, as_index=False)[["SUM", "N"]].sum()

            # Convert time format
            annual["DATEANDTIME"] = annual["YEAR"].astype(int).astype(str) + "-01-01 00:00:00"

            if agg == "seasonal_mean":
                # Average annual values within each time step
                return grid.bin_time(annual.drop(columns="YEAR"), col, agg="mean")

            # Mean aggregation (add up sums and counts, then divide)
            annual = grid._map_time(annual)  # replace each date with start of its time step
            annual = annual[annual["DATEANDTIME"].isin(grid.time_array)]  # drop time steps which are not in selection
            binned = annual.groupby(self._CELL + ["DATEANDTIME"], as_index=False)[["SUM", "N"]].sum()  # add up sums and counts
            binned[col] = binned["SUM"] / binned["N"].where(binned["N"] > 0)  # divide by counts to compute mean
            return binned[self._CELL + ["DATEANDTIME", col]].astype({"DATEANDTIME": str})

        return grid.map_dataframes(dfs, bin_fn=bin_fn, dropping_land_cells=dropping_land_cells)


def average_duplicates_by_location(
    raw: dict[str, pd.DataFrame],
    other_params: list[str] | None = None,
    temperature_col: str = "TEMPERATURE",
    loc_cols: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Average duplicate location records since a COMFORT station
    can carry more than one measurement of the same parameter
    at an identical (lon, lat, depth, time).

    Locations are matched by exact equality of the *loc_cols* values (no tolerance, time is matched to the second).

    Args:
        raw: Per-parameter DataFrames.
        other_params: Parameters to average over identical locations
            (simple mean). Defaults to all keys in *raw* other than *temperature_col*.
        temperature_col: Column for temperature. Default ``"TEMPERATURE"``.
        loc_cols: Columns identifying a unique location. Default
            ``["LONGITUDE", "LATITUDE", "LEV_M", "DATEANDTIME"]``.
    Returns:
        dict[str, pandas.DataFrame]: One DataFrame per parameter (plus
            ``LEV_DBAR`` for *temperature_col*, kept for downstream pressure
            use e.g. TEOS-10 conversions).
    """
    # Defaults: The location columns and every parameter, except temperature
    if loc_cols is None:
        loc_cols = ["LONGITUDE", "LATITUDE", "LEV_M", "DATEANDTIME"]
    if other_params is None:
        other_params = [p for p in raw if p != temperature_col]

    # Average temperature and keep pressure column
    averaged = {}
    if temperature_col in raw:
        t_avg = raw[temperature_col].groupby(loc_cols, as_index=False).agg(
            {temperature_col: "mean", "LEV_DBAR": "mean"})
        logger.info("average_duplicates_by_location: %s %d -> %d",
                     temperature_col, len(raw[temperature_col]), len(t_avg))
        averaged[temperature_col] = t_avg

    # Average other parameters
    for param in other_params:
        if param not in raw:
            continue
        avg = raw[param].groupby(loc_cols, as_index=False).agg({param: "mean"})
        logger.info("average_duplicates_by_location: %s %d -> %d", param, len(raw[param]), len(avg))
        averaged[param] = avg

    return averaged


def seasonal_mean(
    df: pd.DataFrame,
    value_col: str = "VAL",
    date_col: str = "DATEANDTIME",
    group_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Annual mean with monthly averaging to correct seasonal sampling bias.

    Args:
        df: with value, date and spatial/group columns.
        value_col: Column containing measured values.
        date_col: Column containing datetime values.
        group_cols: Columns that identify spatial cells. Defaults to
            ``["LONGITUDE", "LATITUDE", "LEV_M"]``.

    Returns:
        pd.DataFrame with columns ``group_cols + ["YEAR", value_col]``,
        one row per group per year.
    """
    # Resolve column names (insensitive to casing)
    value_col = find_col(df, value_col)
    date_col = find_col(df, date_col)

    if group_cols is None:
        group_cols = ["LONGITUDE", "LATITUDE", "LEV_M"]

    # Extract year and month data
    temp = df.copy()
    temp[date_col] = parse_timestamps(temp[date_col])
    temp["_YEAR"] = temp[date_col].dt.year
    temp["_MONTH"] = temp[date_col].dt.month

    # Monthly mean per cell per year
    monthly = temp.groupby(
        group_cols + ["_YEAR", "_MONTH"], as_index=False,
    ).agg({value_col: "mean"})

    # Annual mean as average of monthly means
    annual = monthly.groupby(
        group_cols + ["_YEAR"], as_index=False,
    ).agg({value_col: "mean"})

    return annual.rename(columns={"_YEAR": "YEAR"})


def _drop_land_cells(df_wide: pd.DataFrame) -> pd.DataFrame:
    """Remove grid cells that are on land (water=False) and never have a parameter value.

    A (LONGITUDE, LATITUDE, LEV_M) cell is dropped only if it is on land AND all
    P_* columns are NaN for every time step. This keeps the grid identical across
    time steps at a given depth: a cell that has data in at least one time step
    is kept in all time steps.

    Args:
        df_wide: Wide grid table with a 'water' column.
    Returns:
        pandas.DataFrame: *df_wide* without the empty land cells.
    """
    temp = df_wide.copy()

    # Get parameter columns
    param_tables = [x for x in temp.columns if x.startswith("P_")]
    if not param_tables:
        return temp

    # A cell ever has data if any parameter is non-NaN in any time step
    has_data = temp[param_tables].notna().any(axis=1)
    group_cols = ["LONGITUDE", "LATITUDE", "LEV_M"]
    ever_has_data = has_data.groupby([temp[c] for c in group_cols]).transform("any")

    # Drop cells that are on land and never have data, at any depth or time
    return temp[temp["water"] | ever_has_data]


def get_missing_value_info(df_wide: pd.DataFrame, parameters: list[str] | None = None) -> pd.DataFrame:
    """Count missing values per parameter in a wide grid table.

    Every row counts as a grid cell, so land cells without data raise the
    percentages unless they were dropped (see ``dropping_land_cells`` in
    :meth:`Grid.map_dataframes`).

    Args:
        df_wide: Wide grid table with ``P_*`` columns.
        parameters: Parameters to report, insensitive to casing and ``P_`` prefix.
            Default ``None`` reports every ``P_*`` column.
    Returns:
        pandas.DataFrame: Columns ``'parameter'`` (without ``P_``),
        ``'absolute'`` (number of missing cells) and ``'relative'`` (percent),
        sorted by ``'relative'``.
    """
    # Get parameter columns
    if parameters is None:
        param_tables = [x for x in df_wide.columns if x.startswith("P_")]
    else:
        param_tables = resolve_param_columns(df_wide, parameters)

    # Compute absolute missingness
    rows = [{"parameter": param_label(p), "absolute": df_wide[p].isna().sum()} for p in param_tables]
    num_nulls = pd.DataFrame(rows, columns=["parameter", "absolute"])

    # Compute relative missingness
    num_grid_cells = len(df_wide)
    if num_grid_cells == 0:
        num_nulls["relative"] = 0.0
    else:
        num_nulls["relative"] = num_nulls["absolute"] / num_grid_cells * 100
        num_nulls = num_nulls.sort_values("relative")
    return num_nulls
