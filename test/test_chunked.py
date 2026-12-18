"""Tests for chunked loading (plan_chunks, iter_comfort) and chunked gridding (GridAccumulator)."""
import pickle
import sqlite3
import numpy as np
import pandas as pd
import pytest

from comfort import GridAccumulator, Grid, iter_comfort, load_comfort, plan_chunks
from comfort.gridding import average_duplicates_by_location

PARAMS = ["TEMPERATURE", "SALINITY", "NITRATE"]


@pytest.fixture
def chunk_db(tmp_path):
    """40 stations. Each station with an even ID shares position and time with the previous one."""
    db_path = str(tmp_path / "chunked.sqlite")
    conn = sqlite3.connect(db_path)

    # Station table
    conn.execute("CREATE TABLE station (ID INTEGER PRIMARY KEY, LONGITUDE REAL, LATITUDE REAL, "
                 "DATEANDTIME TEXT, CRUISE_ID INTEGER NOT NULL DEFAULT 0)")
    rng = np.random.default_rng(0)
    for sid in range(1, 41):
        key = (sid - 1) // 2
        date = f"{1990 + key % 7}-{1 + key % 3:02d}-15 12:00:00"
        conn.execute("INSERT INTO station VALUES (?,?,?,?,0)", (sid, -30.5 + key % 2, 40.5 + key % 3, date))

    # Parameter tables
    for param in PARAMS:
        conn.execute(f"CREATE TABLE P_{param} (ID INTEGER, LEV_DBAR REAL, LEV_M REAL, VAL REAL, PQF1 INTEGER, "
                     f"PQF2 INTEGER, SQF INTEGER, BOTTLE_NUMBER INTEGER, PROFILE_NUMBER INTEGER, "
                     f"PROFILE_BEST INTEGER, UNITS_ID INTEGER, INSTRUMENT_ID INTEGER)")
        # Nitrate only at a few stations, so that some chunks have none
        for sid in range(1, 41 if param != "NITRATE" else 5):
            for depth in (0.0, 100.0):
                value = 35.0 if param == "SALINITY" else float(rng.uniform(1, 10))
                conn.execute(f"INSERT INTO P_{param} VALUES (?,?,?,?,1,3,0,1,1,1,3,1)", (sid, depth, depth, value))
    conn.commit()
    conn.close()
    return db_path


@pytest.fixture
def bathymetry(tmp_path):
    # Dummy bathymetry file
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    lon, lat = np.arange(-32, -27, 0.5), np.arange(39, 45, 0.5)
    path = str(tmp_path / "bathymetry.nc")
    xr.Dataset({"elevation": (["lon", "lat"], np.full((len(lon), len(lat)), -500.0))},
               coords={"lon": lon, "lat": lat}).to_netcdf(path)
    return path


def _sorted(df):
    # Sort by station ID and depth
    return df.sort_values(["ID", "LEV_M"]).reset_index(drop=True)


class TestPlanChunks:
    # Each station is in exactly one chunk, stations sharing position and time are never split
    def test_every_station_once_and_shared_locations_together(self, chunk_db):
        chunks = plan_chunks(chunk_db, PARAMS, chunk_rows=1)
        assert sorted(np.concatenate(chunks).tolist()) == list(range(1, 41))  # each station once
        for chunk in chunks:
            # Stations sharing position and time are in one chunk
            keys = {(sid - 1) // 2 for sid in chunk}
            assert set(chunk) == {sid for key in keys for sid in (2 * key + 1, 2 * key + 2)}

    # A chunk holds at most chunk_rows rows, so that several chunks are needed
    def test_chunk_rows_is_respected(self, chunk_db):
        chunks = plan_chunks(chunk_db, ["TEMPERATURE"], chunk_rows=10)
        assert all(len(chunk) * 2 <= 10 for chunk in chunks)  # each chunk has less than 10 rows
        assert len(chunks) > 1  # more than one chunk

    # Only stations passing the geographic filter are planned
    def test_station_filter(self, chunk_db):
        chunks = plan_chunks(chunk_db, PARAMS, lat_min=41.0)
        expected = {sid for sid in range(1, 41) if ((sid - 1) // 2) % 3 > 0}  # stations north of 41°N
        assert set(np.concatenate(chunks).tolist()) == expected

    # A filter that matches no station gives an empty plan
    def test_no_stations(self, chunk_db):
        assert plan_chunks(chunk_db, PARAMS, lat_min=80.0) == []

    # A chunk size <1 raises an error
    def test_invalid_chunk_rows(self, chunk_db):
        with pytest.raises(ValueError, match="chunk_rows"):
            plan_chunks(chunk_db, PARAMS, chunk_rows=0)


class TestIterComfort:
    # All chunks together give the same rows as loading everything at once, for any chunk size
    @pytest.mark.parametrize("chunk_rows", [1, 17, 10_000])
    def test_same_rows_as_load_comfort(self, chunk_db, chunk_rows):
        full = load_comfort(chunk_db, PARAMS, output="dict")
        parts = list(iter_comfort(chunk_db, PARAMS, chunk_rows=chunk_rows))
        for param in PARAMS:
            combined = pd.concat([part[param] for part in parts if not part[param].empty])
            pd.testing.assert_frame_equal(_sorted(combined), _sorted(full[param]), check_dtype=False)

    # Converted units is the same as on full load: The density needs temperature and salinity in the same chunk
    def test_unit_conversion_with_colocated_temperature_and_salinity(self, chunk_db):
        # Dummy database
        conn = sqlite3.connect(chunk_db)
        conn.execute("CREATE TABLE DATABASE_TABLES (NAME_TABLE TEXT, UNITS_ID_DEFAULT INTEGER)")
        conn.execute("CREATE TABLE UNITS (ID INTEGER, NAME_SHORT TEXT)")
        conn.execute("INSERT INTO DATABASE_TABLES VALUES ('P_NITRATE', 3)")
        conn.execute("UPDATE P_NITRATE SET UNITS_ID = 4")  # ug/L, needs salinity for density
        conn.commit()
        conn.close()

        # Load full data at once
        kwargs = dict(convert_units=True, use_density=True)
        full = load_comfort(chunk_db, PARAMS, output="dict", **kwargs)["NITRATE"]

        # Load chunked data
        parts = [part["NITRATE"] for part in iter_comfort(chunk_db, PARAMS, chunk_rows=1, **kwargs)]
        combined = pd.concat([part for part in parts if not part.empty])

        # Both conversions need to be same
        pd.testing.assert_frame_equal(_sorted(combined), _sorted(full), check_dtype=False)

    # A chunk without nitrate still returns an empty nitrate table with all columns
    def test_parameter_without_data_is_empty_with_columns(self, chunk_db):
        parts = list(iter_comfort(chunk_db, PARAMS, chunk_rows=1))
        empty = [part["NITRATE"] for part in parts if part["NITRATE"].empty]
        assert empty
        assert {"NITRATE", "LEV_M", "LONGITUDE", "LATITUDE", "DATEANDTIME"} <= set(empty[0].columns)  # the essential columns are there (subset check)
        assert empty[0]["NITRATE"].dtype == float  # the empty value column is still numeric

    # Passing part of a plan loads only those chunks, e.g. to resume an interrupted run
    def test_continue_with_part_of_the_plan(self, chunk_db):
        chunks = plan_chunks(chunk_db, PARAMS, chunk_rows=20)
        rest = list(iter_comfort(chunk_db, PARAMS, chunks=chunks[2:]))
        assert len(rest) == len(chunks) - 2  # first two chunks are omitted


class TestGridAccumulator:
    # Gridding chunk by chunk gives the same table as map_dataframes on all data
    @pytest.mark.parametrize("agg", ["seasonal_mean", "mean"])
    def test_same_table_as_map_dataframes(self, chunk_db, bathymetry, agg):
        # Spatial and temporal cells (shared by both ways of gridding)
        space = dict(
            bathymetry_grid_path=bathymetry, lon_min=-32, lon_max=-28, lat_min=39, lat_max=44, z_edges=[0, 50, 200]
        )
        time = dict(time_min="1990-01-01 00:00:00", time_max="1996-12-31 23:59:59", mode="Y", dtime=3)

        # Reference: Load and grid everything at once
        full = average_duplicates_by_location(
            {p: df.assign(LEV_DBAR=df["LEV_M"]) for p, df in load_comfort(chunk_db, PARAMS, output="dict").items()})
        expected = Grid(**space, **time).map_dataframes(full, agg=agg)

        # Chunk-wise gridding
        acc = GridAccumulator(Grid(**space))
        for raw in iter_comfort(chunk_db, PARAMS, chunk_rows=12):
            acc.add(average_duplicates_by_location(raw))
        acc = pickle.loads(pickle.dumps(acc))  # the state survives saving, e.g. to resume a run later

        # Same year ranges and the same grid table
        assert acc.year_range() == (1990, 1996)
        pd.testing.assert_frame_equal(acc.to_grid(Grid(**space, **time), agg=agg), expected, check_dtype=False)

    # A parameter without any data becomes an empty column
    def test_parameter_never_seen_is_all_nan(self, chunk_db, bathymetry):
        # Spatial cells, nitrate is added as an empty table
        space = dict(
            bathymetry_grid_path=bathymetry, lon_min=-32, lon_max=-28, lat_min=39, lat_max=44, z_edges=[0, 50, 200]
        )

        # Load temperature data
        raw = load_comfort(chunk_db, parameters=["TEMPERATURE"], output="dict")

        # Add all data as one chunk
        acc = GridAccumulator(Grid(**space))
        acc.add({**raw, "NITRATE": raw["TEMPERATURE"].iloc[0:0]})

        # Map onto a grid with time axis
        grid = Grid(**space, time_min="1990-01-01 00:00:00", time_max="1996-12-31 23:59:59", mode="Y", dtime=7)
        wide = acc.to_grid(grid)

        # Nitrate is missing everywhere, temperature is not
        assert wide["P_NITRATE"].isna().all()  # nitrate column is there but NaN
        assert wide["P_TEMPERATURE"].notna().any()

    # Unsupported grid configs raise an error
    def test_rejects_what_sums_cannot_give(self, chunk_db, bathymetry):
        # Spatial cells and grid accumulator
        space = dict(
            bathymetry_grid_path=bathymetry, lon_min=-32, lon_max=-28, lat_min=39, lat_max=44, z_edges=[0, 50, 200]
        )
        acc = GridAccumulator(Grid(**space))

        # This grid ends in the middle of a year
        grid = Grid(**space, time_min="1990-01-01 00:00:00", time_max="1996-06-30 23:59:59", mode="Y", dtime=3)

        # Only whole years can be aggregated
        with pytest.raises(ValueError, match="31 December"):
            acc.to_grid(grid)

        # A median cannot be computed from sums and counts
        with pytest.raises(ValueError, match="supports"):
            acc.to_grid(grid, agg="median")

        # Without data there is no year range
        with pytest.raises(ValueError, match="No data"):
            acc.year_range()
