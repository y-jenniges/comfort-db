from dotenv import load_dotenv

import comfort


if __name__ == "__main__":
    load_dotenv()
    parameters = ["TEMPERATURE", "SALINITY"]
    region = dict(lon_min=-32, lon_max=-28, lat_min=39, lat_max=44)
    space = dict(**region, z_edges=[0, 50, 200])

    with comfort.connect() as conn:
        chunks = comfort.plan_chunks(conn, parameters, chunk_rows=100_000, **region)
        if not chunks:
            raise SystemExit("No stations with temperature or salinity data in this region.")
        print(f"Number of chunks to load: {len(chunks)}")
        accumulator = comfort.GridAccumulator(comfort.Grid(**space))
        for data in comfort.iter_comfort(conn, parameters, chunks=chunks, depth_max=200):
            accumulator.add(data)

    first_year, last_year = accumulator.year_range()
    grid = comfort.Grid(
        **space,
        time_min=f"{first_year}-01-01 00:00:00",
        time_max=f"{last_year}-12-31 23:59:59",
        mode="Y",
        dtime=1,
    )
    annual = accumulator.to_grid(grid, agg="mean")
    print(annual.dropna(subset=["P_TEMPERATURE", "P_SALINITY"], how="all").head())
