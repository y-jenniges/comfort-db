"""Plotting: Profiles, T-S diagram, correlations, distributions, coverage
(``comfort.plot``). Duplicate observations at the same
(station, profile, depth) are averaged before plotting.

Requires:
    COMFORT_DB_PATH - path to the COMFORT SQLite database

Install extras:
    pip install "comfort-db[plot,scale]"
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from dotenv import load_dotenv

import comfort
from comfort.plot import (
    boxplot,
    compare_stats,
    plot_annual_coverage,
    plot_correlation,
    plot_histogram,
    plot_profile,
    plot_section,
    plot_ts_diagram,
)
from comfort.geo import along_track_distance
from comfort.physics import add_teos10_variables
from comfort.profile_analysis import average_duplicates_by_profile, mixed_layer_depth, pycnocline_depth
from comfort.qc import flag_salinity_like_oxygen
from comfort.units import UnitsConverter

load_dotenv()

# A profile is identified by (ID, PROFILE_NUMBER), LEV_M adds the depth
JOIN_KEY = ["ID", "PROFILE_NUMBER", "LEV_M"]

DEFAULT_OUT_DIR = "output/plotting"

# North Atlantic subregion
AREA = {"lon_min": -30, "lon_max": 0, "lat_min": 45, "lat_max": 65}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create the example plots of comfort.plot.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Directory to save the figures in.")
    out_dir = Path(parser.parse_args().out_dir)

    # Get path to DB from .env
    db_path = os.environ.get("COMFORT_DB_PATH", "")
    if not db_path:
        sys.exit("COMFORT_DB_PATH is not set. Point it to your COMFORT SQLite database.")

    # Load T, S, O2 from a North Atlantic subregion
    print("Loading TEMPERATURE, SALINITY, OXYGEN (North Atlantic, QC_GOOD)...")
    with comfort.connect(db_path) as conn:
        dfs = comfort.load_comfort(
            conn, parameters=["TEMPERATURE", "SALINITY", "OXYGEN"],
            quality_flags=comfort.QC_GOOD,
            **AREA,
            output="dict", convert_units=True
        )
        # Check oxygen default unit (for plotting)
        oxygen_unit = UnitsConverter.from_connection(conn).default_unit_name("P_OXYGEN")

        # Cruises with stations in the area in 1988
        cruises = comfort.list_cruises(conn, **AREA, date_min="1988-01-01 00:00:00", date_max="1988-12-31 23:59:59")

        # Load only one specific cruise (without AREA, all stations of the cruise are returned)
        cruise_id = 30084274  # cruise between Iceland and Faroe Islands
        df_cruise = comfort.load_comfort(
            conn, parameters=["OXYGEN"], cruise_ids=cruise_id,
            quality_flags=comfort.QC_GOOD,
            output="dict", convert_units=True
        )["OXYGEN"]
    print(f"  {len(cruises)} cruises in the area in 1988. Cruise used for the section:")
    print(cruises[cruises["CRUISE_ID"] == cruise_id].to_string(index=False))
    oxygen_label = f"Oxygen [{oxygen_unit}]" if oxygen_unit else "Oxygen"

    # Drop OXYGEN rows that are copies of the salinity (known COMFORT data issue)
    suspect = flag_salinity_like_oxygen(dfs["OXYGEN"])
    print(f"  Dropping {suspect.sum()}/{len(dfs['OXYGEN'])} OXYGEN rows with salinity-like values")
    dfs["OXYGEN"] = dfs["OXYGEN"][~suspect].copy()
    df_cruise = df_cruise[~flag_salinity_like_oxygen(df_cruise)].copy()

    # Average duplicate records at the same (station, profile, depth) per
    # parameter - e.g. repeated sensor readings within a single cast
    averaged = average_duplicates_by_profile(dfs)
    df_t, df_s, df_o = averaged["TEMPERATURE"], averaged["SALINITY"], averaged["OXYGEN"]

    # Print profile stats
    for parameter, df in [("TEMPERATURE", df_t), ("SALINITY", df_s), ("OXYGEN", df_o)]:
        n_prof = df[["ID", "PROFILE_NUMBER"]].drop_duplicates().shape[0]
        print(f"  {parameter}: {len(df)} rows, {n_prof} profiles")
    print()

    # Merge T + S and T + O for multi-parameter plots
    df_ts = df_t.merge(df_s[JOIN_KEY + ["SALINITY"]], on=JOIN_KEY)

    # TEOS-10 variables (SA, CT, sigma0): Needed for the T-S diagram contours and the density profile
    df_ts = add_teos10_variables(df_ts, sp_col="SALINITY", t_col="TEMPERATURE", pressure_col="LEV_DBAR")
    df_to = df_t.merge(df_o[JOIN_KEY + ["OXYGEN"]], on=JOIN_KEY)

    # --- Figure 1: Profiles, section, T-S, correlation (2x2 grid) ---
    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1a. Vertical temperature profiles (first 5 stations) with mixed layer depth
    sample_ids = sorted(df_t["ID"].unique())[:5]
    df_t_sample = df_t[df_t["ID"].isin(sample_ids)]
    mld = mixed_layer_depth(df_t_sample, temperature_col="TEMPERATURE", depth_col="LEV_M")
    plot_profile(df_t_sample,
                 value_col="TEMPERATURE", xlabel="Temperature [°C]",
                 depth_markers=mld, depth_marker_col="MLD_m",
                 ax=axes[0, 0])
    axes[0, 0].set_title("Temperature profiles (dashed = MLD)")

    # 1b. Oxygen section - binned
    plot_section(df_o, value_col="OXYGEN", colourbar_label=oxygen_label, binned=True, ax=axes[0, 1])
    axes[0, 1].set_title("Oxygen section (binned mean)")

    # 1c. T-S diagram with isopycnal contours and depth colouring (the contours need SA and CT)
    plot_ts_diagram(df_ts, temperature_col="CT", salinity_col="SA",
                    ylabel="Conservative Temperature [°C]", xlabel="Absolute Salinity [g/kg]",
                    ax=axes[1, 0])

    # 1d. Correlation: Temperature vs. oxygen - hexbin
    plot_correlation(df_to, x_col="TEMPERATURE", y_col="OXYGEN",
                     xlabel="Temperature [°C]", ylabel=oxygen_label,
                     kind="hexbin", ax=axes[1, 1])

    fig.suptitle("COMFORT - North Atlantic overview", fontsize=14)
    fig.tight_layout()

    # --- Figure 2: Density profile with pycnocline depth (same 5 stations) ---
    df_dens_sample = df_ts[df_ts["ID"].isin(sample_ids)]
    pyc = pycnocline_depth(df_dens_sample, density_col="sigma0", depth_col="LEV_M")
    ax_pyc = plot_profile(df_dens_sample, value_col="sigma0",
                          xlabel=r"$\sigma_0$ [kg/m$^3$]",
                          depth_markers=pyc, depth_marker_col="pycnocline_depth_m")
    ax_pyc.set_title("Density profiles (dashed = pycnocline depth)")

    # --- Figure 3: Oxygen section along a cruise track
    df_o_transect = average_duplicates_by_profile({"OXYGEN": df_cruise})["OXYGEN"]

    # Compute cumulative distances along track
    df_o_transect["DISTANCE_KM"] = along_track_distance(df_o_transect, order_col="DATEANDTIME")

    # Plot section along the track
    ax_transect = plot_section(df_o_transect, value_col="OXYGEN", colourbar_label=oxygen_label,
                               along_col="DISTANCE_KM", xlabel="Distance along track [km]",
                               binned=True)
    ax_transect.set_title(f"Oxygen section along the track of cruise {cruise_id}")

    # --- Figure 4: Distributions (1x2) ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))

    boxplot(df_o, value_col="OXYGEN", title=oxygen_label, ax=axes2[0])
    plot_histogram(df_t, value_col="TEMPERATURE", title="Temperature [°C]",
                   ax=axes2[1])

    fig2.suptitle("Distributions", fontsize=14)
    fig2.tight_layout()

    # --- Figure 5: Comparative boxplots across depth groups ---
    df_combined = df_t[JOIN_KEY + ["TEMPERATURE"]].merge(
        df_s[JOIN_KEY + ["SALINITY"]], on=JOIN_KEY,
    ).merge(
        df_o[JOIN_KEY + ["OXYGEN"]], on=JOIN_KEY,
    )
    df_combined["depth_bin"] = pd.cut(
        df_combined["LEV_M"], bins=[0, 100, 500, 2000],
        labels=["Shallow", "Intermediate", "Deep"],
    )
    df_combined = df_combined.dropna(subset=["depth_bin"])

    ax_compare = compare_stats(
        df_combined, group_col="depth_bin",
        value_cols=["TEMPERATURE", "SALINITY", "OXYGEN"],
        value_labels={
            "TEMPERATURE": "Temperature",
            "SALINITY": "Salinity",
            "OXYGEN": "Oxygen",
        },
    )
    # Move legend out of the plot
    sns.move_legend(ax_compare, "upper left", bbox_to_anchor=(1.01, 1))

    # --- Figure 6: Annual observation coverage ---
    ax_coverage = plot_annual_coverage({"TEMPERATURE": df_t, "SALINITY": df_s, "OXYGEN": df_o})

    # Save all figures
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "overview": fig,
        "density_profiles": ax_pyc.figure,
        "oxygen_transect": ax_transect.figure,
        "distributions": fig2,
        "compare_stats": ax_compare.figure,
        "annual_coverage": ax_coverage.figure,
    }
    for figure_name, figure in figures.items():
        figure.savefig(out_dir / f"{figure_name}.png", dpi=150, bbox_inches="tight")
    print(f"Saved {len(figures)} figures to {out_dir}")

    plt.show()
