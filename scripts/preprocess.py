"""Preprocess downloaded MeteoSwiss TabsD, SwissMetNet stations, and aligned 1 km DEM.

Produces:
  - data/processed/tabsd_2km.npz          (full 1991-2024 daily 2 km dataset + terrain + splits)
  - data/processed/tabsd_1km_fields.npy   (float16 1 km daily fields, memmap-friendly for Week 2)
  - data/processed/tabsd_1km_meta.npz     (1 km terrain features, raw DEM, valid mask, dates, stats)
  - data/processed/stations_meta.csv      (aligned SwissMetNet metadata + 1 km / 2 km pixel coords)
  - data/processed/stations_daily_temp.npz (aligned daily tre200d0 matrix + grid-sampled pseudo-obs)
  - outputs/eda_report.json & outputs/figures/eda_summary.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from swiss_climate_flow.data.preprocessing import (
    PAD_H_1KM,
    PAD_H_2KM,
    PAD_W_1KM,
    PAD_W_2KM,
    bilinear_sample_2d,
    compute_terrain_features,
    downsample_2x_masked,
    load_dem_1km_padded,
    load_tabsd_year,
    lv95_to_1km_rowcol,
    rowcol_1km_to_2km,
)


def build_station_dataset(
    raw_smn_dir: Path,
    dates: np.ndarray,
    dem_1km: np.ndarray,
    dem_2km: np.ndarray,
    mask_1km: np.ndarray,
    mask_2km: np.ndarray,
    val_start_year: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Align SwissMetNet stations & daily mean temperature (tre200d0) to TabsD dates."""
    meta_path = raw_smn_dir / "ogd-smn_meta_stations.csv"
    df_meta = pd.read_csv(meta_path, sep=";", encoding="latin1")
    date_index = pd.to_datetime(dates)
    date_to_idx = {d: i for i, d in enumerate(date_index)}
    n_days = len(dates)

    val_mask_days = date_index.year >= val_start_year

    rows_meta = []
    temp_cols = []

    for _, row in df_meta.iterrows():
        abbr = str(row["station_abbr"]).strip()
        east = float(row["station_coordinates_lv95_east"])
        north = float(row["station_coordinates_lv95_north"])
        elev_m = float(row["station_height_masl"])

        r1, c1 = lv95_to_1km_rowcol(east, north)
        r2, c2 = rowcol_1km_to_2km(r1, c1)
        r1_i, c1_i = int(round(float(r1))), int(round(float(c1)))
        r2_i, c2_i = int(round(float(r2))), int(round(float(c2)))

        # Must lie inside valid 1 km and 2 km Swiss masks
        if not (0 <= r1_i < PAD_H_1KM and 0 <= c1_i < PAD_W_1KM and mask_1km[r1_i, c1_i]):
            continue
        if not (0 <= r2_i < PAD_H_2KM and 0 <= c2_i < PAD_W_2KM and mask_2km[r2_i, c2_i]):
            continue

        csv_path = raw_smn_dir / "daily" / f"ogd-smn_{abbr.lower()}_d_historical.csv"
        if not csv_path.exists():
            continue

        df_st = pd.read_csv(
            csv_path,
            sep=";",
            usecols=lambda c: c in {"reference_timestamp", "tre200d0"},
            low_memory=False,
        )
        if "tre200d0" not in df_st.columns:
            continue

        st_dates = pd.to_datetime(
            df_st["reference_timestamp"], format="%d.%m.%Y %H:%M", errors="coerce"
        )
        st_vals = pd.to_numeric(df_st["tre200d0"], errors="coerce")

        series = np.full(n_days, np.nan, dtype=np.float32)
        valid_rows = st_dates.notna() & st_vals.notna()
        for dt, val in zip(st_dates[valid_rows], st_vals[valid_rows]):
            idx = date_to_idx.get(dt)
            if idx is not None:
                series[idx] = float(val)

        # Require at least 50% coverage in val+test era (2019-2024)
        valtest_cov = float(np.isfinite(series[val_mask_days]).mean())
        if valtest_cov < 0.50:
            continue

        grid_elev_1km = float(bilinear_sample_2d(dem_1km, np.array([r1]), np.array([c1]))[0])
        grid_elev_2km = float(bilinear_sample_2d(dem_2km, np.array([r2]), np.array([c2]))[0])

        rows_meta.append(
            {
                "station_abbr": abbr,
                "station_name": str(row.get("station_name", "")),
                "canton": str(row.get("station_canton", "")),
                "east_lv95": east,
                "north_lv95": north,
                "station_elev_m": elev_m,
                "grid_elev_1km_m": grid_elev_1km,
                "grid_elev_2km_m": grid_elev_2km,
                "elev_diff_1km_m": elev_m - grid_elev_1km,
                "elev_diff_2km_m": elev_m - grid_elev_2km,
                "row_1km": float(r1),
                "col_1km": float(c1),
                "row_2km": float(r2),
                "col_2km": float(c2),
                "valtest_coverage": valtest_cov,
            }
        )
        temp_cols.append(series)

    df_out = pd.DataFrame(rows_meta).sort_values("station_abbr").reset_index(drop=True)
    order = [
        rows_meta.index(next(r for r in rows_meta if r["station_abbr"] == a))
        for a in df_out["station_abbr"]
    ]
    temp_matrix = np.stack([temp_cols[i] for i in order], axis=1)  # (T, N_stations)
    return df_out, temp_matrix


def make_eda_figure(
    fields_2km: np.ndarray,
    mask_2km: np.ndarray,
    dem_2km: np.ndarray,
    dates: np.ndarray,
    df_stations: pd.DataFrame,
    station_temps: np.ndarray,
    out_path: Path,
) -> dict:
    """Create EDA summary figure and compute diagnostic statistics."""
    dt = pd.to_datetime(dates)
    # Pick a representative winter day (Jan 2020) and summer day (Jul 2020)
    winter_idx = int(np.where((dt.year == 2020) & (dt.month == 1) & (dt.day == 15))[0][0])
    summer_idx = int(np.where((dt.year == 2020) & (dt.month == 7) & (dt.day == 31))[0][0])

    # Compare real station measurements vs bilinear grid values on Val (2019-2021)
    val_idx = np.where((dt.year >= 2019) & (dt.year <= 2021))[0]
    grid_at_st = bilinear_sample_2d(
        fields_2km[val_idx],
        df_stations["row_2km"].values,
        df_stations["col_2km"].values,
    )  # (T_val, N_st)
    real_at_st = station_temps[val_idx]
    both_ok = np.isfinite(real_at_st) & np.isfinite(grid_at_st)
    diff = real_at_st[both_ok] - grid_at_st[both_ok]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    # 1. Elevation + station network
    dem_plot = np.where(mask_2km, dem_2km, np.nan)
    im0 = axes[0, 0].imshow(dem_plot, cmap="terrain")
    axes[0, 0].scatter(
        df_stations["col_2km"],
        df_stations["row_2km"],
        c="crimson",
        s=14,
        edgecolors="white",
        linewidths=0.4,
        label=f"SwissMetNet (N={len(df_stations)})",
    )
    axes[0, 0].set_title("2 km Aligned DEM & SwissMetNet Stations")
    axes[0, 0].legend(loc="lower right", fontsize=9)
    plt.colorbar(im0, ax=axes[0, 0], label="Elevation (m)", shrink=0.8)

    # 2. Winter day TabsD
    w_plot = np.where(mask_2km, fields_2km[winter_idx], np.nan)
    im1 = axes[0, 1].imshow(w_plot, cmap="RdBu_r", vmin=-18, vmax=12)
    axes[0, 1].set_title(f"TabsD Winter Sample ({dates[winter_idx]})")
    plt.colorbar(im1, ax=axes[0, 1], label="Temp (°C)", shrink=0.8)

    # 3. Summer day TabsD
    s_plot = np.where(mask_2km, fields_2km[summer_idx], np.nan)
    im2 = axes[1, 0].imshow(s_plot, cmap="RdBu_r", vmin=0, vmax=30)
    axes[1, 0].set_title(f"TabsD Summer Sample ({dates[summer_idx]})")
    plt.colorbar(im2, ax=axes[1, 0], label="Temp (°C)", shrink=0.8)

    # 4. Real station vs 2 km grid discrepancy histogram
    axes[1, 1].hist(diff, bins=80, range=(-6, 6), color="steelblue", alpha=0.85, density=True)
    axes[1, 1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1, 1].set_title(
        f"Station vs 2 km Grid Discrepancy (Val 2019–2021)\n"
        f"Bias={diff.mean():+.2f}°C, RMSE={np.sqrt((diff**2).mean()):.2f}°C"
    )
    axes[1, 1].set_xlabel("Station tre200d0 − Grid TabsD (°C)")
    axes[1, 1].set_ylabel("Density")

    for ax in axes.flat[:3]:
        ax.set_xticks([])
        ax.set_yticks([])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "station_vs_grid_2km_val_bias_c": float(diff.mean()),
        "station_vs_grid_2km_val_rmse_c": float(np.sqrt((diff**2).mean())),
        "station_vs_grid_2km_val_mae_c": float(np.abs(diff).mean()),
        "station_elev_diff_2km_abs_mean_m": float(df_stations["elev_diff_2km_m"].abs().mean()),
        "station_elev_diff_1km_abs_mean_m": float(df_stations["elev_diff_1km_m"].abs().mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess TabsD, DEM, and SMN stations.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--start-year", type=int, default=1991)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--train-end-year", type=int, default=2018)
    parser.add_argument("--val-end-year", type=int, default=2021)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    years = list(range(args.start_year, args.end_year + 1))

    # 1. Load DEM
    dem_1km = load_dem_1km_padded(args.raw_dir / "dem_swiss_1km_lv95.tif")

    # 2. First pass: collect dates & build consistent valid_mask across all years
    print("Loading yearly TabsD NetCDFs...")
    yearly_arrays = []
    yearly_dates = []
    valid_mask_1km = np.ones((PAD_H_1KM, PAD_W_1KM), dtype=bool)

    for y in tqdm(years, desc="Reading NetCDF"):
        nc_path = args.raw_dir / "tabsd" / f"tabsd_{y}.nc"
        arr, dts = load_tabsd_year(nc_path)
        valid_mask_1km &= np.all(np.isfinite(arr), axis=0)
        yearly_arrays.append(arr)
        yearly_dates.append(dts)

    # Also ensure DEM is finite everywhere inside valid_mask_1km
    valid_mask_1km &= np.isfinite(dem_1km)
    dates = np.concatenate(yearly_dates, axis=0)
    n_days = len(dates)
    dt_index = pd.to_datetime(dates)
    doy = dt_index.dayofyear.values.astype(np.int16)

    train_idx = np.where(dt_index.year <= args.train_end_year)[0]
    val_idx = np.where(
        (dt_index.year > args.train_end_year) & (dt_index.year <= args.val_end_year)
    )[0]
    test_idx = np.where(dt_index.year > args.val_end_year)[0]

    print(
        f"Total days: {n_days} | Train ({args.start_year}-{args.train_end_year}): {len(train_idx)} "
        f"| Val ({args.train_end_year + 1}-{args.val_end_year}): {len(val_idx)} "
        f"| Test ({args.val_end_year + 1}-{args.end_year}): {len(test_idx)}"
    )
    print(f"Valid 1 km Swiss pixels: {int(valid_mask_1km.sum())} / {PAD_H_1KM * PAD_W_1KM}")

    # 3. Downsample DEM to 2 km & compute terrain features at both resolutions
    dem_2km, valid_mask_2km = downsample_2x_masked(dem_1km, valid_mask_1km, min_valid_subpixels=2)
    dem_2km = np.where(valid_mask_2km, dem_2km, np.nan)
    print(f"Valid 2 km Swiss pixels: {int(valid_mask_2km.sum())} / {PAD_H_2KM * PAD_W_2KM}")

    terrain_1km, terrain_names, terrain_stats_1km = compute_terrain_features(
        dem_1km, valid_mask_1km, pixel_size_m=1000.0
    )
    terrain_2km, _, terrain_stats_2km = compute_terrain_features(
        dem_2km, valid_mask_2km, pixel_size_m=2000.0
    )

    # 4. Assemble 2 km float32 fields + 1 km float16 fields cleanly year-by-year (low peak RAM)
    fields_2km = np.zeros((n_days, PAD_H_2KM, PAD_W_2KM), dtype=np.float32)
    fields_1km_path = args.out_dir / "tabsd_1km_fields.npy"
    fields_1km_mm = np.lib.format.open_memmap(
        fields_1km_path, mode="w+", dtype=np.float16, shape=(n_days, PAD_H_1KM, PAD_W_1KM)
    )

    cursor = 0
    for arr in tqdm(yearly_arrays, desc="Packing 1 km & 2 km"):
        k = arr.shape[0]
        arr_clean = np.where(valid_mask_1km, arr, 0.0).astype(np.float32)
        fields_1km_mm[cursor : cursor + k] = arr_clean.astype(np.float16)
        f2, _ = downsample_2x_masked(arr_clean, valid_mask_1km, min_valid_subpixels=2)
        fields_2km[cursor : cursor + k] = f2
        cursor += k
    fields_1km_mm.flush()
    del fields_1km_mm, yearly_arrays

    # 5. Compute train-only temperature mean & std over valid pixels
    train_vals_2km = fields_2km[train_idx][:, valid_mask_2km]
    temp_mean = float(train_vals_2km.mean())
    temp_std = float(train_vals_2km.std())
    print(f"Train temperature stats (2 km): mean={temp_mean:.3f}°C, std={temp_std:.3f}°C")

    # 6. Align SwissMetNet stations
    df_stations, station_temps = build_station_dataset(
        raw_smn_dir=args.raw_dir / "smn",
        dates=dates,
        dem_1km=dem_1km,
        dem_2km=dem_2km,
        mask_1km=valid_mask_1km,
        mask_2km=valid_mask_2km,
        val_start_year=args.train_end_year + 1,
    )
    print(
        f"Aligned {len(df_stations)} SwissMetNet stations "
        f"(elev range: {df_stations['station_elev_m'].min():.0f}m - {df_stations['station_elev_m'].max():.0f}m, "
        f">1500m count: {int((df_stations['station_elev_m'] > 1500).sum())})"
    )

    # Also precompute grid-sampled pseudo-observations at 2 km for fast grid-consistent evaluation
    grid_pseudo_2km = bilinear_sample_2d(
        fields_2km,
        df_stations["row_2km"].values,
        df_stations["col_2km"].values,
    ).astype(np.float32)

    # 7. Save processed artifacts
    np.savez(
        args.out_dir / "tabsd_2km.npz",
        fields=fields_2km,
        terrain=terrain_2km,
        dem_m=np.where(valid_mask_2km, dem_2km, 0.0).astype(np.float32),
        valid_mask=valid_mask_2km,
        dates=dates.astype("datetime64[D]").astype(str),
        doy=doy,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        temp_mean=np.float32(temp_mean),
        temp_std=np.float32(temp_std),
        terrain_names=np.array(terrain_names),
    )

    np.savez(
        args.out_dir / "tabsd_1km_meta.npz",
        terrain=terrain_1km,
        dem_m=np.where(valid_mask_1km, dem_1km, 0.0).astype(np.float32),
        valid_mask=valid_mask_1km,
        dates=dates.astype("datetime64[D]").astype(str),
        doy=doy,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        temp_mean=np.float32(temp_mean),
        temp_std=np.float32(temp_std),
        terrain_names=np.array(terrain_names),
    )

    df_stations.to_csv(args.out_dir / "stations_meta.csv", index=False)
    np.savez(
        args.out_dir / "stations_daily_temp.npz",
        real_temp=station_temps,
        grid_pseudo_2km=grid_pseudo_2km,
        dates=dates.astype("datetime64[D]").astype(str),
        station_abbr=df_stations["station_abbr"].values,
    )

    # 8. Generate EDA summary figure & JSON report
    eda_stats = make_eda_figure(
        fields_2km=fields_2km,
        mask_2km=valid_mask_2km,
        dem_2km=dem_2km,
        dates=dates,
        df_stations=df_stations,
        station_temps=station_temps,
        out_path=args.outputs_dir / "figures" / "eda_summary.png",
    )
    report = {
        "years": [args.start_year, args.end_year],
        "n_days_total": int(n_days),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "valid_pixels_1km": int(valid_mask_1km.sum()),
        "valid_pixels_2km": int(valid_mask_2km.sum()),
        "train_temp_mean_c": temp_mean,
        "train_temp_std_c": temp_std,
        "n_stations_aligned": int(len(df_stations)),
        "n_stations_above_1500m": int((df_stations["station_elev_m"] > 1500.0).sum()),
        "terrain_stats_1km": terrain_stats_1km,
        "terrain_stats_2km": terrain_stats_2km,
        **eda_stats,
    }
    report_path = args.outputs_dir / "eda_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved EDA report to {report_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
