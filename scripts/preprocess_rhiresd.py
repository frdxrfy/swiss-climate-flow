"""Preprocess MeteoSwiss RhiresD (1 km daily precipitation, 1991-2024) aligned to TabsD LV95 grid.

Produces:
  - data/processed/rhiresd_1km_fields.npy    (float16 1 km raw daily precip in mm/day, memmap)
  - data/processed/rhiresd_1km_meta.npz      (aligned terrain, mask, dates, splits, log1p stats)
  - data/processed/stations_daily_precip.npz (aligned SwissMetNet rre150d0 daily precip matrix)
  - outputs/eda_rhiresd_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from swiss_climate_flow.data.preprocessing import (
    PAD_H_1KM,
    PAD_W_1KM,
    bilinear_sample_2d,
    load_rhiresd_year,
)


def extract_station_precip(
    raw_smn_dir: Path,
    df_stations: pd.DataFrame,
    dates: np.ndarray,
) -> np.ndarray:
    """Extract daily precipitation sum (rre150d0, mm) for the 148 aligned SwissMetNet stations."""
    date_index = pd.to_datetime(dates)
    date_to_idx = {d: i for i, d in enumerate(date_index)}
    n_days = len(dates)
    n_st = len(df_stations)
    precip_mat = np.full((n_days, n_st), np.nan, dtype=np.float32)

    for j, abbr in enumerate(df_stations["station_abbr"].astype(str)):
        csv_path = raw_smn_dir / "daily" / f"ogd-smn_{abbr.lower()}_d_historical.csv"
        if not csv_path.exists():
            continue
        df_st = pd.read_csv(
            csv_path,
            sep=";",
            usecols=lambda c: c in {"reference_timestamp", "rre150d0"},
            low_memory=False,
        )
        if "rre150d0" not in df_st.columns:
            continue
        st_dates = pd.to_datetime(
            df_st["reference_timestamp"], format="%d.%m.%Y %H:%M", errors="coerce"
        )
        st_vals = pd.to_numeric(df_st["rre150d0"], errors="coerce")
        valid = st_dates.notna() & st_vals.notna()
        for dt, val in zip(st_dates[valid], st_vals[valid]):
            idx = date_to_idx.get(dt)
            if idx is not None:
                precip_mat[idx, j] = max(0.0, float(val))
    return precip_mat


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess 1 km RhiresD daily precipitation.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--start-year", type=int, default=1991)
    parser.add_argument("--end-year", type=int, default=2024)
    args = parser.parse_args()

    tabsd_meta = np.load(args.out_dir / "tabsd_1km_meta.npz", allow_pickle=True)
    ref_dates = tabsd_meta["dates"]
    ref_mask = tabsd_meta["valid_mask"].astype(bool)
    train_idx = tabsd_meta["train_idx"].astype(np.int64)
    val_idx = tabsd_meta["val_idx"].astype(np.int64)
    test_idx = tabsd_meta["test_idx"].astype(np.int64)
    doy = tabsd_meta["doy"].astype(np.int16)
    df_stations = pd.read_csv(args.out_dir / "stations_meta.csv")

    years = list(range(args.start_year, args.end_year + 1))
    n_days = len(ref_dates)

    fields_path = args.out_dir / "rhiresd_1km_fields.npy"
    fields_mm = np.lib.format.open_memmap(
        fields_path, mode="w+", dtype=np.float16, shape=(n_days, PAD_H_1KM, PAD_W_1KM)
    )

    # Accumulate exact train-only log1p mean/std via Welford/sum stats (low RAM)
    valid_mask_rh = ref_mask.copy()
    all_dates = []
    cursor = 0
    for y in tqdm(years, desc="Reading & packing RhiresD"):
        nc_path = args.raw_dir / "rhiresd" / f"rhiresd_{y}.nc"
        arr, dts = load_rhiresd_year(nc_path)
        k = arr.shape[0]
        finite_year = np.all(np.isfinite(arr), axis=0)
        valid_mask_rh &= finite_year
        arr_clean = np.where(ref_mask & np.isfinite(arr), np.maximum(arr, 0.0), 0.0).astype(
            np.float32
        )
        fields_mm[cursor : cursor + k] = np.clip(arr_clean, 0.0, 65000.0).astype(np.float16)
        all_dates.append(dts.astype("datetime64[D]").astype(str))
        cursor += k
    fields_mm.flush()

    packed_dates = np.concatenate(all_dates, axis=0)
    assert len(packed_dates) == n_days, f"Day count mismatch: {len(packed_dates)} vs {n_days}"
    assert np.array_equal(packed_dates, ref_dates), "RhiresD dates do not match TabsD dates!"

    # Zero out any pixels outside intersection mask and compute exact train log1p statistics
    if not np.array_equal(valid_mask_rh, ref_mask):
        dropped = int(ref_mask.sum() - valid_mask_rh.sum())
        print(f"Intersection valid mask dropped {dropped} boundary pixels -> {int(valid_mask_rh.sum())} valid")
        for i in range(0, n_days, 365):
            blk = np.asarray(fields_mm[i : i + 365], dtype=np.float32)
            blk[:, ~valid_mask_rh] = 0.0
            fields_mm[i : i + 365] = blk.astype(np.float16)
        fields_mm.flush()

    # Train-only log1p stats & quantiles (1991-2018)
    n_pix = int(valid_mask_rh.sum())
    sum_z = 0.0
    sum_z2 = 0.0
    total_cnt = 0
    wet_1mm = 0
    heavy_10mm = 0
    sample_vals = []
    rng = np.random.default_rng(42)

    for start in tqdm(range(0, len(train_idx), 256), desc="Train log1p stats"):
        idx_chunk = train_idx[start : start + 256]
        vals = np.asarray(fields_mm[idx_chunk], dtype=np.float32)[:, valid_mask_rh]
        z = np.log1p(np.maximum(vals, 0.0)).astype(np.float64)
        sum_z += float(z.sum())
        sum_z2 += float((z * z).sum())
        total_cnt += z.size
        wet_1mm += int((vals >= 1.0).sum())
        heavy_10mm += int((vals >= 10.0).sum())
        # Subsample ~200k values per chunk for accurate quantiles
        flat = vals.ravel()
        take = min(200_000, flat.size)
        sample_vals.append(flat[rng.choice(flat.size, size=take, replace=False)])

    log1p_mean = sum_z / total_cnt
    log1p_std = float(np.sqrt(max(sum_z2 / total_cnt - log1p_mean**2, 1e-8)))
    sample_all = np.concatenate(sample_vals)
    q95 = float(np.percentile(sample_all, 95))
    q99 = float(np.percentile(sample_all, 99))
    max_train = float(sample_all.max())

    print(
        f"RhiresD Train (1991-2018) stats: valid_px={n_pix}, "
        f"log1p_mean={log1p_mean:.4f}, log1p_std={log1p_std:.4f}, "
        f"wet>=1mm={100 * wet_1mm / total_cnt:.1f}%, heavy>=10mm={100 * heavy_10mm / total_cnt:.1f}%, "
        f"p95={q95:.1f} mm, p99={q99:.1f} mm"
    )

    # Extract SwissMetNet rre150d0 daily precipitation for the 148 aligned stations
    station_precip = extract_station_precip(args.raw_dir / "smn", df_stations, ref_dates)
    val_cov = float(np.isfinite(station_precip[val_idx]).mean())
    test_cov = float(np.isfinite(station_precip[test_idx]).mean())

    # Compare real station rre150d0 vs 1 km RhiresD grid on Val (2019-2021)
    val_fields = np.asarray(fields_mm[val_idx], dtype=np.float32)
    grid_at_st = bilinear_sample_2d(
        val_fields, df_stations["row_1km"].values, df_stations["col_1km"].values
    )
    real_val = station_precip[val_idx]
    both_ok = np.isfinite(real_val) & np.isfinite(grid_at_st)
    diff = real_val[both_ok] - grid_at_st[both_ok]
    val_st_rmse = float(np.sqrt(np.mean(diff**2)))
    val_st_bias = float(np.mean(diff))

    # Reuse exact terrain features from TabsD 1 km (update valid_mask channel if boundary changed)
    terrain_1km = tabsd_meta["terrain"].astype(np.float32).copy()
    terrain_1km[-1] = valid_mask_rh.astype(np.float32)

    np.savez(
        args.out_dir / "rhiresd_1km_meta.npz",
        terrain=terrain_1km,
        dem_m=np.where(valid_mask_rh, tabsd_meta["dem_m"], 0.0).astype(np.float32),
        valid_mask=valid_mask_rh,
        dates=ref_dates,
        doy=doy,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        log1p_mean=np.float32(log1p_mean),
        log1p_std=np.float32(log1p_std),
        terrain_names=tabsd_meta["terrain_names"],
    )

    np.savez(
        args.out_dir / "stations_daily_precip.npz",
        real_precip=station_precip,
        dates=ref_dates,
        station_abbr=df_stations["station_abbr"].values,
    )

    report = {
        "years": [args.start_year, args.end_year],
        "n_days_total": int(n_days),
        "valid_pixels_1km": n_pix,
        "train_log1p_mean": float(log1p_mean),
        "train_log1p_std": float(log1p_std),
        "train_wet_frac_1mm": float(wet_1mm / total_cnt),
        "train_heavy_frac_10mm": float(heavy_10mm / total_cnt),
        "train_p95_mm": q95,
        "train_p99_mm": q99,
        "train_sample_max_mm": max_train,
        "smn_rre150d0_val_coverage": val_cov,
        "smn_rre150d0_test_coverage": test_cov,
        "smn_vs_rhiresd_1km_val_rmse_mm": val_st_rmse,
        "smn_vs_rhiresd_1km_val_bias_mm": val_st_bias,
    }
    report_path = args.outputs_dir / "eda_rhiresd_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
