"""Evaluate Ordinary Kriging (OK) and Kriging with External Drift (KED) on 2 km Validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from swiss_climate_flow.baselines.kriging import predict_ked, predict_ordinary_kriging
from swiss_climate_flow.data.preprocessing import PAD_H_2KM, PAD_W_2KM, rowcol_to_lv95
from swiss_climate_flow.eval.metrics import (
    gaussian_coverage_90,
    gaussian_crps,
    point_metrics,
    psd_log_error,
    spatial_gradient_metrics,
    spread_skill_ratio,
)
from swiss_climate_flow.eval.splits import build_standard_splits


def select_stratified_val_days(
    dates: np.ndarray, val_idx: np.ndarray, per_month_per_year: int = 1
) -> np.ndarray:
    """Deterministically select seasonally stratified days across all Validation months/years.

    With per_month_per_year=1 across 3 val years (2019-2021): 36 days (15th of every month).
    With per_month_per_year=2 across 3 val years: 72 days (5th & 20th of every month).
    """
    dt = pd.to_datetime(dates[val_idx])
    target_days = [15] if per_month_per_year == 1 else [5, 20]
    sel = np.isin(dt.day, target_days)
    return val_idx[sel]


def evaluate_kriging_split(
    method: str,
    day_indices: np.ndarray,
    fields: np.ndarray,
    dem_m: np.ndarray,
    valid_mask: np.ndarray,
    grid_east_m: np.ndarray,
    grid_north_m: np.ndarray,
    df_stations: pd.DataFrame,
    obs_matrix: np.ndarray,
    truth_station_matrix: np.ndarray,
    obs_mask: np.ndarray,
    use_station_elev_for_obs: bool,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Run OK or KED across selected days and compute held-out station & full-grid metrics."""
    st_e = df_stations["east_lv95"].values
    st_n = df_stations["north_lv95"].values
    st_elev_obs = (
        df_stations["station_elev_m"].values
        if use_station_elev_for_obs
        else df_stations["grid_elev_2km_m"].values
    )
    st_elev_hidden = (
        df_stations["station_elev_m"].values
        if use_station_elev_for_obs
        else df_stations["grid_elev_2km_m"].values
    )

    hid_mask = ~obs_mask
    valid_e = grid_east_m[valid_mask]
    valid_n = grid_north_m[valid_mask]
    valid_z = dem_m[valid_mask]

    n_days = len(day_indices)
    pred_grids = np.zeros((n_days, PAD_H_2KM, PAD_W_2KM), dtype=np.float32)
    std_grids = np.zeros((n_days, PAD_H_2KM, PAD_W_2KM), dtype=np.float32)

    all_hid_true = []
    all_hid_pred = []
    all_hid_std = []

    for i, d_idx in enumerate(day_indices):
        y_obs = obs_matrix[d_idx, obs_mask]
        y_hid = truth_station_matrix[d_idx, hid_mask]

        # Predict at both held-out stations and all valid 2 km grid pixels in one call
        tgt_e = np.concatenate([st_e[hid_mask], valid_e])
        tgt_n = np.concatenate([st_n[hid_mask], valid_n])
        tgt_z = np.concatenate([st_elev_hidden[hid_mask], valid_z])

        if method == "ok":
            mu_all, sd_all = predict_ordinary_kriging(
                st_e[obs_mask], st_n[obs_mask], y_obs, tgt_e, tgt_n
            )
        elif method == "ked":
            mu_all, sd_all = predict_ked(
                st_e[obs_mask], st_n[obs_mask], st_elev_obs[obs_mask], y_obs, tgt_e, tgt_n, tgt_z
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        n_hid = int(hid_mask.sum())
        all_hid_true.append(y_hid)
        all_hid_pred.append(mu_all[:n_hid])
        all_hid_std.append(sd_all[:n_hid])

        pred_grids[i, valid_mask] = mu_all[n_hid:]
        std_grids[i, valid_mask] = sd_all[n_hid:]

    hid_true = np.concatenate(all_hid_true)
    hid_pred = np.concatenate(all_hid_pred)
    hid_std = np.concatenate(all_hid_std)
    ok_h = np.isfinite(hid_true) & np.isfinite(hid_pred)

    st_m = point_metrics(hid_true[ok_h], hid_pred[ok_h])
    st_crps = float(np.mean(gaussian_crps(hid_true[ok_h], hid_pred[ok_h], hid_std[ok_h])))
    st_cov90 = gaussian_coverage_90(hid_true[ok_h], hid_pred[ok_h], hid_std[ok_h])
    st_ssr = spread_skill_ratio(hid_true[ok_h], hid_pred[ok_h], hid_std[ok_h])

    gt_grids = fields[day_indices]
    grid_m = point_metrics(gt_grids[:, valid_mask], pred_grids[:, valid_mask])
    grid_crps = float(
        np.mean(
            gaussian_crps(
                gt_grids[:, valid_mask], pred_grids[:, valid_mask], std_grids[:, valid_mask]
            )
        )
    )
    grid_cov90 = gaussian_coverage_90(
        gt_grids[:, valid_mask], pred_grids[:, valid_mask], std_grids[:, valid_mask]
    )
    grad_m = spatial_gradient_metrics(gt_grids, pred_grids, valid_mask)
    psd_err = psd_log_error(gt_grids, pred_grids, valid_mask)

    summary = {
        "station_rmse": st_m["rmse"],
        "station_mae": st_m["mae"],
        "station_bias": st_m["bias"],
        "station_r2": st_m["r2"],
        "station_crps": st_crps,
        "station_cov90": st_cov90,
        "station_ssr": st_ssr,
        "grid_rmse": grid_m["rmse"],
        "grid_mae": grid_m["mae"],
        "grid_bias": grid_m["bias"],
        "grid_crps": grid_crps,
        "grid_cov90": grid_cov90,
        "grad_rmse": grad_m["grad_rmse"],
        "grad_ratio": grad_m["grad_ratio"],
        "psd_log_err": psd_err,
    }
    return summary, pred_grids, std_grids


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OK and KED Kriging baselines on 2 km Val.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--per-month-per-year", type=int, default=1)
    args = parser.parse_args()

    d = np.load(args.data_dir / "tabsd_2km.npz", allow_pickle=True)
    st_npz = np.load(args.data_dir / "stations_daily_temp.npz", allow_pickle=True)
    df_stations = pd.read_csv(args.data_dir / "stations_meta.csv")

    fields = d["fields"]
    dem_m = d["dem_m"]
    valid_mask = d["valid_mask"].astype(bool)
    dates = d["dates"]
    val_idx = d["val_idx"]

    day_indices = select_stratified_val_days(
        dates, val_idx, per_month_per_year=args.per_month_per_year
    )
    print(f"Evaluating OK & KED on {len(day_indices)} seasonally stratified Val days...")

    rr, cc = np.meshgrid(np.arange(PAD_H_2KM), np.arange(PAD_W_2KM), indexing="ij")
    grid_east_m, grid_north_m = rowcol_to_lv95(rr, cc, resolution_km=2)

    splits = build_standard_splits(df_stations)
    regimes = {
        "grid_consistent": (st_npz["grid_pseudo_2km"], st_npz["grid_pseudo_2km"], False),
        "real_station": (st_npz["real_temp"], st_npz["real_temp"], True),
    }

    rows = []
    # Save example prediction grids on random_50_s0 (grid_consistent) for plotting later
    saved_examples = {}

    for regime_name, (obs_mat, truth_mat, use_st_elev) in regimes.items():
        for split_name, obs_mask in tqdm(splits.items(), desc=f"Kriging ({regime_name})"):
            for method in ("ok", "ked"):
                metrics, p_grid, s_grid = evaluate_kriging_split(
                    method=method,
                    day_indices=day_indices,
                    fields=fields,
                    dem_m=dem_m,
                    valid_mask=valid_mask,
                    grid_east_m=grid_east_m,
                    grid_north_m=grid_north_m,
                    df_stations=df_stations,
                    obs_matrix=obs_mat,
                    truth_station_matrix=truth_mat,
                    obs_mask=obs_mask,
                    use_station_elev_for_obs=use_st_elev,
                )
                rows.append(
                    {
                        "regime": regime_name,
                        "split": split_name,
                        "method": method.upper(),
                        "n_obs": int(obs_mask.sum()),
                        "n_hid": int((~obs_mask).sum()),
                        **metrics,
                    }
                )
                if regime_name == "grid_consistent" and split_name == "random_50_s0":
                    saved_examples[f"{method}_mean"] = p_grid
                    saved_examples[f"{method}_std"] = s_grid

    df_res = pd.DataFrame(rows)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.outputs_dir / "kriging_val_2km.csv"
    df_res.to_csv(csv_path, index=False)

    np.savez(
        args.outputs_dir / "kriging_val_2km_examples.npz",
        day_indices=day_indices,
        dates=dates[day_indices],
        **saved_examples,
    )

    # Print clean grouped summary (averaging random seeds)
    df_res["split_group"] = df_res["split"].str.replace(r"_s\d+$", "", regex=True)
    summary = (
        df_res.groupby(["regime", "split_group", "method"])[
            ["station_rmse", "station_crps", "grid_rmse", "grad_ratio", "psd_log_err"]
        ]
        .mean()
        .round(3)
    )
    print("\n=== Kriging 2 km Validation Summary ===")
    print(summary.to_string())
    print(f"\nSaved full results to {csv_path}")


if __name__ == "__main__":
    main()
