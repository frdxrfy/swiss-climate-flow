"""Evaluate Ordinary Kriging (OK) and Kriging with External Drift (KED) at 1 km or 2 km."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from swiss_climate_flow.baselines.kriging import predict_ked, predict_ordinary_kriging
from swiss_climate_flow.baselines.terrain_covariates import (
    KedCovariateSpec,
    TerrainCovariateBuilder,
)
from swiss_climate_flow.data.dataset import ClimateDataset, select_stratified_days
from swiss_climate_flow.data.preprocessing import rowcol_to_lv95
from swiss_climate_flow.eval.metrics import (
    gaussian_coverage_90,
    gaussian_crps,
    point_metrics,
    psd_log_error,
    spatial_gradient_metrics,
    spread_skill_ratio,
)
from swiss_climate_flow.eval.splits import build_standard_splits


def evaluate_kriging_split(
    method: str,
    ds: ClimateDataset,
    day_indices: np.ndarray,
    grid_east_m: np.ndarray,
    grid_north_m: np.ndarray,
    obs_matrix: np.ndarray,
    obs_mask: np.ndarray,
    use_station_elev: bool,
    covariates: TerrainCovariateBuilder | None = None,
    ridge_alpha: float = 1e-3,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Run OK, KED, or KED_TERRAIN across selected days; compute station & full-grid metrics.

    KED_TERRAIN adds the covariates of `covariates` (slope, aspect, TPI) to the KED drift.
    The elevation used at stations is the station altitude for real stations and the grid
    elevation at the station for grid-consistent pseudo-observations.
    """
    st_e = ds.stations_meta["east_lv95"].values
    st_n = ds.stations_meta["north_lv95"].values
    st_elev = (
        ds.stations_meta["station_elev_m"].values if use_station_elev else ds.station_grid_elev_m
    )

    vm = ds.valid_mask
    hid_mask = ~obs_mask
    n_hid = int(hid_mask.sum())
    valid_e, valid_n, valid_z = grid_east_m[vm], grid_north_m[vm], ds.dem_m[vm]

    obs_extra = tgt_extra = None
    if method == "ked_terrain":
        if covariates is None:
            raise ValueError("method 'ked_terrain' needs a TerrainCovariateBuilder")
        st_r, st_c = ds.station_rows, ds.station_cols
        vr, vc = np.nonzero(vm)
        obs_extra = covariates(st_r[obs_mask], st_c[obs_mask], st_elev[obs_mask])
        tgt_extra = np.concatenate(
            [
                covariates(st_r[hid_mask], st_c[hid_mask], st_elev[hid_mask]),
                covariates(vr, vc, valid_z),
            ]
        )

    n_days = len(day_indices)
    gt_grids = np.asarray(ds.fields[day_indices], dtype=np.float32)
    pred_grids = np.zeros_like(gt_grids, dtype=np.float32)
    std_grids = np.zeros_like(gt_grids, dtype=np.float32)

    all_hid_true, all_hid_pred, all_hid_std = [], [], []
    per_day_rmse = []

    for i in range(n_days):
        y_obs = obs_matrix[i, obs_mask]
        y_hid = obs_matrix[i, hid_mask]

        tgt_e = np.concatenate([st_e[hid_mask], valid_e])
        tgt_n = np.concatenate([st_n[hid_mask], valid_n])
        tgt_z = np.concatenate([st_elev[hid_mask], valid_z])

        if method == "ok":
            mu_all, sd_all = predict_ordinary_kriging(
                st_e[obs_mask], st_n[obs_mask], y_obs, tgt_e, tgt_n
            )
        elif method == "ked":
            mu_all, sd_all = predict_ked(
                st_e[obs_mask], st_n[obs_mask], st_elev[obs_mask], y_obs, tgt_e, tgt_n, tgt_z
            )
        elif method == "ked_terrain":
            mu_all, sd_all = predict_ked(
                st_e[obs_mask],
                st_n[obs_mask],
                st_elev[obs_mask],
                y_obs,
                tgt_e,
                tgt_n,
                tgt_z,
                ridge_alpha=ridge_alpha,
                obs_extra=obs_extra,
                target_extra=tgt_extra,
            )
        else:
            raise ValueError(f"Unknown method: {method}")

        hp = mu_all[:n_hid]
        hs = sd_all[:n_hid]
        all_hid_true.append(y_hid)
        all_hid_pred.append(hp)
        all_hid_std.append(hs)
        per_day_rmse.append(point_metrics(y_hid, hp)["rmse"])

        pred_grids[i, vm] = mu_all[n_hid:]
        std_grids[i, vm] = sd_all[n_hid:]

    hid_true = np.concatenate(all_hid_true)
    hid_pred = np.concatenate(all_hid_pred)
    hid_std = np.concatenate(all_hid_std)
    ok_h = np.isfinite(hid_true) & np.isfinite(hid_pred)

    st_m = point_metrics(hid_true[ok_h], hid_pred[ok_h])
    grid_m = point_metrics(gt_grids[:, vm], pred_grids[:, vm])
    grad_m = spatial_gradient_metrics(gt_grids, pred_grids, vm)

    # Seasonal slices (DJF winter vs JJA summer)
    months = pd.to_datetime(ds.dates[day_indices]).month
    djf_rmse = float(np.nanmean(np.array(per_day_rmse)[np.isin(months, [12, 1, 2])]))
    jja_rmse = float(np.nanmean(np.array(per_day_rmse)[np.isin(months, [6, 7, 8])]))

    summary = {
        "station_rmse": st_m["rmse"],
        "station_mae": st_m["mae"],
        "station_bias": st_m["bias"],
        "station_r2": st_m["r2"],
        "station_crps": float(
            np.mean(gaussian_crps(hid_true[ok_h], hid_pred[ok_h], hid_std[ok_h]))
        ),
        "station_cov90": gaussian_coverage_90(hid_true[ok_h], hid_pred[ok_h], hid_std[ok_h]),
        "station_ssr": spread_skill_ratio(hid_true[ok_h], hid_pred[ok_h], hid_std[ok_h]),
        "djf_station_rmse": djf_rmse,
        "jja_station_rmse": jja_rmse,
        "grid_rmse": grid_m["rmse"],
        "grid_mae": grid_m["mae"],
        "grid_bias": grid_m["bias"],
        "grid_crps": float(
            np.mean(gaussian_crps(gt_grids[:, vm], pred_grids[:, vm], std_grids[:, vm]))
        ),
        "grid_cov90": gaussian_coverage_90(gt_grids[:, vm], pred_grids[:, vm], std_grids[:, vm]),
        "grad_rmse": grad_m["grad_rmse"],
        "grad_ratio": grad_m["grad_ratio"],
        "psd_log_err": psd_log_error(gt_grids, pred_grids, vm),
    }
    return summary, pred_grids, std_grids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run OK and KED Kriging baselines at 1 km or 2 km."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--resolution", type=int, choices=[1, 2], default=2)
    parser.add_argument("--eval-split", choices=["val", "test"], default="val")
    parser.add_argument("--per-month-per-year", type=int, default=1)
    parser.add_argument("--splits", nargs="*", default=None, help="Optional subset of split names.")
    parser.add_argument(
        "--methods", nargs="+", choices=["ok", "ked", "ked_terrain"], default=["ok", "ked"]
    )
    parser.add_argument(
        "--ked-terrain-config",
        type=Path,
        default=None,
        help="JSON with slope_aspect / tpi_radii_km / ridge_alpha (select_ked_covariates.py).",
    )
    parser.add_argument("--tag", type=str, default=None, help="Suffix for the output files.")
    args = parser.parse_args()

    ds = ClimateDataset.load(args.data_dir, resolution_km=args.resolution)
    day_indices = select_stratified_days(
        ds.dates, ds.split_indices(args.eval_split), per_month_per_year=args.per_month_per_year
    )
    method_names = ", ".join(m.upper() for m in args.methods)
    print(
        f"Evaluating {method_names} at {args.resolution} km on {len(day_indices)} stratified "
        f"{args.eval_split} days ({ds.dates[day_indices[0]]}..{ds.dates[day_indices[-1]]})..."
    )

    covariates, ked_spec = None, KedCovariateSpec()
    if "ked_terrain" in args.methods:
        if args.ked_terrain_config is None:
            parser.error("--ked-terrain-config is required with --methods ked_terrain")
        cfg = json.loads(args.ked_terrain_config.read_text(encoding="utf-8"))
        ked_spec = KedCovariateSpec.from_dict(cfg.get("selected", cfg))
        covariates = TerrainCovariateBuilder(
            ds.terrain, ds.terrain_names, ds.dem_m, ds.valid_mask, ked_spec, args.resolution
        )
        print(f"KED_TERRAIN covariates: {ked_spec.name} -> {covariates.names}")

    rr, cc = np.meshgrid(np.arange(ds.height), np.arange(ds.width), indexing="ij")
    grid_east_m, grid_north_m = rowcol_to_lv95(rr, cc, resolution_km=args.resolution)

    all_splits = build_standard_splits(ds.stations_meta)
    if args.splits:
        splits = {k: all_splits[k] for k in args.splits}
    else:
        splits = all_splits

    grid_pseudo = ds.grid_pseudo_observations(day_indices)
    real_obs = ds.station_real_temp[day_indices]
    regimes = {
        "grid_consistent": (grid_pseudo, False),
        "real_station": (real_obs, True),
    }

    rows = []
    saved_examples = {}

    for regime_name, (obs_mat, use_st_elev) in regimes.items():
        for split_name, obs_mask in tqdm(
            splits.items(), desc=f"Kriging {args.resolution}km ({regime_name})"
        ):
            for method in args.methods:
                metrics, p_grid, s_grid = evaluate_kriging_split(
                    method=method,
                    ds=ds,
                    day_indices=day_indices,
                    grid_east_m=grid_east_m,
                    grid_north_m=grid_north_m,
                    obs_matrix=obs_mat,
                    obs_mask=obs_mask,
                    use_station_elev=use_st_elev,
                    covariates=covariates,
                    ridge_alpha=ked_spec.ridge_alpha,
                )
                rows.append(
                    {
                        "resolution_km": args.resolution,
                        "eval_split": args.eval_split,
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
    stem = f"kriging_{args.eval_split}_{args.resolution}km"
    if args.tag:
        stem = f"{stem}_{args.tag}"
    csv_path = args.outputs_dir / f"{stem}.csv"
    df_res.to_csv(csv_path, index=False)

    if saved_examples:
        np.savez_compressed(
            args.outputs_dir / f"{stem}_examples.npz",
            day_indices=day_indices,
            dates=ds.dates[day_indices],
            **saved_examples,
        )

    df_res["split_group"] = df_res["split"].str.replace(r"_s\d+$", "", regex=True)
    summary = (
        df_res.groupby(["regime", "split_group", "method"])[
            [
                "station_rmse",
                "station_crps",
                "grid_rmse",
                "djf_station_rmse",
                "jja_station_rmse",
                "psd_log_err",
            ]
        ]
        .mean()
        .round(3)
    )
    print(f"\n=== Kriging {args.resolution} km ({args.eval_split}) Summary ===")
    print(summary.to_string())
    print(f"Saved -> {csv_path}")


if __name__ == "__main__":
    main()
