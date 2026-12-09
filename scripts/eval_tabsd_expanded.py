"""Expanded 144-day untouched 1 km TabsD test benchmark with paired bootstrap 95% CIs.

Evaluates OK, KED, Supervised Conditional U-Net, and Zero-Shot FM-FlowDPS on 144 seasonally
stratified days across 2022-2024 (4 days/month x 12 months x 3 years) across:
  - Grid-Consistent: random_50_s0, regional_valais, high_alt_1500m
  - Real SwissMetNet Stations: random_50_s0, high_alt_1500m (with Elev-Adj for neural models)
Outputs per-day RMSEs, summary table, seasonal breakdown (DJF/MAM/JJA/SON), and paired
bootstrap 95% confidence intervals vs. KED and vs. Conditional U-Net.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from swiss_climate_flow.baselines.cond_unet import build_cond_unet, predict_cond_unet_days
from swiss_climate_flow.baselines.kriging import predict_ked, predict_ordinary_kriging
from swiss_climate_flow.data.dataset import ClimateDataset, select_stratified_days
from swiss_climate_flow.data.operators import BilinearStationOperator, estimate_daily_lapse_rate
from swiss_climate_flow.data.preprocessing import bilinear_sample_2d, rowcol_to_lv95
from swiss_climate_flow.eval.metrics import paired_bootstrap_ci, point_metrics
from swiss_climate_flow.eval.splits import build_standard_splits
from swiss_climate_flow.guidance.samplers import sample_flow_dps
from swiss_climate_flow.models.flow_matching import doy_to_sincos
from swiss_climate_flow.models.unet import TerrainConditionedUNet
from swiss_climate_flow.utils import get_device


def _season_from_month(m: int) -> str:
    if m in (12, 1, 2):
        return "DJF"
    if m in (3, 4, 5):
        return "MAM"
    if m in (6, 7, 8):
        return "JJA"
    return "SON"


def load_fm_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    mcfg = cfg["model"]
    model = TerrainConditionedUNet(
        in_channels=1,
        terrain_channels=len(cfg["data"]["terrain_features"]),
        out_channels=1,
        base_channels=int(mcfg["base_channels"]),
        channel_mults=tuple(int(x) for x in mcfg["channel_mults"]),
        num_res_blocks=int(mcfg["num_res_blocks"]),
        patch_size=int(mcfg.get("patch_size", 1)),
        use_calendar_conditioning=bool(mcfg.get("use_calendar_conditioning", True)),
        time_conditioned_refine=bool(mcfg.get("time_conditioned_refine", False)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["ema_state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 144-day expanded 1 km TabsD test benchmark.")
    parser.add_argument("--fm-ckpt", type=Path, default=Path("checkpoints/tabsd_1km_main_best.pt"))
    parser.add_argument(
        "--cond-ckpt", type=Path, default=Path("checkpoints/cond_unet_tabsd_1km_best.pt")
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--per-month", type=int, default=4)
    parser.add_argument("--ensemble-size", type=int, default=8)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    parser.add_argument(
        "--guidance-config",
        type=Path,
        default=None,
        help="JSON from sweep_guidance.py with per-regime guidance_scale / obs_noise_std. "
        "Without it every regime uses --guidance-scale and obs_noise_std = 0.03.",
    )
    parser.add_argument("--tag", type=str, default=None, help="Suffix for the output files.")
    args = parser.parse_args()

    guidance = {
        "grid_consistent": (args.guidance_scale, 0.03),
        "real_station": (args.guidance_scale, 0.03),
    }
    if args.guidance_config is not None:
        gcfg = json.loads(args.guidance_config.read_text(encoding="utf-8"))
        guidance = {
            "grid_consistent": (
                float(gcfg["grid_consistent"]["guidance_scale"]),
                float(gcfg["grid_consistent"]["obs_noise_std"]),
            ),
            "real_station": (
                float(gcfg["real_station_elev"]["guidance_scale"]),
                float(gcfg["real_station_elev"]["obs_noise_std"]),
            ),
        }
    print(f"FlowDPS guidance (scale, obs noise) per regime: {guidance}")
    suffix = f"_{args.tag}" if args.tag else ""

    device = get_device()
    ds = ClimateDataset.load(args.data_dir, resolution_km=1, target="TabsD")
    day_indices = select_stratified_days(ds.dates, ds.test_idx, per_month_per_year=args.per_month)
    dates_sel = ds.dates[day_indices]
    months_sel = pd.to_datetime(dates_sel).month
    seasons_sel = [_season_from_month(int(m)) for m in months_sel]
    print(f"Expanded 1 km TabsD Test: {len(day_indices)} stratified days ({dates_sel[0]} .. {dates_sel[-1]}) on {device}")

    fm_model = load_fm_model(args.fm_ckpt, device)
    cond_model = build_cond_unet(terrain_channels=ds.terrain.shape[0]).to(device)
    cond_ckpt = torch.load(args.cond_ckpt, map_location=device, weights_only=False)
    cond_model.load_state_dict(cond_ckpt["ema_state_dict"])
    cond_model.eval()

    vm = ds.valid_mask
    vr, vc = np.where(vm)
    grid_e, grid_n = rowcol_to_lv95(vr, vc, resolution_km=1)
    grid_elev = ds.dem_m[vm]
    st_r, st_c = ds.station_rows, ds.station_cols
    st_e = ds.stations_meta["east_lv95"].values
    st_n = ds.stations_meta["north_lv95"].values
    st_elev = ds.stations_meta["station_elev_m"].values
    elev_diff_km = ds.station_elev_diff_m / 1000.0

    terrain_t = torch.from_numpy(ds.terrain[None, ...]).to(device)
    mask_t = torch.from_numpy(vm.astype(np.float32)[None, None, ...]).to(device)
    gt_grids = np.asarray(ds.fields[day_indices], dtype=np.float32)
    pseudo_obs = ds.grid_pseudo_observations(day_indices)
    real_obs = ds.station_real_temp[day_indices]
    splits = build_standard_splits(ds.stations_meta)

    eval_specs = [
        ("grid_consistent", "random_50_s0", pseudo_obs, False),
        ("grid_consistent", "regional_valais", pseudo_obs, False),
        ("grid_consistent", "high_alt_1500m", pseudo_obs, False),
        ("real_station", "random_50_s0", real_obs, True),
        ("real_station", "high_alt_1500m", real_obs, True),
    ]

    per_day_rows = []
    t_all = time.perf_counter()

    for regime, sname, obs_mat, use_elev in eval_specs:
        obs_mask = splits[sname]
        hid_mask = ~obs_mask
        # KED drift elevation must match the observations: grid pseudo-observations carry the
        # grid-cell elevation, real stations their own altitude (same rule as run_kriging.py).
        ked_z = st_elev if regime == "real_station" else ds.station_grid_elev_m
        print(f"\n=== {regime} | {sname} (144 days) ===", flush=True)

        # 1. Conditional U-Net (batched — finishes 144 days in ~3 seconds!)
        cond_m, _ = predict_cond_unet_days(
            cond_model, ds, day_indices, terrain_t, obs_mat, obs_mask, device, elev_adjust=use_elev
        )
        cond_hid = bilinear_sample_2d(cond_m, st_r[hid_mask], st_c[hid_mask])

        # 2. Per-day loop for OK, KED, Cond-UNet scoring, and FM-FlowDPS
        for i, d_idx in enumerate(tqdm(day_indices, desc=f"{regime[:4]}:{sname}")):
            y_obs_raw = obs_mat[i, obs_mask]
            y_hid_true = obs_mat[i, hid_mask]
            ok_obs = np.isfinite(y_obs_raw)
            gt_day = gt_grids[i, vm]

            lapse = 0.0
            if use_elev:
                lapse = estimate_daily_lapse_rate(
                    st_e[obs_mask], st_n[obs_mask], st_elev[obs_mask], y_obs_raw
                )
                y_obs_grid = y_obs_raw[ok_obs] - lapse * elev_diff_km[obs_mask][ok_obs]
                cond_hid_day = cond_hid[i] + lapse * elev_diff_km[hid_mask]
            else:
                y_obs_grid = y_obs_raw[ok_obs]
                cond_hid_day = cond_hid[i]

            # OK & KED
            ok_h, _ = predict_ordinary_kriging(
                st_e[obs_mask], st_n[obs_mask], y_obs_raw, st_e[hid_mask], st_n[hid_mask]
            )
            ok_g, _ = predict_ordinary_kriging(
                st_e[obs_mask], st_n[obs_mask], y_obs_raw, grid_e, grid_n
            )
            ked_h, _ = predict_ked(
                st_e[obs_mask], st_n[obs_mask], ked_z[obs_mask], y_obs_raw,
                st_e[hid_mask], st_n[hid_mask], ked_z[hid_mask],
            )
            ked_g, _ = predict_ked(
                st_e[obs_mask], st_n[obs_mask], ked_z[obs_mask], y_obs_raw,
                grid_e, grid_n, grid_elev,
            )

            # FM-FlowDPS
            op = BilinearStationOperator(
                ds.height, ds.width, st_r[obs_mask][ok_obs], st_c[obs_mask][ok_obs], device=device
            )
            y_obs_norm = torch.tensor(
                (y_obs_grid - ds.temp_mean) / ds.temp_std, dtype=torch.float32, device=device
            )
            doy_sc = doy_to_sincos(torch.tensor([int(ds.doy[d_idx])], device=device))
            samp = sample_flow_dps(
                model=fm_model,
                op=op,
                y_obs=y_obs_norm,
                terrain=terrain_t,
                doy_sincos=doy_sc,
                valid_mask=mask_t,
                ensemble_size=args.ensemble_size,
                num_steps=40,
                guidance_scale=guidance[regime][0],
                obs_noise_std=guidance[regime][1],
                max_grad_norm=25.0,
                seed=3000 + i,
            )
            fm_mean = samp[:, 0].mean(dim=0).cpu().numpy() * ds.temp_std + ds.temp_mean
            fm_h = bilinear_sample_2d(fm_mean, st_r[hid_mask], st_c[hid_mask])
            if use_elev:
                fm_h = fm_h + lapse * elev_diff_km[hid_mask]

            base_rec = {
                "date": str(dates_sel[i]),
                "season": seasons_sel[i],
                "regime": regime,
                "split": sname,
            }
            for mname, hp, gp in [
                ("OK", ok_h, ok_g),
                ("KED", ked_h, ked_g),
                ("COND_UNET_ELEV" if use_elev else "COND_UNET", cond_hid_day, cond_m[i, vm]),
                ("FM_FLOW_DPS_ELEV" if use_elev else "FM_FLOW_DPS", fm_h, fm_mean[vm]),
            ]:
                st_r_m = point_metrics(y_hid_true, hp)
                gr_r_m = point_metrics(gt_day, gp)
                per_day_rows.append(
                    {
                        **base_rec,
                        "method": mname,
                        "station_rmse": st_r_m["rmse"],
                        "station_mae": st_r_m["mae"],
                        "grid_rmse": gr_r_m["rmse"],
                    }
                )

    df_day = pd.DataFrame(per_day_rows)
    out_day = args.outputs_dir / f"tabsd_1km_test_144d{suffix}_per_day.csv"
    df_day.to_csv(out_day, index=False)

    # Aggregate summary + paired bootstrap 95% CIs (FM vs KED, FM vs Cond-UNet)
    summary_rows = []
    boot_report = {}
    for (regime, sname), grp in df_day.groupby(["regime", "split"], sort=False):
        key = f"{regime}__{sname}"
        boot_report[key] = {}
        piv_st = grp.pivot(index="date", columns="method", values="station_rmse")
        piv_gr = grp.pivot(index="date", columns="method", values="grid_rmse")
        fm_col = "FM_FLOW_DPS_ELEV" if "FM_FLOW_DPS_ELEV" in piv_st.columns else "FM_FLOW_DPS"
        cu_col = "COND_UNET_ELEV" if "COND_UNET_ELEV" in piv_st.columns else "COND_UNET"

        for m in piv_st.columns:
            st_ci = paired_bootstrap_ci(piv_st[m].values)
            gr_ci = paired_bootstrap_ci(piv_gr[m].values)
            summary_rows.append(
                {
                    "regime": regime,
                    "split": sname,
                    "method": m,
                    "station_rmse_mean": st_ci["mean"],
                    "station_rmse_ci_lo": st_ci["ci_lo"],
                    "station_rmse_ci_hi": st_ci["ci_hi"],
                    "grid_rmse_mean": gr_ci["mean"],
                    "grid_rmse_ci_lo": gr_ci["ci_lo"],
                    "grid_rmse_ci_hi": gr_ci["ci_hi"],
                }
            )
        boot_report[key]["fm_minus_ked_station_rmse"] = paired_bootstrap_ci(
            piv_st[fm_col].values, piv_st["KED"].values
        )
        boot_report[key]["fm_minus_cond_unet_station_rmse"] = paired_bootstrap_ci(
            piv_st[fm_col].values, piv_st[cu_col].values
        )
        boot_report[key]["fm_minus_ked_grid_rmse"] = paired_bootstrap_ci(
            piv_gr[fm_col].values, piv_gr["KED"].values
        )
        boot_report[key]["fm_minus_cond_unet_grid_rmse"] = paired_bootstrap_ci(
            piv_gr[fm_col].values, piv_gr[cu_col].values
        )

        # Seasonal breakdown for random_50_s0
        if sname == "random_50_s0":
            boot_report[key]["by_season_station_rmse"] = {}
            for season, sgrp in grp.groupby("season"):
                spiv = sgrp.pivot(index="date", columns="method", values="station_rmse")
                boot_report[key]["by_season_station_rmse"][season] = {
                    "KED": float(spiv["KED"].mean()),
                    cu_col: float(spiv[cu_col].mean()),
                    fm_col: float(spiv[fm_col].mean()),
                    "fm_minus_ked_ci": paired_bootstrap_ci(spiv[fm_col].values, spiv["KED"].values),
                }

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(args.outputs_dir / f"tabsd_1km_test_144d{suffix}_summary.csv", index=False)
    (args.outputs_dir / f"tabsd_1km_test_144d{suffix}_bootstrap.json").write_text(
        json.dumps(boot_report, indent=2), encoding="utf-8"
    )
    print(f"\nExpanded 144-day benchmark finished in {(time.perf_counter() - t_all) / 60:.1f} min!")
    print(df_sum.to_string(index=False))


if __name__ == "__main__":
    main()
