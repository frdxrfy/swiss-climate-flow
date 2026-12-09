"""Benchmark 1 km daily precipitation (MeteoSwiss RhiresD) on untouched Test (2022-2024).

Compares log1p-transformed Ordinary Kriging (OK), log1p KED (elevation drift), and
zero-shot log1p OT-CFM + FlowDPS across grid-consistent and operational SwissMetNet
(rre150d0) regimes, reporting RMSE, MAE, wet-day CSI (>1 mm, >10 mm), 95th/99th
percentile extremes, CRPS, SSR, and spatial PSD. Also saves top storm case studies.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from swiss_climate_flow.baselines.kriging import predict_ked, predict_ordinary_kriging
from swiss_climate_flow.data.dataset import ClimateDataset, select_stratified_days
from swiss_climate_flow.data.operators import BilinearStationOperator
from swiss_climate_flow.data.preprocessing import bilinear_sample_2d, rowcol_to_lv95
from swiss_climate_flow.eval.metrics import (
    ensemble_coverage_90,
    ensemble_crps,
    point_metrics,
    precip_binary_metrics,
    precip_quantile_metrics,
    psd_log_error,
    spatial_gradient_metrics,
    spread_skill_ratio,
)
from swiss_climate_flow.eval.splits import build_standard_splits
from swiss_climate_flow.guidance.samplers import sample_flow_dps
from swiss_climate_flow.models.flow_matching import doy_to_sincos
from swiss_climate_flow.models.unet import TerrainConditionedUNet
from swiss_climate_flow.utils import get_device


def load_rhiresd_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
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
    return model, ckpt


def _inv_log1p(z: np.ndarray) -> np.ndarray:
    return np.expm1(np.clip(z, 0.0, 6.2)).astype(np.float32)


def run_log1p_kriging_split(
    method: str,
    ds: ClimateDataset,
    day_indices: np.ndarray,
    obs_matrix: np.ndarray,
    obs_mask: np.ndarray,
    grid_e: np.ndarray,
    grid_n: np.ndarray,
    grid_elev: np.ndarray,
) -> tuple[dict[str, float], np.ndarray]:
    """Run OK or KED in log1p space and evaluate back in physical mm/day."""
    st_e = ds.stations_meta["east_lv95"].values
    st_n = ds.stations_meta["north_lv95"].values
    st_elev = ds.stations_meta["station_elev_m"].values
    vm = ds.valid_mask
    hid_mask = ~obs_mask

    gt_grids = np.asarray(ds.fields[day_indices], dtype=np.float32)
    pred_grids = np.zeros_like(gt_grids, dtype=np.float32)
    hid_preds = np.full((len(day_indices), int(hid_mask.sum())), np.nan, dtype=np.float32)

    t0 = time.perf_counter()
    for i in range(len(day_indices)):
        y_obs_mm = obs_matrix[i, obs_mask]
        z_obs = np.where(np.isfinite(y_obs_mm), np.log1p(np.maximum(y_obs_mm, 0.0)), np.nan)

        if method == "OK":
            hz, _ = predict_ordinary_kriging(
                st_e[obs_mask], st_n[obs_mask], z_obs, st_e[hid_mask], st_n[hid_mask]
            )
            gz, _ = predict_ordinary_kriging(
                st_e[obs_mask], st_n[obs_mask], z_obs, grid_e, grid_n
            )
        else:
            hz, _ = predict_ked(
                st_e[obs_mask],
                st_n[obs_mask],
                st_elev[obs_mask],
                z_obs,
                st_e[hid_mask],
                st_n[hid_mask],
                st_elev[hid_mask],
            )
            gz, _ = predict_ked(
                st_e[obs_mask],
                st_n[obs_mask],
                st_elev[obs_mask],
                z_obs,
                grid_e,
                grid_n,
                grid_elev,
            )

        hid_preds[i] = _inv_log1p(hz)
        grid_day = np.zeros((ds.height, ds.width), dtype=np.float32)
        grid_day[vm] = _inv_log1p(gz)
        pred_grids[i] = grid_day
    dt_s = time.perf_counter() - t0

    hid_true = obs_matrix[:, hid_mask]
    st_pm = point_metrics(hid_true, hid_preds)
    st_b1 = precip_binary_metrics(hid_true, hid_preds, threshold_mm=1.0)
    st_b10 = precip_binary_metrics(hid_true, hid_preds, threshold_mm=10.0)
    st_q = precip_quantile_metrics(hid_true, hid_preds)

    gt_v = gt_grids[:, vm]
    pr_v = pred_grids[:, vm]
    gr_pm = point_metrics(gt_v, pr_v)
    gr_b1 = precip_binary_metrics(gt_v, pr_v, threshold_mm=1.0)
    gr_b10 = precip_binary_metrics(gt_v, pr_v, threshold_mm=10.0)
    gr_q = precip_quantile_metrics(gt_v, pr_v)
    grad_m = spatial_gradient_metrics(gt_grids, pred_grids, vm)
    psd_err = psd_log_error(gt_grids, pred_grids, vm)

    metrics = {
        "station_rmse": st_pm["rmse"],
        "station_mae": st_pm["mae"],
        "station_bias": st_pm["bias"],
        "station_csi_1mm": st_b1["csi"],
        "station_csi_10mm": st_b10["csi"],
        "station_f1_1mm": st_b1["f1"],
        "station_q95_true": st_q["q95_true"],
        "station_q95_pred": st_q["q95_pred"],
        "station_q99_true": st_q["q99_true"],
        "station_q99_pred": st_q["q99_pred"],
        "station_q99_rel_err": st_q["q99_rel_err"],
        "station_crps": float("nan"),
        "grid_rmse": gr_pm["rmse"],
        "grid_mae": gr_pm["mae"],
        "grid_csi_1mm": gr_b1["csi"],
        "grid_csi_10mm": gr_b10["csi"],
        "grid_q99_true": gr_q["q99_true"],
        "grid_q99_pred": gr_q["q99_pred"],
        "grid_q99_rel_err": gr_q["q99_rel_err"],
        "grid_crps": float("nan"),
        "grid_cov90": float("nan"),
        "grid_ssr": float("nan"),
        "grad_ratio": grad_m["grad_ratio"],
        "psd_log_err": psd_err,
        "runtime_s": dt_s,
    }
    return metrics, pred_grids


def run_flowdps_precip_split(
    model: torch.nn.Module,
    ds: ClimateDataset,
    day_indices: np.ndarray,
    terrain_t: torch.Tensor,
    mask_t: torch.Tensor,
    obs_matrix: np.ndarray,
    obs_mask: np.ndarray,
    device: torch.device,
    ensemble_size: int = 12,
    num_steps: int = 40,
    guidance_scale: float = 3.0,
    obs_noise_std: float = 0.05,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Run log1p OT-CFM FlowDPS and invert each ensemble member via expm1 to mm/day."""
    st_r, st_c = ds.station_rows, ds.station_cols
    vm = ds.valid_mask
    hid_mask = ~obs_mask
    gt_grids = np.asarray(ds.fields[day_indices], dtype=np.float32)

    pred_mean_grids = np.zeros_like(gt_grids, dtype=np.float32)
    pred_std_grids = np.zeros_like(gt_grids, dtype=np.float32)
    pred_s0_grids = np.zeros_like(gt_grids, dtype=np.float32)

    all_hid_true, all_hid_samples = [], []
    all_grid_crps, all_grid_cov90 = [], []

    t0 = time.perf_counter()
    for i, d_idx in enumerate(day_indices):
        y_obs_mm = obs_matrix[i, obs_mask]
        ok_obs = np.isfinite(y_obs_mm)
        y_obs_norm = torch.tensor(
            ds.to_model_space(y_obs_mm[ok_obs]), dtype=torch.float32, device=device
        )
        op = BilinearStationOperator(
            ds.height, ds.width, st_r[obs_mask][ok_obs], st_c[obs_mask][ok_obs], device=device
        )
        doy_sc = doy_to_sincos(torch.tensor([int(ds.doy[d_idx])], device=device))

        samples_norm = sample_flow_dps(
            model=model,
            op=op,
            y_obs=y_obs_norm,
            terrain=terrain_t,
            doy_sincos=doy_sc,
            valid_mask=mask_t,
            ensemble_size=ensemble_size,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            obs_noise_std=obs_noise_std,
            max_grad_norm=25.0,
            seed=2000 + i,
        )
        # Invert each ensemble sample to mm/day BEFORE averaging (preserves heavy precipitation tails!)
        samples_mm = ds.from_model_space(samples_norm[:, 0].cpu().numpy())
        samples_mm[:, ~vm] = 0.0

        mean_mm = samples_mm.mean(axis=0)
        std_mm = samples_mm.std(axis=0)
        pred_mean_grids[i] = mean_mm
        pred_std_grids[i] = std_mm
        pred_s0_grids[i] = samples_mm[0]

        hid_s = bilinear_sample_2d(samples_mm, st_r[hid_mask], st_c[hid_mask])  # (K, N_hid)
        all_hid_true.append(obs_matrix[i, hid_mask])
        all_hid_samples.append(hid_s)

        gt_v = gt_grids[i, vm]
        samp_v = samples_mm[:, vm]
        all_grid_crps.append(float(np.mean(ensemble_crps(gt_v, samp_v))))
        all_grid_cov90.append(ensemble_coverage_90(gt_v, samp_v))
    dt_s = time.perf_counter() - t0

    hid_true = np.stack(all_hid_true, axis=0)
    hid_samp = np.stack(all_hid_samples, axis=1)  # (K, T, N_hid)
    hid_mean = hid_samp.mean(axis=0)
    ok_st = np.isfinite(hid_true)

    st_pm = point_metrics(hid_true, hid_mean)
    st_b1 = precip_binary_metrics(hid_true, hid_mean, threshold_mm=1.0)
    st_b10 = precip_binary_metrics(hid_true, hid_mean, threshold_mm=10.0)
    st_q = precip_quantile_metrics(hid_true, hid_mean)
    st_crps = float(np.mean(ensemble_crps(hid_true[ok_st], hid_samp[:, ok_st])))

    gt_v = gt_grids[:, vm]
    pr_v = pred_mean_grids[:, vm]
    sd_v = pred_std_grids[:, vm]
    gr_pm = point_metrics(gt_v, pr_v)
    gr_b1 = precip_binary_metrics(gt_v, pr_v, threshold_mm=1.0)
    gr_b10 = precip_binary_metrics(gt_v, pr_v, threshold_mm=10.0)
    # Tail quantile on individual realization (sample 0) vs posterior mean
    gr_q = precip_quantile_metrics(gt_v, pred_s0_grids[:, vm])
    grad_m = spatial_gradient_metrics(gt_grids, pred_s0_grids, vm)
    psd_err = psd_log_error(gt_grids, pred_s0_grids, vm)

    metrics = {
        "station_rmse": st_pm["rmse"],
        "station_mae": st_pm["mae"],
        "station_bias": st_pm["bias"],
        "station_csi_1mm": st_b1["csi"],
        "station_csi_10mm": st_b10["csi"],
        "station_f1_1mm": st_b1["f1"],
        "station_q95_true": st_q["q95_true"],
        "station_q95_pred": st_q["q95_pred"],
        "station_q99_true": st_q["q99_true"],
        "station_q99_pred": st_q["q99_pred"],
        "station_q99_rel_err": st_q["q99_rel_err"],
        "station_crps": st_crps,
        "grid_rmse": gr_pm["rmse"],
        "grid_mae": gr_pm["mae"],
        "grid_csi_1mm": gr_b1["csi"],
        "grid_csi_10mm": gr_b10["csi"],
        "grid_q99_true": gr_q["q99_true"],
        "grid_q99_pred": gr_q["q99_pred"],
        "grid_q99_rel_err": gr_q["q99_rel_err"],
        "grid_crps": float(np.mean(all_grid_crps)),
        "grid_cov90": float(np.mean(all_grid_cov90)),
        "grid_ssr": spread_skill_ratio(gt_v, pr_v, sd_v, ensemble_size=ensemble_size),
        "grad_ratio": grad_m["grad_ratio"],
        "psd_log_err": psd_err,
        "runtime_s": dt_s,
    }
    return metrics, pred_mean_grids, pred_std_grids, pred_s0_grids


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 1 km RhiresD precipitation benchmarks.")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/rhiresd_1km_main_best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--eval-split", choices=["val", "test"], default="test")
    parser.add_argument("--per-month", type=int, default=1)
    parser.add_argument("--ensemble-size", type=int, default=12)
    parser.add_argument("--guidance-scale", type=float, default=3.0)
    args = parser.parse_args()

    device = get_device()
    ds = ClimateDataset.load(args.data_dir, resolution_km=1, target="RhiresD")
    model, _ = load_rhiresd_model(args.ckpt, device)

    split_idx = ds.split_indices(args.eval_split)
    day_indices = select_stratified_days(ds.dates, split_idx, per_month_per_year=args.per_month)
    splits = build_standard_splits(ds.stations_meta)

    vm = ds.valid_mask
    vr, vc = np.where(vm)
    grid_e, grid_n = rowcol_to_lv95(vr, vc, resolution_km=1)
    grid_elev = ds.dem_m[vm]

    terrain_t = torch.from_numpy(ds.terrain[None, ...]).to(device)
    mask_t = torch.from_numpy(vm.astype(np.float32)[None, None, ...]).to(device)

    pseudo_obs = ds.grid_pseudo_observations(day_indices)
    real_obs = ds.station_real_temp[day_indices]  # rre150d0 daily precipitation (mm)

    rows = []
    # Core benchmark splits
    gc_splits = [
        "random_20_s0",
        "random_50_s0",
        "random_50_s1",
        "random_50_s2",
        "random_80_s0",
        "regional_valais",
        "high_alt_1500m",
    ]
    real_splits = ["random_50_s0", "random_50_s1", "random_50_s2", "high_alt_1500m"]

    saved_r50_ked = None
    saved_r50_ok = None
    saved_r50_fm_mean = None
    saved_r50_fm_std = None
    saved_r50_fm_s0 = None

    for regime, obs_mat, split_list in [
        ("grid_consistent", pseudo_obs, gc_splits),
        ("real_station", real_obs, real_splits),
    ]:
        for sname in split_list:
            obs_mask = splits[sname]
            for kmethod in ("OK", "KED"):
                m, kgrids = run_log1p_kriging_split(
                    kmethod, ds, day_indices, obs_mat, obs_mask, grid_e, grid_n, grid_elev
                )
                rows.append({"regime": regime, "split": sname, "method": f"{kmethod}_LOG1P", **m})
                print(
                    f"[RhiresD | {regime:15s} | {sname:15s} | {kmethod}_LOG1P] "
                    f"st_RMSE={m['station_rmse']:.2f}mm | CSI1={m['station_csi_1mm']:.3f} | "
                    f"CSI10={m['station_csi_10mm']:.3f} | q99_err={m['grid_q99_rel_err']:+.2f}",
                    flush=True,
                )
                if regime == "grid_consistent" and sname == "random_50_s0":
                    if kmethod == "KED":
                        saved_r50_ked = kgrids
                    else:
                        saved_r50_ok = kgrids

            m_fm, fm_mean, fm_std, fm_s0 = run_flowdps_precip_split(
                model,
                ds,
                day_indices,
                terrain_t,
                mask_t,
                obs_mat,
                obs_mask,
                device,
                ensemble_size=args.ensemble_size,
                guidance_scale=args.guidance_scale,
            )
            rows.append({"regime": regime, "split": sname, "method": "FM_FLOW_DPS", **m_fm})
            print(
                f"[RhiresD | {regime:15s} | {sname:15s} | FM_FLOW_DPS] "
                f"st_RMSE={m_fm['station_rmse']:.2f}mm | CSI1={m_fm['station_csi_1mm']:.3f} | "
                f"CSI10={m_fm['station_csi_10mm']:.3f} | q99_err={m_fm['grid_q99_rel_err']:+.2f} | "
                f"SSR={m_fm['grid_ssr']:.2f}",
                flush=True,
            )
            if regime == "grid_consistent" and sname == "random_50_s0":
                saved_r50_fm_mean = fm_mean
                saved_r50_fm_std = fm_std
                saved_r50_fm_s0 = fm_s0

    out_csv = args.outputs_dir / f"rhiresd_1km_{args.eval_split}.csv"
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved RhiresD benchmark to {out_csv}")

    # Also find the top 3 wettest Alpine storm days in the entire 2022-2024 Test era for case-study plots!
    mean_daily_rain = np.array(
        [float(np.asarray(ds.fields[d], dtype=np.float32)[vm].mean()) for d in split_idx]
    )
    top_local = np.argsort(mean_daily_rain)[-3:][::-1]
    storm_indices = split_idx[top_local]
    storm_obs = ds.grid_pseudo_observations(storm_indices)
    obs_mask_50 = splits["random_50_s0"]
    print(f"Running storm case studies on top-3 Test days: {ds.dates[storm_indices]}")
    _, storm_ok = run_log1p_kriging_split(
        "OK", ds, storm_indices, storm_obs, obs_mask_50, grid_e, grid_n, grid_elev
    )
    _, storm_ked = run_log1p_kriging_split(
        "KED", ds, storm_indices, storm_obs, obs_mask_50, grid_e, grid_n, grid_elev
    )
    _, storm_fm_mean, storm_fm_std, storm_fm_s0 = run_flowdps_precip_split(
        model,
        ds,
        storm_indices,
        terrain_t,
        mask_t,
        storm_obs,
        obs_mask_50,
        device,
        ensemble_size=args.ensemble_size,
        guidance_scale=args.guidance_scale,
    )

    np.savez_compressed(
        args.outputs_dir / f"rhiresd_1km_{args.eval_split}_examples.npz",
        day_indices=day_indices,
        dates=ds.dates[day_indices],
        ok_mean=saved_r50_ok,
        ked_mean=saved_r50_ked,
        flow_dps_mean=saved_r50_fm_mean,
        flow_dps_std=saved_r50_fm_std,
        flow_dps_sample0=saved_r50_fm_s0,
        storm_day_indices=storm_indices,
        storm_dates=ds.dates[storm_indices],
        storm_gt=np.asarray(ds.fields[storm_indices], dtype=np.float32),
        storm_ok=storm_ok,
        storm_ked=storm_ked,
        storm_fm_mean=storm_fm_mean,
        storm_fm_std=storm_fm_std,
        storm_fm_s0=storm_fm_s0,
    )
    print("Saved RhiresD stratified & storm case-study examples.")


if __name__ == "__main__":
    main()
