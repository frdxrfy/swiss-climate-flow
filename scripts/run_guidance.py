"""Benchmark Flow Matching guidance (FlowDPS, FlowDPS Elev-Adj, PnP-Flow) at 1 km or 2 km."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from swiss_climate_flow.data.dataset import (
    ClimateDataset,
    select_stratified_days,
    select_terrain_channels,
)
from swiss_climate_flow.data.operators import BilinearStationOperator, estimate_daily_lapse_rate
from swiss_climate_flow.data.preprocessing import bilinear_sample_2d
from swiss_climate_flow.eval.metrics import (
    ensemble_coverage_90,
    ensemble_crps,
    point_metrics,
    psd_log_error,
    spatial_gradient_metrics,
    spread_skill_ratio,
)
from swiss_climate_flow.eval.splits import build_standard_splits
from swiss_climate_flow.guidance.samplers import sample_flow_dps, sample_pnp_flow
from swiss_climate_flow.models.flow_matching import doy_to_sincos
from swiss_climate_flow.models.unet import TerrainConditionedUNet
from swiss_climate_flow.utils import get_device


def load_trained_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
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


def evaluate_fm_guidance_split(
    method: str,
    model: torch.nn.Module,
    ds: ClimateDataset,
    day_indices: np.ndarray,
    terrain_t: torch.Tensor,
    mask_t: torch.Tensor,
    obs_matrix: np.ndarray,
    obs_mask: np.ndarray,
    device: torch.device,
    use_calendar: bool,
    ensemble_size: int = 16,
    params: dict | None = None,
    elev_adjust: bool = False,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run FlowDPS or PnP-Flow across selected days with optional daily lapse elevation adjustment."""
    params = params or {}
    st_r, st_c = ds.station_rows, ds.station_cols
    st_e = ds.stations_meta["east_lv95"].values
    st_n = ds.stations_meta["north_lv95"].values
    st_elev = ds.stations_meta["station_elev_m"].values
    elev_diff_km = ds.station_elev_diff_m / 1000.0

    vm = ds.valid_mask
    hid_mask = ~obs_mask
    gt_grids = np.asarray(ds.fields[day_indices], dtype=np.float32)

    pred_mean_grids = np.zeros_like(gt_grids, dtype=np.float32)
    pred_std_grids = np.zeros_like(gt_grids, dtype=np.float32)
    pred_sample0_grids = np.zeros_like(gt_grids, dtype=np.float32)

    all_hid_true, all_hid_samples = [], []
    all_grid_crps, all_grid_cov90 = [], []
    per_day_rmse = []

    for i, d_idx in enumerate(day_indices):
        y_obs_raw = obs_matrix[i, obs_mask]
        ok_obs = np.isfinite(y_obs_raw)

        # Optional physics-based sub-grid elevation adjustment (uses ONLY observed stations)
        lapse = 0.0
        if elev_adjust:
            lapse = estimate_daily_lapse_rate(
                st_e[obs_mask], st_n[obs_mask], st_elev[obs_mask], y_obs_raw
            )
            y_obs_grid = y_obs_raw[ok_obs] - lapse * elev_diff_km[obs_mask][ok_obs]
        else:
            y_obs_grid = y_obs_raw[ok_obs]

        op = BilinearStationOperator(
            ds.height, ds.width, st_r[obs_mask][ok_obs], st_c[obs_mask][ok_obs], device=device
        )
        y_obs_norm = torch.tensor(
            (y_obs_grid - ds.temp_mean) / ds.temp_std, dtype=torch.float32, device=device
        )
        doy_sc = (
            doy_to_sincos(torch.tensor([int(ds.doy[d_idx])], device=device))
            if use_calendar
            else None
        )

        if method == "flow_dps":
            samples_norm = sample_flow_dps(
                model=model,
                op=op,
                y_obs=y_obs_norm,
                terrain=terrain_t,
                doy_sincos=doy_sc,
                valid_mask=mask_t,
                ensemble_size=ensemble_size,
                num_steps=int(params.get("num_steps", 40)),
                guidance_scale=float(params.get("guidance_scale", 3.0)),
                obs_noise_std=float(params.get("obs_noise_std", 0.03)),
                max_grad_norm=float(params.get("max_grad_norm", 25.0)),
                seed=1000 + i,
            )
        elif method == "pnp_flow":
            samples_norm = sample_pnp_flow(
                model=model,
                op=op,
                y_obs=y_obs_norm,
                terrain=terrain_t,
                doy_sincos=doy_sc,
                valid_mask=mask_t,
                ensemble_size=ensemble_size,
                num_steps=int(params.get("num_steps", 80)),
                prox_reg=float(params.get("prox_reg", 0.01)),
                step_power=float(params.get("step_power", 0.5)),
                seed=1000 + i,
            )
        else:
            raise ValueError(f"Unknown guidance method: {method}")

        samples_c = samples_norm.cpu().numpy()[:, 0] * ds.temp_std + ds.temp_mean
        pred_mean_grids[i] = samples_c.mean(axis=0)
        pred_std_grids[i] = samples_c.std(axis=0)
        pred_sample0_grids[i] = samples_c[0]

        hid_samples = bilinear_sample_2d(samples_c, st_r[hid_mask], st_c[hid_mask])
        if elev_adjust:
            hid_samples = hid_samples + (lapse * elev_diff_km[hid_mask])[None, :]

        y_hid = obs_matrix[i, hid_mask]
        ok_h = np.isfinite(y_hid)
        all_hid_true.append(y_hid[ok_h])
        all_hid_samples.append(hid_samples[:, ok_h])
        per_day_rmse.append(point_metrics(y_hid[ok_h], hid_samples[:, ok_h].mean(axis=0))["rmse"])

        gt_day = gt_grids[i, vm]
        s_day = samples_c[:, vm]
        all_grid_crps.append(float(np.mean(ensemble_crps(gt_day, s_day))))
        all_grid_cov90.append(ensemble_coverage_90(gt_day, s_day))

    hid_true = np.concatenate(all_hid_true, axis=0)
    hid_samples_all = np.concatenate(all_hid_samples, axis=1)
    k_ens = hid_samples_all.shape[0]
    hid_mean = hid_samples_all.mean(axis=0)
    hid_std = hid_samples_all.std(axis=0)

    st_m = point_metrics(hid_true, hid_mean)
    grid_m = point_metrics(gt_grids[:, vm], pred_mean_grids[:, vm])
    grad_m_sample = spatial_gradient_metrics(gt_grids, pred_sample0_grids, vm)
    grad_m_mean = spatial_gradient_metrics(gt_grids, pred_mean_grids, vm)

    months = pd.to_datetime(ds.dates[day_indices]).month
    djf_rmse = float(np.nanmean(np.array(per_day_rmse)[np.isin(months, [12, 1, 2])]))
    jja_rmse = float(np.nanmean(np.array(per_day_rmse)[np.isin(months, [6, 7, 8])]))

    summary = {
        "station_rmse": st_m["rmse"],
        "station_mae": st_m["mae"],
        "station_bias": st_m["bias"],
        "station_r2": st_m["r2"],
        "station_crps": float(np.mean(ensemble_crps(hid_true, hid_samples_all))),
        "station_cov90": ensemble_coverage_90(hid_true, hid_samples_all),
        "station_ssr": spread_skill_ratio(hid_true, hid_mean, hid_std, ensemble_size=k_ens),
        "djf_station_rmse": djf_rmse,
        "jja_station_rmse": jja_rmse,
        "grid_rmse": grid_m["rmse"],
        "grid_mae": grid_m["mae"],
        "grid_bias": grid_m["bias"],
        "grid_crps": float(np.mean(all_grid_crps)),
        "grid_cov90": float(np.mean(all_grid_cov90)),
        "grad_rmse": grad_m_sample["grad_rmse"],
        "grad_ratio": grad_m_sample["grad_ratio"],
        "grad_ratio_mean": grad_m_mean["grad_ratio"],
        "psd_log_err": psd_log_error(gt_grids, pred_sample0_grids, vm),
        "psd_log_err_mean": psd_log_error(gt_grids, pred_mean_grids, vm),
    }
    return summary, pred_mean_grids, pred_std_grids, pred_sample0_grids, hid_true, hid_samples_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FM guidance at 1 km or 2 km.")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--eval-split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=["grid_consistent", "real_station"],
        default=["grid_consistent", "real_station"],
    )
    parser.add_argument(
        "--methods", nargs="+", choices=["flow_dps", "pnp_flow"], default=["flow_dps", "pnp_flow"]
    )
    parser.add_argument("--splits", nargs="*", default=None)
    parser.add_argument("--ensemble-size", type=int, default=16)
    parser.add_argument("--per-month-per-year", type=int, default=1)
    parser.add_argument("--include-elev-adj", action="store_true")
    parser.add_argument("--flow-dps-scale", type=float, default=3.0)
    parser.add_argument("--flow-dps-steps", type=int, default=40)
    parser.add_argument("--flow-dps-noise", type=float, default=0.03)
    parser.add_argument("--flow-dps-real-noise", type=float, default=0.12)
    parser.add_argument("--flow-dps-elev-noise", type=float, default=0.08)
    parser.add_argument("--tag", type=str, default=None)
    parser.add_argument(
        "--guidance-config",
        type=Path,
        default=None,
        help="JSON from sweep_guidance.py with per-regime FlowDPS guidance_scale / "
        "obs_noise_std; overrides --flow-dps-scale/--flow-dps-noise/--flow-dps-elev-noise.",
    )
    parser.add_argument(
        "--elev-adj-only",
        action="store_true",
        help="On real stations run only the elevation-adjusted FlowDPS variant.",
    )
    parser.add_argument(
        "--no-save-examples", action="store_true", help="Skip the example-field .npz dump."
    )
    args = parser.parse_args()
    if args.elev_adj_only and not args.include_elev_adj:
        parser.error("--elev-adj-only requires --include-elev-adj")

    grid_params = (args.flow_dps_scale, args.flow_dps_noise)
    elev_params = (args.flow_dps_scale, args.flow_dps_elev_noise)
    if args.guidance_config is not None:
        gcfg = json.loads(args.guidance_config.read_text(encoding="utf-8"))
        grid_params = (
            float(gcfg["grid_consistent"]["guidance_scale"]),
            float(gcfg["grid_consistent"]["obs_noise_std"]),
        )
        elev_params = (
            float(gcfg["real_station_elev"]["guidance_scale"]),
            float(gcfg["real_station_elev"]["obs_noise_std"]),
        )
        print(f"Guidance from {args.guidance_config}: grid={grid_params}, real elev={elev_params}")

    def flow_params(scale: float, noise: float) -> dict:
        return {
            "num_steps": args.flow_dps_steps,
            "guidance_scale": scale,
            "obs_noise_std": noise,
            "max_grad_norm": 25.0,
        }

    device = get_device()
    model, ckpt = load_trained_model(args.ckpt, device)
    cfg = ckpt["config"]
    res_km = int(cfg["data"]["resolution_km"])
    ablation = str(ckpt.get("ablation", cfg["experiment"].get("ablation", "none")))
    use_cal = bool(cfg["model"].get("use_calendar_conditioning", True))
    run_tag = args.tag or f"{cfg['experiment']['name']}_{args.eval_split}"

    ds = ClimateDataset.load(args.data_dir, resolution_km=res_km)
    terrain, _ = select_terrain_channels(ds.terrain, ds.terrain_names, ablation)
    terrain_t = torch.from_numpy(terrain[None, ...]).to(device)
    mask_t = torch.from_numpy(ds.valid_mask.astype(np.float32)[None, None, ...]).to(device)

    day_indices = select_stratified_days(
        ds.dates, ds.split_indices(args.eval_split), per_month_per_year=args.per_month_per_year
    )
    all_splits = build_standard_splits(ds.stations_meta)
    splits = {k: all_splits[k] for k in args.splits} if args.splits else all_splits

    print(
        f"Loaded {args.ckpt.name} ({res_km} km, ablation={ablation}, ep={ckpt['epoch']}, "
        f"val_ema={ckpt['val_loss_ema']:.4f}) | {args.eval_split}: {len(day_indices)} days | {device}"
    )

    grid_pseudo = ds.grid_pseudo_observations(day_indices)
    real_obs = ds.station_real_temp[day_indices]
    obs_by_regime = {"grid_consistent": grid_pseudo, "real_station": real_obs}

    rows = []
    saved_examples = {}
    t0 = time.perf_counter()

    for regime_name in args.regimes:
        obs_mat = obs_by_regime[regime_name]
        for split_name, obs_mask in tqdm(splits.items(), desc=f"FM {run_tag} ({regime_name})"):
            method_specs = []
            for m in args.methods:
                if m == "flow_dps":
                    if regime_name == "grid_consistent":
                        method_specs.append(
                            ("flow_dps", "FM_FLOW_DPS", False, flow_params(*grid_params))
                        )
                    else:
                        if not args.elev_adj_only:
                            plain = (max(args.flow_dps_scale - 0.5, 1.5), args.flow_dps_real_noise)
                            method_specs.append(
                                ("flow_dps", "FM_FLOW_DPS", False, flow_params(*plain))
                            )
                        if args.include_elev_adj:
                            method_specs.append(
                                ("flow_dps", "FM_FLOW_DPS_ELEV", True, flow_params(*elev_params))
                            )
                elif m == "pnp_flow":
                    reg = 0.05 if regime_name == "real_station" else 0.01
                    method_specs.append(
                        (
                            "pnp_flow",
                            "FM_PNP_FLOW",
                            False,
                            {"num_steps": 80, "prox_reg": reg, "step_power": 0.5},
                        )
                    )

            for method_key, method_label, elev_adj, mparams in method_specs:
                metrics, p_mean, p_std, p_s0, hid_true, hid_samp = evaluate_fm_guidance_split(
                    method=method_key,
                    model=model,
                    ds=ds,
                    day_indices=day_indices,
                    terrain_t=terrain_t,
                    mask_t=mask_t,
                    obs_matrix=obs_mat,
                    obs_mask=obs_mask,
                    device=device,
                    use_calendar=use_cal,
                    ensemble_size=args.ensemble_size,
                    params=mparams,
                    elev_adjust=elev_adj,
                )
                rows.append(
                    {
                        "resolution_km": res_km,
                        "eval_split": args.eval_split,
                        "ablation": ablation,
                        "regime": regime_name,
                        "split": split_name,
                        "method": method_label,
                        "n_obs": int(obs_mask.sum()),
                        "n_hid": int((~obs_mask).sum()),
                        "ensemble_size": args.ensemble_size,
                        "guidance_scale": mparams.get("guidance_scale", np.nan),
                        "obs_noise_std": mparams.get("obs_noise_std", np.nan),
                        **metrics,
                    }
                )
                if regime_name == "grid_consistent" and split_name == "random_50_s0":
                    saved_examples[f"{method_key}_mean"] = p_mean
                    saved_examples[f"{method_key}_std"] = p_std
                    saved_examples[f"{method_key}_sample0"] = p_s0
                    saved_examples[f"{method_key}_hid_true"] = hid_true
                    saved_examples[f"{method_key}_hid_samples"] = hid_samp

    print(f"Finished {run_tag} in {(time.perf_counter() - t0) / 60.0:.1f} min.")

    df_fm = pd.DataFrame(rows)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    fm_csv = args.outputs_dir / f"fm_guidance_{run_tag}.csv"
    df_fm.to_csv(fm_csv, index=False)

    if saved_examples and not args.no_save_examples:
        np.savez_compressed(
            args.outputs_dir / f"fm_{run_tag}_examples.npz",
            day_indices=day_indices,
            dates=ds.dates[day_indices],
            **saved_examples,
        )

    df_fm["split_group"] = df_fm["split"].str.replace(r"_s\d+$", "", regex=True)
    summary = (
        df_fm.groupby(["regime", "split_group", "method"])[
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
    print(f"\n=== FM Guidance Summary ({run_tag}) ===")
    print(summary.to_string())
    print(f"Saved -> {fm_csv}")


if __name__ == "__main__":
    main()
