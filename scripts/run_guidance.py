"""Tune and benchmark Flow Matching inference-time guidance (FlowDPS & PnP-Flow) vs Kriging."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from swiss_climate_flow.data.operators import BilinearStationOperator
from swiss_climate_flow.data.preprocessing import PAD_H_2KM, PAD_W_2KM, bilinear_sample_2d
from swiss_climate_flow.eval.metrics import (
    ensemble_coverage_90,
    ensemble_crps,
    point_metrics,
    psd_log_error,
    radially_averaged_psd,
    spatial_gradient_metrics,
    spread_skill_ratio,
)
from swiss_climate_flow.eval.splits import build_standard_splits
from swiss_climate_flow.guidance.samplers import sample_flow_dps, sample_pnp_flow
from swiss_climate_flow.models.flow_matching import doy_to_sincos
from swiss_climate_flow.models.unet import TerrainConditionedUNet
from swiss_climate_flow.utils import get_device


def select_stratified_val_days(
    dates: np.ndarray, val_idx: np.ndarray, per_month_per_year: int = 1
) -> np.ndarray:
    dt = pd.to_datetime(dates[val_idx])
    target_days = [15] if per_month_per_year == 1 else [5, 20]
    return val_idx[np.isin(dt.day, target_days)]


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
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["ema_state_dict"])
    model.eval()
    return model, ckpt


def evaluate_fm_guidance_split(
    method: str,
    model: torch.nn.Module,
    day_indices: np.ndarray,
    fields: np.ndarray,
    doy: np.ndarray,
    terrain_t: torch.Tensor,
    mask_t: torch.Tensor,
    valid_mask: np.ndarray,
    temp_mean: float,
    temp_std: float,
    df_stations: pd.DataFrame,
    obs_matrix: np.ndarray,
    truth_station_matrix: np.ndarray,
    obs_mask: np.ndarray,
    device: torch.device,
    use_calendar: bool,
    ensemble_size: int = 16,
    params: dict | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Run FlowDPS or PnP-Flow across selected days and compute held-out & grid metrics."""
    params = params or {}
    st_r = df_stations["row_2km"].values
    st_c = df_stations["col_2km"].values
    hid_mask = ~obs_mask

    n_days = len(day_indices)
    pred_mean_grids = np.zeros((n_days, PAD_H_2KM, PAD_W_2KM), dtype=np.float32)
    pred_std_grids = np.zeros((n_days, PAD_H_2KM, PAD_W_2KM), dtype=np.float32)
    pred_sample0_grids = np.zeros((n_days, PAD_H_2KM, PAD_W_2KM), dtype=np.float32)

    all_hid_true = []
    all_hid_samples = []  # list of (K, N_hid_valid)
    all_grid_crps = []
    all_grid_cov90 = []

    for i, d_idx in enumerate(day_indices):
        y_obs_raw = obs_matrix[d_idx, obs_mask]
        ok_obs = np.isfinite(y_obs_raw)
        obs_rows = st_r[obs_mask][ok_obs]
        obs_cols = st_c[obs_mask][ok_obs]
        y_obs_norm = torch.tensor(
            (y_obs_raw[ok_obs] - temp_mean) / temp_std, dtype=torch.float32, device=device
        )

        op = BilinearStationOperator(PAD_H_2KM, PAD_W_2KM, obs_rows, obs_cols, device=device)
        doy_sc = (
            doy_to_sincos(torch.tensor([int(doy[d_idx])], device=device)) if use_calendar else None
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
                num_steps=int(params.get("num_steps", 30)),
                guidance_scale=float(params.get("guidance_scale", 1.0)),
                obs_noise_std=float(params.get("obs_noise_std", 0.05)),
                max_grad_norm=float(params.get("max_grad_norm", 5.0)),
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
                num_steps=int(params.get("num_steps", 50)),
                prox_reg=float(params.get("prox_reg", 0.05)),
                step_power=float(params.get("step_power", 0.5)),
                seed=1000 + i,
            )
        else:
            raise ValueError(f"Unknown guidance method: {method}")

        samples_c = samples_norm.cpu().numpy()[:, 0] * temp_std + temp_mean  # (K, H, W)
        pred_mean_grids[i] = samples_c.mean(axis=0)
        pred_std_grids[i] = samples_c.std(axis=0)
        pred_sample0_grids[i] = samples_c[0]

        # Held-out station evaluation (sample ensemble bilinearly at held-out station coords)
        hid_samples = bilinear_sample_2d(samples_c, st_r[hid_mask], st_c[hid_mask])  # (K, N_hid)
        y_hid = truth_station_matrix[d_idx, hid_mask]
        ok_h = np.isfinite(y_hid)
        all_hid_true.append(y_hid[ok_h])
        all_hid_samples.append(hid_samples[:, ok_h])

        # Full-grid probabilistic metrics for this day
        gt_day = fields[d_idx, valid_mask]
        s_day = samples_c[:, valid_mask]
        all_grid_crps.append(float(np.mean(ensemble_crps(gt_day, s_day))))
        all_grid_cov90.append(ensemble_coverage_90(gt_day, s_day))

    hid_true = np.concatenate(all_hid_true, axis=0)  # (M,)
    hid_samples_all = np.concatenate(all_hid_samples, axis=1)  # (K, M)
    hid_mean = hid_samples_all.mean(axis=0)
    hid_std = hid_samples_all.std(axis=0)

    st_m = point_metrics(hid_true, hid_mean)
    st_crps = float(np.mean(ensemble_crps(hid_true, hid_samples_all)))
    st_cov90 = ensemble_coverage_90(hid_true, hid_samples_all)
    st_ssr = spread_skill_ratio(hid_true, hid_mean, hid_std)

    gt_grids = fields[day_indices]
    grid_m = point_metrics(gt_grids[:, valid_mask], pred_mean_grids[:, valid_mask])
    # Evaluate spatial realism on individual generative samples (sample0) AND ensemble mean
    grad_m_sample = spatial_gradient_metrics(gt_grids, pred_sample0_grids, valid_mask)
    grad_m_mean = spatial_gradient_metrics(gt_grids, pred_mean_grids, valid_mask)
    psd_err_sample = psd_log_error(gt_grids, pred_sample0_grids, valid_mask)
    psd_err_mean = psd_log_error(gt_grids, pred_mean_grids, valid_mask)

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
        "grid_crps": float(np.mean(all_grid_crps)),
        "grid_cov90": float(np.mean(all_grid_cov90)),
        "grad_rmse": grad_m_sample["grad_rmse"],
        "grad_ratio": grad_m_sample["grad_ratio"],
        "grad_ratio_mean": grad_m_mean["grad_ratio"],
        "psd_log_err": psd_err_sample,
        "psd_log_err_mean": psd_err_mean,
    }
    return summary, pred_mean_grids, pred_std_grids, pred_sample0_grids


def tune_guidance_hyperparams(
    model: torch.nn.Module,
    tune_days: np.ndarray,
    fields: np.ndarray,
    doy: np.ndarray,
    terrain_t: torch.Tensor,
    mask_t: torch.Tensor,
    valid_mask: np.ndarray,
    temp_mean: float,
    temp_std: float,
    df_stations: pd.DataFrame,
    obs_matrix: np.ndarray,
    obs_mask: np.ndarray,
    device: torch.device,
    use_calendar: bool,
) -> dict[str, dict]:
    """Small, disciplined hyperparameter sweep on 12 monthly Val days (random_50_s0)."""
    print(f"\nTuning FlowDPS & PnP-Flow on {len(tune_days)} monthly Val days (random_50_s0)...")

    dps_grid = [
        {"num_steps": 30, "guidance_scale": 0.5, "obs_noise_std": 0.05, "max_grad_norm": 5.0},
        {"num_steps": 30, "guidance_scale": 1.0, "obs_noise_std": 0.05, "max_grad_norm": 5.0},
        {"num_steps": 30, "guidance_scale": 2.0, "obs_noise_std": 0.05, "max_grad_norm": 8.0},
        {"num_steps": 40, "guidance_scale": 1.5, "obs_noise_std": 0.03, "max_grad_norm": 8.0},
    ]
    best_dps = None
    best_dps_rmse = float("inf")
    for p in dps_grid:
        m, _, _, _ = evaluate_fm_guidance_split(
            "flow_dps",
            model,
            tune_days,
            fields,
            doy,
            terrain_t,
            mask_t,
            valid_mask,
            temp_mean,
            temp_std,
            df_stations,
            obs_matrix,
            obs_matrix,
            obs_mask,
            device,
            use_calendar,
            ensemble_size=8,
            params=p,
        )
        print(
            f"  [FlowDPS] {p} -> st_rmse={m['station_rmse']:.3f}, st_crps={m['station_crps']:.3f}, grid_rmse={m['grid_rmse']:.3f}"
        )
        if m["station_rmse"] < best_dps_rmse:
            best_dps_rmse = m["station_rmse"]
            best_dps = p

    pnp_grid = [
        {"num_steps": 50, "prox_reg": 0.01, "step_power": 0.5},
        {"num_steps": 50, "prox_reg": 0.05, "step_power": 0.5},
        {"num_steps": 50, "prox_reg": 0.20, "step_power": 0.5},
        {"num_steps": 80, "prox_reg": 0.02, "step_power": 1.0},
    ]
    best_pnp = None
    best_pnp_rmse = float("inf")
    for p in pnp_grid:
        m, _, _, _ = evaluate_fm_guidance_split(
            "pnp_flow",
            model,
            tune_days,
            fields,
            doy,
            terrain_t,
            mask_t,
            valid_mask,
            temp_mean,
            temp_std,
            df_stations,
            obs_matrix,
            obs_matrix,
            obs_mask,
            device,
            use_calendar,
            ensemble_size=8,
            params=p,
        )
        print(
            f"  [PnP-Flow] {p} -> st_rmse={m['station_rmse']:.3f}, st_crps={m['station_crps']:.3f}, grid_rmse={m['grid_rmse']:.3f}"
        )
        if m["station_rmse"] < best_pnp_rmse:
            best_pnp_rmse = m["station_rmse"]
            best_pnp = p

    return {"flow_dps": best_dps, "pnp_flow": best_pnp}


def generate_benchmark_figures(
    df_all: pd.DataFrame,
    fields: np.ndarray,
    valid_mask: np.ndarray,
    day_indices: np.ndarray,
    dates: np.ndarray,
    df_stations: pd.DataFrame,
    obs_mask_50: np.ndarray,
    krig_examples: dict[str, np.ndarray],
    fm_examples: dict[str, np.ndarray],
    fig_dir: Path,
) -> None:
    """Create publication-ready figures: spatial maps, sparsity curves, and PSD comparison."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    df_g = df_all.copy()
    df_g["split_group"] = df_g["split"].str.replace(r"_s\d+$", "", regex=True)

    # 1. Sparsity Curve (RMSE & CRPS vs % hidden stations, grid_consistent & real_station)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)
    pcts = [20, 50, 80]
    for ax, metric, ylabel in [
        (axes[0], "station_rmse", "Held-Out Station RMSE (°C)"),
        (axes[1], "station_crps", "Held-Out Station CRPS (°C)"),
    ]:
        sub = df_g[df_g["regime"] == "grid_consistent"]
        for method, style in [
            ("OK", "o--"),
            ("KED", "s-"),
            ("FM_FLOW_DPS", "^-"),
            ("FM_PNP_FLOW", "d-."),
        ]:
            vals = []
            for p in pcts:
                m_sub = sub[(sub["split_group"] == f"random_{p}") & (sub["method"] == method)]
                vals.append(float(m_sub[metric].mean()) if len(m_sub) else np.nan)
            ax.plot(pcts, vals, style, linewidth=2, markersize=7, label=method)
        ax.set_xlabel("Hidden Stations (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(pcts)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("Deterministic Error vs. Station Sparsity (2 km Val)")
    axes[1].set_title("Probabilistic CRPS vs. Station Sparsity (2 km Val)")
    fig.savefig(fig_dir / "sparsity_curve_2km.png", dpi=150)
    plt.close(fig)

    # 2. Spatial Reconstruction Maps for a Winter day (Jan 2020) and Summer day (Jul 2020)
    dt_sel = pd.to_datetime(dates[day_indices])
    win_pos = int(np.where((dt_sel.year == 2020) & (dt_sel.month == 1))[0][0])
    sum_pos = int(np.where((dt_sel.year == 2020) & (dt_sel.month == 7))[0][0])

    # Choose the better FM method on random_50_s0 for the main visual panel
    dps_rmse = float(
        df_all[
            (df_all["regime"] == "grid_consistent")
            & (df_all["split"] == "random_50_s0")
            & (df_all["method"] == "FM_FLOW_DPS")
        ]["station_rmse"].values[0]
    )
    pnp_rmse = float(
        df_all[
            (df_all["regime"] == "grid_consistent")
            & (df_all["split"] == "random_50_s0")
            & (df_all["method"] == "FM_PNP_FLOW")
        ]["station_rmse"].values[0]
    )
    best_fm_key = "flow_dps" if dps_rmse <= pnp_rmse else "pnp_flow"
    best_fm_label = "FM-FlowDPS" if best_fm_key == "flow_dps" else "FM-PnPFlow"

    for tag, pos in [("winter", win_pos), ("summer", sum_pos)]:
        d_idx = day_indices[pos]
        gt = np.where(valid_mask, fields[d_idx], np.nan)
        vmin, vmax = float(np.nanpercentile(gt, 2)), float(np.nanpercentile(gt, 98))

        ok_m = np.where(valid_mask, krig_examples["ok_mean"][pos], np.nan)
        ked_m = np.where(valid_mask, krig_examples["ked_mean"][pos], np.nan)
        fm_m = np.where(valid_mask, fm_examples[f"{best_fm_key}_mean"][pos], np.nan)
        fm_s0 = np.where(valid_mask, fm_examples[f"{best_fm_key}_sample0"][pos], np.nan)
        fm_std = np.where(valid_mask, fm_examples[f"{best_fm_key}_std"][pos], np.nan)
        fm_err = fm_m - gt
        ked_err = ked_m - gt

        fig, axes = plt.subplots(2, 4, figsize=(18, 8.2), constrained_layout=True)
        panels = [
            (gt, f"Ground Truth TabsD ({dates[d_idx]})", "RdBu_r", vmin, vmax, True),
            (ok_m, "Ordinary Kriging (OK)", "RdBu_r", vmin, vmax, False),
            (ked_m, "Kriging w/ External Drift (KED)", "RdBu_r", vmin, vmax, False),
            (fm_m, f"{best_fm_label} Posterior Mean (K=16)", "RdBu_r", vmin, vmax, False),
            (fm_s0, f"{best_fm_label} Single Sample", "RdBu_r", vmin, vmax, False),
            (ked_err, "KED Error (Pred − Truth)", "coolwarm", -4, 4, False),
            (fm_err, f"{best_fm_label} Mean Error (Pred − Truth)", "coolwarm", -4, 4, False),
            (
                fm_std,
                f"{best_fm_label} Ensemble Std (°C)",
                "viridis",
                0,
                float(np.nanpercentile(fm_std, 98)),
                False,
            ),
        ]
        for ax, (arr, title, cmap, lo, hi, show_st) in zip(axes.flat, panels):
            im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
            if show_st:
                ax.scatter(
                    df_stations["col_2km"].values[obs_mask_50],
                    df_stations["row_2km"].values[obs_mask_50],
                    c="lime",
                    s=12,
                    edgecolors="black",
                    linewidths=0.4,
                    label="Observed (50%)",
                )
                ax.scatter(
                    df_stations["col_2km"].values[~obs_mask_50],
                    df_stations["row_2km"].values[~obs_mask_50],
                    c="magenta",
                    marker="x",
                    s=16,
                    linewidths=0.8,
                    label="Hidden (50%)",
                )
                ax.legend(loc="lower right", fontsize=8)
            ax.set_title(title, fontsize=10.5)
            ax.set_xticks([])
            ax.set_yticks([])
            plt.colorbar(im, ax=ax, shrink=0.78)
        fig.savefig(fig_dir / f"reconstruction_{tag}_2km.png", dpi=150)
        plt.close(fig)

    # 3. Radially Averaged PSD comparison (Truth vs OK vs KED vs FM samples on random_50_s0)
    gt_grids = fields[day_indices]
    freqs, psd_gt = radially_averaged_psd(gt_grids, valid_mask)
    _, psd_ok = radially_averaged_psd(krig_examples["ok_mean"], valid_mask)
    _, psd_ked = radially_averaged_psd(krig_examples["ked_mean"], valid_mask)
    _, psd_dps = radially_averaged_psd(fm_examples["flow_dps_sample0"], valid_mask)
    _, psd_pnp = radially_averaged_psd(fm_examples["pnp_flow_sample0"], valid_mask)

    fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
    ax.loglog(freqs[1:], psd_gt[1:], "k-", linewidth=2.5, label="Ground Truth (TabsD)")
    ax.loglog(freqs[1:], psd_ok[1:], "--", linewidth=2, label="Ordinary Kriging (OK)")
    ax.loglog(freqs[1:], psd_ked[1:], "-.", linewidth=2, label="Kriging w/ External Drift (KED)")
    ax.loglog(freqs[1:], psd_dps[1:], "-", linewidth=2, label="FM-FlowDPS (Sample)")
    ax.loglog(freqs[1:], psd_pnp[1:], ":", linewidth=2, label="FM-PnPFlow (Sample)")
    ax.set_xlabel("Spatial Frequency (cycles / 2 km pixel)")
    ax.set_ylabel("Radially Averaged Power Spectral Density")
    ax.set_title("Spatial Power Spectrum Comparison (50% Hidden Stations, 2 km Val)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.savefig(fig_dir / "psd_comparison_2km.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune and benchmark FM guidance vs Kriging at 2 km."
    )
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/tabsd_2km_baseline_best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--ensemble-size", type=int, default=16)
    parser.add_argument("--per-month-per-year", type=int, default=1)
    parser.add_argument("--skip-tune", action="store_true")
    args = parser.parse_args()

    device = get_device()
    model, ckpt = load_trained_model(args.ckpt, device)
    use_cal = bool(ckpt["config"]["model"].get("use_calendar_conditioning", True))
    print(
        f"Loaded checkpoint {args.ckpt} (epoch={ckpt['epoch']}, val_ema={ckpt['val_loss_ema']:.4f}) on {device}"
    )

    d = np.load(args.data_dir / "tabsd_2km.npz", allow_pickle=True)
    st_npz = np.load(args.data_dir / "stations_daily_temp.npz", allow_pickle=True)
    df_stations = pd.read_csv(args.data_dir / "stations_meta.csv")

    fields = d["fields"]
    doy = d["doy"]
    valid_mask = d["valid_mask"].astype(bool)
    dates = d["dates"]
    val_idx = d["val_idx"]
    temp_mean = float(d["temp_mean"])
    temp_std = float(d["temp_std"])

    terrain_t = torch.from_numpy(d["terrain"].astype(np.float32)[None, ...]).to(device)
    mask_t = torch.from_numpy(valid_mask.astype(np.float32)[None, None, ...]).to(device)

    day_indices = select_stratified_val_days(
        dates, val_idx, per_month_per_year=args.per_month_per_year
    )
    splits = build_standard_splits(df_stations)

    if args.skip_tune:
        best_params = {
            "flow_dps": {
                "num_steps": 40,
                "guidance_scale": 3.0,
                "obs_noise_std": 0.03,
                "max_grad_norm": 25.0,
            },
            "pnp_flow": {
                "num_steps": 80,
                "prox_reg": 0.01,
                "step_power": 0.5,
            },
        }
        real_params = {
            "flow_dps": {
                "num_steps": 40,
                "guidance_scale": 2.5,
                "obs_noise_std": 0.15,
                "max_grad_norm": 25.0,
            },
            "pnp_flow": {
                "num_steps": 80,
                "prox_reg": 0.05,
                "step_power": 0.5,
            },
        }
    else:
        tune_days = day_indices[:12]
        best_params = tune_guidance_hyperparams(
            model=model,
            tune_days=tune_days,
            fields=fields,
            doy=doy,
            terrain_t=terrain_t,
            mask_t=mask_t,
            valid_mask=valid_mask,
            temp_mean=temp_mean,
            temp_std=temp_std,
            df_stations=df_stations,
            obs_matrix=st_npz["grid_pseudo_2km"],
            obs_mask=splits["random_50_s0"],
            device=device,
            use_calendar=use_cal,
        )
        real_params = {
            "flow_dps": {
                **best_params["flow_dps"],
                "obs_noise_std": max(best_params["flow_dps"]["obs_noise_std"], 0.15),
            },
            "pnp_flow": {
                **best_params["pnp_flow"],
                "prox_reg": max(best_params["pnp_flow"]["prox_reg"], 0.05),
            },
        }

    print(
        "\nSelected guidance hyperparameters:",
        json.dumps({"grid_consistent": best_params, "real_station": real_params}, indent=2),
    )
    (args.outputs_dir / "guidance_tuned_params_2km.json").write_text(
        json.dumps({"grid_consistent": best_params, "real_station": real_params}, indent=2),
        encoding="utf-8",
    )

    regimes = {
        "grid_consistent": (st_npz["grid_pseudo_2km"], st_npz["grid_pseudo_2km"], best_params),
        "real_station": (st_npz["real_temp"], st_npz["real_temp"], real_params),
    }

    rows = []
    fm_examples = {}
    t0 = time.perf_counter()

    for regime_name, (obs_mat, truth_mat, reg_params) in regimes.items():
        for split_name, obs_mask in tqdm(splits.items(), desc=f"FM Guidance ({regime_name})"):
            for method_key, method_label in [
                ("flow_dps", "FM_FLOW_DPS"),
                ("pnp_flow", "FM_PNP_FLOW"),
            ]:
                metrics, p_mean, p_std, p_s0 = evaluate_fm_guidance_split(
                    method=method_key,
                    model=model,
                    day_indices=day_indices,
                    fields=fields,
                    doy=doy,
                    terrain_t=terrain_t,
                    mask_t=mask_t,
                    valid_mask=valid_mask,
                    temp_mean=temp_mean,
                    temp_std=temp_std,
                    df_stations=df_stations,
                    obs_matrix=obs_mat,
                    truth_station_matrix=truth_mat,
                    obs_mask=obs_mask,
                    device=device,
                    use_calendar=use_cal,
                    ensemble_size=args.ensemble_size,
                    params=reg_params[method_key],
                )
                rows.append(
                    {
                        "regime": regime_name,
                        "split": split_name,
                        "method": method_label,
                        "n_obs": int(obs_mask.sum()),
                        "n_hid": int((~obs_mask).sum()),
                        **metrics,
                    }
                )
                if regime_name == "grid_consistent" and split_name == "random_50_s0":
                    fm_examples[f"{method_key}_mean"] = p_mean
                    fm_examples[f"{method_key}_std"] = p_std
                    fm_examples[f"{method_key}_sample0"] = p_s0

    print(f"FM guidance benchmark finished in {(time.perf_counter() - t0) / 60.0:.1f} min.")

    df_fm = pd.DataFrame(rows)
    df_fm.to_csv(args.outputs_dir / "fm_guidance_val_2km.csv", index=False)
    np.savez(
        args.outputs_dir / "fm_val_2km_examples.npz",
        day_indices=day_indices,
        dates=dates[day_indices],
        **fm_examples,
    )

    # Merge with Kriging results and produce combined benchmark table + figures
    krig_csv = args.outputs_dir / "kriging_val_2km.csv"
    if krig_csv.exists():
        df_krig = pd.read_csv(krig_csv)
        df_all = pd.concat([df_krig, df_fm], ignore_index=True)
        df_all.to_csv(args.outputs_dir / "benchmark_val_2km.csv", index=False)

        df_all["split_group"] = df_all["split"].str.replace(r"_s\d+$", "", regex=True)
        summary = (
            df_all.groupby(["regime", "split_group", "method"])[
                [
                    "station_rmse",
                    "station_crps",
                    "station_cov90",
                    "grid_rmse",
                    "grad_ratio",
                    "psd_log_err",
                ]
            ]
            .mean()
            .round(3)
        )
        print(
            "\n=== Combined 2 km Validation Benchmark (OK vs KED vs FM-FlowDPS vs FM-PnPFlow) ==="
        )
        print(summary.to_string())

        krig_ex_path = args.outputs_dir / "kriging_val_2km_examples.npz"
        if krig_ex_path.exists():
            krig_ex = dict(np.load(krig_ex_path, allow_pickle=True))
            generate_benchmark_figures(
                df_all=df_all,
                fields=fields,
                valid_mask=valid_mask,
                day_indices=day_indices,
                dates=dates,
                df_stations=df_stations,
                obs_mask_50=splits["random_50_s0"],
                krig_examples=krig_ex,
                fm_examples=fm_examples,
                fig_dir=args.outputs_dir / "figures",
            )
            print(f"Saved benchmark figures to {args.outputs_dir / 'figures'}")


if __name__ == "__main__":
    main()
