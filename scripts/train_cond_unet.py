"""Train and evaluate a supervised Conditional U-Net baseline (1 km TabsD).

Uses the exact same 11.3M Patch4 TerrainConditionedUNet backbone as our OT-CFM prior,
conditioned directly on bilinearly splatted sparse station observations (A^T y, A^T 1),
7 static terrain channels, and cyclical day-of-year, predicting Gaussian (mean, log_std).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from swiss_climate_flow.baselines.cond_unet import (
    build_cond_unet,
    predict_cond_unet_days,
    splat_stations_to_grid,
)
from swiss_climate_flow.data.dataset import ClimateDataset, select_stratified_days
from swiss_climate_flow.data.operators import estimate_daily_lapse_rate
from swiss_climate_flow.data.preprocessing import bilinear_sample_2d
from swiss_climate_flow.eval.metrics import (
    gaussian_coverage_90,
    gaussian_crps,
    point_metrics,
    psd_log_error,
    spatial_gradient_metrics,
    spread_skill_ratio,
)
from swiss_climate_flow.eval.splits import build_standard_splits
from swiss_climate_flow.models.flow_matching import ModelEMA, doy_to_sincos
from swiss_climate_flow.utils import get_device, seed_everything


class CondStationDataset(Dataset):
    """Randomly masks 15%-85% of stations per day during training (or fixed 50% for Val)."""

    def __init__(
        self,
        ds: ClimateDataset,
        indices: np.ndarray,
        is_train: bool = True,
        obs_noise_std: float = 0.03,
    ) -> None:
        self.ds = ds
        self.indices = indices
        self.is_train = is_train
        self.obs_noise_std = obs_noise_std
        self.st_rows = ds.station_rows
        self.st_cols = ds.station_cols
        self.n_st = len(self.st_rows)
        # Precompute bilinear grid pseudo-observations at all 148 stations for fast training
        self.pseudo_obs = ds.grid_pseudo_observations(indices)  # (N_days, N_st)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        day_idx = int(self.indices[i])
        raw_field = np.asarray(self.ds.fields[day_idx], dtype=np.float32)
        target = np.where(
            self.ds.valid_mask,
            (raw_field - self.ds.temp_mean) / self.ds.temp_std,
            0.0,
        ).astype(np.float32)

        y_norm = (self.pseudo_obs[i] - self.ds.temp_mean) / self.ds.temp_std
        if self.is_train:
            keep_frac = float(np.random.uniform(0.15, 0.85))
            obs_mask = np.random.rand(self.n_st) < keep_frac
            if obs_mask.sum() < 5:
                obs_mask[np.random.choice(self.n_st, size=5, replace=False)] = True
            y_obs = y_norm[obs_mask] + np.random.normal(
                0.0, self.obs_noise_std, size=int(obs_mask.sum())
            ).astype(np.float32)
        else:
            rng = np.random.default_rng(10000 + day_idx)
            obs_mask = rng.random(self.n_st) < 0.50
            y_obs = y_norm[obs_mask]

        val_g, wt_g = splat_stations_to_grid(
            y_obs, self.st_rows[obs_mask], self.st_cols[obs_mask], self.ds.height, self.ds.width
        )
        cond_in = np.stack([val_g, wt_g], axis=0)  # (2, H, W)
        return (
            torch.from_numpy(cond_in),
            torch.from_numpy(target[None, :, :]),
            torch.tensor(int(self.ds.doy[day_idx]), dtype=torch.long),
        )


def cond_gaussian_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked MSE + weighted Gaussian NLL for sharp mean and calibrated predictive std."""
    mu = pred[:, 0:1]
    log_std = pred[:, 1:2].clamp(min=-3.5, max=1.5)
    var = torch.exp(2.0 * log_std)
    sq_err = (mu - target) ** 2
    nll = 0.5 * (sq_err / var + 2.0 * log_std + math.log(2.0 * math.pi))

    denom = valid_mask.sum().clamp(min=1.0) * pred.shape[0]
    mse_val = (sq_err * valid_mask).sum() / denom
    nll_val = (nll * valid_mask).sum() / denom
    return mse_val + 0.15 * nll_val, mse_val


def evaluate_cond_unet(
    model: torch.nn.Module,
    ds: ClimateDataset,
    eval_split: str,
    per_month: int,
    device: torch.device,
    out_csv: Path,
) -> pd.DataFrame:
    """Evaluate Conditional U-Net across all 5 hold-out splits and both evaluation regimes."""
    split_idx = ds.split_indices(eval_split)
    day_indices = select_stratified_days(ds.dates, split_idx, per_month_per_year=per_month)
    splits = build_standard_splits(ds.stations_meta)
    terrain_t = torch.from_numpy(ds.terrain[None, ...]).to(device)

    gt_grids = np.asarray(ds.fields[day_indices], dtype=np.float32)
    pseudo_obs = ds.grid_pseudo_observations(day_indices)
    real_obs = ds.station_real_temp[day_indices]
    vm = ds.valid_mask
    st_r, st_c = ds.station_rows, ds.station_cols
    st_e = ds.stations_meta["east_lv95"].values
    st_n = ds.stations_meta["north_lv95"].values
    st_elev = ds.stations_meta["station_elev_m"].values
    elev_diff_km = ds.station_elev_diff_m / 1000.0

    rows = []
    for regime, obs_mat, method_specs in [
        ("grid_consistent", pseudo_obs, [("COND_UNET", False)]),
        ("real_station", real_obs, [("COND_UNET", False), ("COND_UNET_ELEV", True)]),
    ]:
        for split_name, obs_mask in splits.items():
            if regime == "real_station" and split_name not in {
                "random_50_s0",
                "random_50_s1",
                "random_50_s2",
                "regional_valais",
                "high_alt_1500m",
            }:
                continue
            hid_mask = ~obs_mask
            for method_name, elev_adj in method_specs:
                t0 = time.perf_counter()
                pred_m, pred_s = predict_cond_unet_days(
                    model, ds, day_indices, terrain_t, obs_mat, obs_mask, device, elev_adjust=elev_adj
                )
                dt_s = time.perf_counter() - t0

                # Hidden-station predictions (with inverse lapse shift back to station elevation if Elev-Adj)
                hid_pred_m = bilinear_sample_2d(pred_m, st_r[hid_mask], st_c[hid_mask])
                hid_pred_s = bilinear_sample_2d(pred_s, st_r[hid_mask], st_c[hid_mask])
                if elev_adj:
                    for i in range(len(day_indices)):
                        lapse = estimate_daily_lapse_rate(
                            st_e[obs_mask], st_n[obs_mask], st_elev[obs_mask], obs_mat[i, obs_mask]
                        )
                        hid_pred_m[i] += lapse * elev_diff_km[hid_mask]

                hid_true = obs_mat[:, hid_mask]
                st_pm = point_metrics(hid_true, hid_pred_m)
                ok_st = np.isfinite(hid_true) & np.isfinite(hid_pred_m)
                st_crps = float(
                    np.mean(gaussian_crps(hid_true[ok_st], hid_pred_m[ok_st], hid_pred_s[ok_st]))
                )
                st_cov90 = gaussian_coverage_90(hid_true, hid_pred_m, hid_pred_s)
                st_ssr = spread_skill_ratio(hid_true, hid_pred_m, hid_pred_s)

                grid_pm = point_metrics(gt_grids[:, vm], pred_m[:, vm])
                grid_crps = float(np.mean(gaussian_crps(gt_grids[:, vm], pred_m[:, vm], pred_s[:, vm])))
                grid_cov90 = gaussian_coverage_90(gt_grids[:, vm], pred_m[:, vm], pred_s[:, vm])
                grid_ssr = spread_skill_ratio(gt_grids[:, vm], pred_m[:, vm], pred_s[:, vm])
                grad_m = spatial_gradient_metrics(gt_grids, pred_m, vm)
                psd_err = psd_log_error(gt_grids, pred_m, vm)

                rows.append(
                    {
                        "resolution_km": 1,
                        "eval_split": eval_split,
                        "n_days": len(day_indices),
                        "regime": regime,
                        "split": split_name,
                        "method": method_name,
                        "station_rmse": st_pm["rmse"],
                        "station_mae": st_pm["mae"],
                        "station_bias": st_pm["bias"],
                        "station_r2": st_pm["r2"],
                        "station_crps": st_crps,
                        "station_cov90": st_cov90,
                        "station_ssr": st_ssr,
                        "grid_rmse": grid_pm["rmse"],
                        "grid_mae": grid_pm["mae"],
                        "grid_crps": grid_crps,
                        "grid_cov90": grid_cov90,
                        "grid_ssr": grid_ssr,
                        "grad_rmse": grad_m["grad_rmse"],
                        "grad_ratio": grad_m["grad_ratio"],
                        "psd_log_err": psd_err,
                        "runtime_s": dt_s,
                    }
                )
                print(
                    f"[{regime:15s} | {split_name:15s} | {method_name:14s}] "
                    f"st_RMSE={st_pm['rmse']:.3f}°C | grid_RMSE={grid_pm['rmse']:.3f}°C | "
                    f"SSR={st_ssr:.2f} | PSD={psd_err:.3f}",
                    flush=True,
                )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate 1 km Conditional U-Net baseline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--eval-split", choices=["val", "test"], default="test")
    parser.add_argument("--per-month", type=int, default=1)
    args = parser.parse_args()

    seed_everything(42)
    device = get_device()
    ds = ClimateDataset.load(args.data_dir, resolution_km=1, target="TabsD")
    model = build_cond_unet(terrain_channels=ds.terrain.shape[0]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    best_ckpt = args.ckpt_dir / "cond_unet_tabsd_1km_best.pt"
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)

    if not args.eval_only:
        print(f"Training 1 km Conditional U-Net ({n_params / 1e6:.2f}M params) on {device}...")
        train_ds = CondStationDataset(ds, ds.train_idx, is_train=True)
        val_ds = CondStationDataset(ds, ds.val_idx, is_train=False)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

        ema = ModelEMA(model, decay=0.995)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

        terrain_t = torch.from_numpy(ds.terrain[None, ...]).to(device)
        mask_t = torch.from_numpy(ds.valid_mask.astype(np.float32)[None, None, ...]).to(device)

        best_val_rmse = float("inf")
        history = []
        t0 = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            tr_mse_sum, tr_n = 0.0, 0
            for cond_in, target, doy in train_loader:
                cond_in, target = cond_in.to(device), target.to(device)
                doy_sc = doy_to_sincos(doy.to(device))
                t_ones = torch.ones((cond_in.shape[0],), device=device, dtype=cond_in.dtype)

                opt.zero_grad(set_to_none=True)
                pred = model(cond_in, t_ones, terrain_t, doy_sc)
                loss, mse_val = cond_gaussian_loss(pred, target, mask_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model)

                bs = cond_in.shape[0]
                tr_mse_sum += float(mse_val.item()) * bs
                tr_n += bs
            sched.step()

            if ep == 1 or ep % 5 == 0 or ep == args.epochs:
                ema.ema.eval()
                val_mse_sum, val_n = 0.0, 0
                with torch.no_grad():
                    for cond_in, target, doy in val_loader:
                        cond_in, target = cond_in.to(device), target.to(device)
                        doy_sc = doy_to_sincos(doy.to(device))
                        t_ones = torch.ones((cond_in.shape[0],), device=device, dtype=cond_in.dtype)
                        pred = ema.ema(cond_in, t_ones, terrain_t, doy_sc)
                        _, mse_v = cond_gaussian_loss(pred, target, mask_t)
                        bs = cond_in.shape[0]
                        val_mse_sum += float(mse_v.item()) * bs
                        val_n += bs
                val_rmse_c = math.sqrt(val_mse_sum / max(val_n, 1)) * ds.temp_std
                tr_rmse_c = math.sqrt(tr_mse_sum / max(tr_n, 1)) * ds.temp_std
                marker = ""
                if val_rmse_c < best_val_rmse:
                    best_val_rmse = val_rmse_c
                    marker = " *best*"
                    torch.save(
                        {
                            "epoch": ep,
                            "model_state_dict": model.state_dict(),
                            "ema_state_dict": ema.ema.state_dict(),
                            "val_rmse_c": val_rmse_c,
                            "temp_mean": ds.temp_mean,
                            "temp_std": ds.temp_std,
                        },
                        best_ckpt,
                    )
                history.append({"epoch": ep, "train_rmse_c": tr_rmse_c, "val_rmse_c": val_rmse_c})
                print(
                    f"Epoch {ep:3d}/{args.epochs} | tr_RMSE={tr_rmse_c:.3f}°C | "
                    f"val_RMSE={val_rmse_c:.3f}°C | {time.perf_counter() - ep_t0:.1f}s{marker}",
                    flush=True,
                )

        print(f"Cond-UNet training done in {(time.perf_counter() - t0) / 60:.1f} min. Best val RMSE={best_val_rmse:.3f}°C")
        (args.outputs_dir / "cond_unet_tabsd_1km_history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["ema_state_dict"])
    model.eval()

    suffix = f"{args.eval_split}_1km" if args.per_month == 1 else f"{args.eval_split}_1km_{args.per_month * 36}d"
    out_csv = args.outputs_dir / f"cond_unet_tabsd_{suffix}.csv"
    df = evaluate_cond_unet(model, ds, args.eval_split, args.per_month, device, out_csv)
    print(f"Saved Conditional U-Net results to {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    main()
