"""Train terrain- and calendar-conditioned OT-CFM 2D U-Net prior (1 km or 2 km + ablations)."""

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
from torch.utils.data import DataLoader, Dataset

from swiss_climate_flow.data.dataset import ClimateDataset, select_terrain_channels
from swiss_climate_flow.eval.metrics import psd_log_error, radially_averaged_psd
from swiss_climate_flow.models.flow_matching import (
    ModelEMA,
    doy_to_sincos,
    otcfm_masked_loss,
    sample_unconditional,
)
from swiss_climate_flow.models.unet import TerrainConditionedUNet
from swiss_climate_flow.utils import get_device, load_config, seed_everything


class DailyFieldDataset(Dataset):
    """Memory-lean daily field dataset supporting TabsD (linear) and RhiresD (log1p)."""

    def __init__(
        self,
        fields: np.ndarray,
        doy: np.ndarray,
        indices: np.ndarray,
        valid_mask: np.ndarray,
        temp_mean: float,
        temp_std: float,
        target_variable: str = "TabsD",
    ) -> None:
        self.fields = fields
        self.doy = doy
        self.indices = indices
        self.valid_mask = valid_mask
        self.temp_mean = float(temp_mean)
        self.temp_std = float(temp_std)
        self.is_log1p = target_variable.lower() == "rhiresd"

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        day_idx = int(self.indices[idx])
        raw = np.asarray(self.fields[day_idx], dtype=np.float32)
        if self.is_log1p:
            raw = np.log1p(np.maximum(raw, 0.0))
        normed = np.where(self.valid_mask, (raw - self.temp_mean) / self.temp_std, 0.0)
        x = torch.from_numpy(normed[None, :, :].astype(np.float32))
        d = torch.tensor(int(self.doy[day_idx]), dtype=torch.long)
        return x, d


@torch.no_grad()
def evaluate_val_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    terrain: torch.Tensor,
    valid_mask: torch.Tensor,
    device: torch.device,
    use_calendar: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    total_n = 0
    gen_state = torch.get_rng_state()
    torch.manual_seed(12345)
    for x1, doy in loader:
        x1 = x1.to(device)
        doy_sc = doy_to_sincos(doy.to(device)) if use_calendar else None
        loss = otcfm_masked_loss(model, x1, terrain, doy_sc, valid_mask)
        bs = x1.shape[0]
        total_loss += float(loss.item()) * bs
        total_n += bs
    torch.set_rng_state(gen_state)
    return total_loss / max(total_n, 1)


def audit_unconditional_samples(
    ema_model: torch.nn.Module,
    ds: ClimateDataset,
    terrain_t: torch.Tensor,
    mask_t: torch.Tensor,
    device: torch.device,
    use_calendar: bool,
    out_fig: Path,
    out_json: Path,
    out_samples: Path | None = None,
) -> dict:
    """Compare unconditional Jan/Jul samples against real Validation days (maps, lapse rate, PSD)."""
    dates = pd.to_datetime(ds.dates)
    val_months = dates[ds.val_idx].month
    winter_idx = ds.val_idx[np.isin(val_months, [12, 1, 2])][:64]
    summer_idx = ds.val_idx[np.isin(val_months, [6, 7, 8])][:64]

    winter_real = np.asarray(ds.fields[winter_idx], dtype=np.float32)
    summer_real = np.asarray(ds.fields[summer_idx], dtype=np.float32)

    doy_jan = doy_to_sincos(torch.tensor([15], device=device)) if use_calendar else None
    doy_jul = doy_to_sincos(torch.tensor([196], device=device)) if use_calendar else None

    gen_jan = (
        sample_unconditional(
            ema_model, terrain_t, doy_jan, mask_t, num_samples=16, num_steps=30, seed=101
        )
        .cpu()
        .numpy()[:, 0]
    )
    gen_jul = (
        sample_unconditional(
            ema_model, terrain_t, doy_jul, mask_t, num_samples=16, num_steps=30, seed=202
        )
        .cpu()
        .numpy()[:, 0]
    )

    gen_jan_c = ds.from_model_space(gen_jan)
    gen_jul_c = ds.from_model_space(gen_jul)

    vm = ds.valid_mask
    is_precip = ds.target_variable.lower() == "rhiresd"
    dem = ds.dem_m[vm]
    real_lapse_jan = float(np.polyfit(dem / 1000.0, winter_real.mean(axis=0)[vm], 1)[0])
    gen_lapse_jan = float(np.polyfit(dem / 1000.0, gen_jan_c.mean(axis=0)[vm], 1)[0])
    real_lapse_jul = float(np.polyfit(dem / 1000.0, summer_real.mean(axis=0)[vm], 1)[0])
    gen_lapse_jul = float(np.polyfit(dem / 1000.0, gen_jul_c.mean(axis=0)[vm], 1)[0])

    freqs, psd_real_w = radially_averaged_psd(winter_real, vm)
    _, psd_gen_w = radially_averaged_psd(gen_jan_c, vm)
    _, psd_real_s = radially_averaged_psd(summer_real, vm)
    _, psd_gen_s = radially_averaged_psd(gen_jul_c, vm)

    psd_err_w = psd_log_error(winter_real, gen_jan_c, vm)
    psd_err_s = psd_log_error(summer_real, gen_jul_c, vm)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    cmap_var = "YlGnBu" if is_precip else "RdBu_r"
    w_lo, w_hi = (0.0, 25.0) if is_precip else (-18.0, 12.0)
    s_lo, s_hi = (0.0, 30.0) if is_precip else (0.0, 30.0)
    panels = [
        (axes[0, 0], winter_real[10], w_lo, w_hi, f"Real Winter ({ds.resolution_km} km)"),
        (axes[0, 1], gen_jan_c[0], w_lo, w_hi, f"FM Uncond Jan ({ds.resolution_km} km)"),
        (axes[1, 0], summer_real[15], s_lo, s_hi, f"Real Summer ({ds.resolution_km} km)"),
        (axes[1, 1], gen_jul_c[0], s_lo, s_hi, f"FM Uncond Jul ({ds.resolution_km} km)"),
    ]
    for ax, arr, lo, hi, title in panels:
        im = ax.imshow(np.where(vm, arr, np.nan), cmap=cmap_var, vmin=lo, vmax=hi)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, shrink=0.75)

    axes[0, 2].loglog(freqs[1:], psd_real_w[1:], label="Real Winter", linewidth=2)
    axes[0, 2].loglog(freqs[1:], psd_gen_w[1:], "--", label="FM Uncond Jan", linewidth=2)
    axes[0, 2].set_title(f"Winter PSD (log10 err={psd_err_w:.3f})")
    axes[0, 2].legend()

    axes[1, 2].loglog(freqs[1:], psd_real_s[1:], label="Real Summer", linewidth=2)
    axes[1, 2].loglog(freqs[1:], psd_gen_s[1:], "--", label="FM Uncond Jul", linewidth=2)
    axes[1, 2].set_title(f"Summer PSD (log10 err={psd_err_s:.3f})")
    axes[1, 2].legend()

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)

    if out_samples is not None:
        out_samples.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_samples,
            winter_real=winter_real[10].astype(np.float32),
            summer_real=summer_real[15].astype(np.float32),
            gen_jan=gen_jan_c[:4].astype(np.float32),
            gen_jul=gen_jul_c[:4].astype(np.float32),
            freqs=freqs,
            psd_real_w=psd_real_w,
            psd_gen_w=psd_gen_w,
            psd_real_s=psd_real_s,
            psd_gen_s=psd_gen_s,
        )

    audit = {
        "resolution_km": ds.resolution_km,
        "real_winter_mean_c": float(winter_real[:, vm].mean()),
        "gen_jan_mean_c": float(gen_jan_c[:, vm].mean()),
        "real_summer_mean_c": float(summer_real[:, vm].mean()),
        "gen_jul_mean_c": float(gen_jul_c[:, vm].mean()),
        "real_lapse_jan_c_per_km": real_lapse_jan,
        "gen_lapse_jan_c_per_km": gen_lapse_jan,
        "real_lapse_jul_c_per_km": real_lapse_jul,
        "gen_lapse_jul_c_per_km": gen_lapse_jul,
        "psd_log_err_winter": psd_err_w,
        "psd_log_err_summer": psd_err_s,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Train terrain-conditioned OT-CFM 2D U-Net.")
    parser.add_argument("--config", type=Path, default=Path("configs/tabsd_2km.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--ablation", choices=["none", "no_terrain", "no_calendar"], default="none")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["experiment"]["seed"]))
    device = get_device()

    res_km = int(cfg["data"]["resolution_km"])
    target_var = str(cfg["experiment"].get("target_variable", "TabsD"))
    run_name = cfg["experiment"]["name"]
    if args.ablation != "none":
        run_name = f"{run_name}_{args.ablation}"
        cfg["experiment"]["name"] = run_name

    ds = ClimateDataset.load(args.data_dir, resolution_km=res_km, target=target_var)
    terrain, terrain_names = select_terrain_channels(ds.terrain, ds.terrain_names, args.ablation)
    cfg["data"]["terrain_features"] = list(terrain_names)
    cfg["experiment"]["ablation"] = args.ablation

    mcfg = cfg["model"]
    use_cal = bool(mcfg.get("use_calendar_conditioning", True)) and args.ablation != "no_calendar"
    mcfg["use_calendar_conditioning"] = use_cal

    print(
        f"Training {run_name} ({target_var} {res_km} km, ablation={args.ablation}, "
        f"terrain_ch={terrain.shape[0]}, calendar={use_cal}) on {device}"
    )

    train_ds = DailyFieldDataset(
        ds.fields, ds.doy, ds.train_idx, ds.valid_mask, ds.temp_mean, ds.temp_std, target_var
    )
    val_ds = DailyFieldDataset(
        ds.fields, ds.doy, ds.val_idx, ds.valid_mask, ds.temp_mean, ds.temp_std, target_var
    )

    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    epochs = args.epochs or int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"]["weight_decay"])
    ema_decay = float(cfg["training"]["ema_decay"])
    grad_clip = float(cfg["training"]["grad_clip_norm"])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = TerrainConditionedUNet(
        in_channels=1,
        terrain_channels=terrain.shape[0],
        out_channels=1,
        base_channels=int(mcfg["base_channels"]),
        channel_mults=tuple(int(x) for x in mcfg["channel_mults"]),
        num_res_blocks=int(mcfg["num_res_blocks"]),
        patch_size=int(mcfg.get("patch_size", 1)),
        use_calendar_conditioning=use_cal,
        time_conditioned_refine=bool(mcfg.get("time_conditioned_refine", False)),
        dropout=float(mcfg.get("dropout", 0.0)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f}M | Train: {len(train_ds)} | Val: {len(val_ds)}")

    ema = ModelEMA(model, decay=ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.05
    )

    terrain_t = torch.from_numpy(terrain[None, ...]).to(device)
    mask_t = torch.from_numpy(ds.valid_mask.astype(np.float32)[None, None, ...]).to(device)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.ckpt_dir / f"{run_name}_best.pt"
    best_val = float("inf")
    history = []

    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for x1, doy in train_loader:
            x1 = x1.to(device)
            doy_sc = doy_to_sincos(doy.to(device)) if use_cal else None

            optimizer.zero_grad(set_to_none=True)
            loss = otcfm_masked_loss(model, x1, terrain_t, doy_sc, mask_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            ema.update(model)

            bs = x1.shape[0]
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs

        scheduler.step()
        tr_loss = tr_loss_sum / max(tr_n, 1)

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            val_loss = evaluate_val_loss(ema.ema, val_loader, terrain_t, mask_t, device, use_cal)
            elapsed = time.perf_counter() - ep_t0
            history.append(
                {
                    "epoch": ep,
                    "train_loss": tr_loss,
                    "val_loss_ema": val_loss,
                    "lr": scheduler.get_last_lr()[0],
                }
            )
            marker = ""
            if val_loss < best_val:
                best_val = val_loss
                marker = " *best*"
                torch.save(
                    {
                        "epoch": ep,
                        "model_state_dict": model.state_dict(),
                        "ema_state_dict": ema.ema.state_dict(),
                        "val_loss_ema": val_loss,
                        "config": cfg,
                        "ablation": args.ablation,
                        "temp_mean": ds.temp_mean,
                        "temp_std": ds.temp_std,
                    },
                    best_ckpt,
                )
            print(
                f"Epoch {ep:3d}/{epochs} | train={tr_loss:.4f} | val_ema={val_loss:.4f} "
                f"| lr={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s{marker}",
                flush=True,
            )

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"Training finished in {total_min:.1f} min. Best val_ema={best_val:.4f} -> {best_ckpt}")

    hist_path = args.outputs_dir / f"{run_name}_train_history.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    ema.ema.load_state_dict(ckpt["ema_state_dict"])
    audit = audit_unconditional_samples(
        ema_model=ema.ema,
        ds=ds,
        terrain_t=terrain_t,
        mask_t=mask_t,
        device=device,
        use_calendar=use_cal,
        out_fig=args.outputs_dir / "figures" / f"unconditional_audit_{run_name}.png",
        out_json=args.outputs_dir / f"unconditional_audit_{run_name}.json",
        out_samples=args.outputs_dir / f"unconditional_samples_{run_name}.npz",
    )
    print("Unconditional audit:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
