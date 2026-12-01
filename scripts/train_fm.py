"""Train terrain- and calendar-conditioned OT-CFM 2D U-Net prior and audit unconditional samples."""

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
    """In-memory dataset of standardized daily TabsD fields and day-of-year."""

    def __init__(
        self,
        fields: np.ndarray,
        doy: np.ndarray,
        indices: np.ndarray,
        valid_mask: np.ndarray,
        temp_mean: float,
        temp_std: float,
    ) -> None:
        sub = fields[indices].astype(np.float32)
        normed = np.where(valid_mask[None, :, :], (sub - temp_mean) / temp_std, 0.0)
        self.x = torch.from_numpy(normed[:, None, :, :].astype(np.float32))
        self.doy = torch.from_numpy(doy[indices].astype(np.int64))

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.doy[idx]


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
    # Fixed seed per eval so val curve is comparable across epochs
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
    data: dict[str, np.ndarray],
    terrain_t: torch.Tensor,
    mask_t: torch.Tensor,
    device: torch.device,
    use_calendar: bool,
    out_fig: Path,
    out_json: Path,
) -> dict:
    """Compare unconditional winter/summer samples against real Validation days (maps + PSD)."""
    valid_mask = data["valid_mask"].astype(bool)
    temp_mean = float(data["temp_mean"])
    temp_std = float(data["temp_std"])
    dates = pd.to_datetime(data["dates"])
    val_idx = data["val_idx"]
    val_fields = data["fields"][val_idx]
    val_months = dates[val_idx].month

    winter_real = val_fields[np.isin(val_months, [12, 1, 2])]
    summer_real = val_fields[np.isin(val_months, [6, 7, 8])]

    # Sample 32 January (doy=15) and 32 July (doy=196) unconditional fields
    doy_jan = doy_to_sincos(torch.tensor([15], device=device)) if use_calendar else None
    doy_jul = doy_to_sincos(torch.tensor([196], device=device)) if use_calendar else None

    gen_jan = (
        sample_unconditional(
            ema_model, terrain_t, doy_jan, mask_t, num_samples=32, num_steps=30, seed=101
        )
        .cpu()
        .numpy()[:, 0]
    )
    gen_jul = (
        sample_unconditional(
            ema_model, terrain_t, doy_jul, mask_t, num_samples=32, num_steps=30, seed=202
        )
        .cpu()
        .numpy()[:, 0]
    )

    gen_jan_c = gen_jan * temp_std + temp_mean
    gen_jul_c = gen_jul * temp_std + temp_mean

    # Also compute lapse rate (temp vs elevation correlation) on generated vs real
    dem = data["dem_m"][valid_mask]
    real_lapse_jan = float(np.polyfit(dem / 1000.0, winter_real.mean(axis=0)[valid_mask], 1)[0])
    gen_lapse_jan = float(np.polyfit(dem / 1000.0, gen_jan_c.mean(axis=0)[valid_mask], 1)[0])
    real_lapse_jul = float(np.polyfit(dem / 1000.0, summer_real.mean(axis=0)[valid_mask], 1)[0])
    gen_lapse_jul = float(np.polyfit(dem / 1000.0, gen_jul_c.mean(axis=0)[valid_mask], 1)[0])

    freqs, psd_real_w = radially_averaged_psd(winter_real[:64], valid_mask)
    _, psd_gen_w = radially_averaged_psd(gen_jan_c, valid_mask)
    _, psd_real_s = radially_averaged_psd(summer_real[:64], valid_mask)
    _, psd_gen_s = radially_averaged_psd(gen_jul_c, valid_mask)

    psd_err_w = psd_log_error(winter_real[:64], gen_jan_c, valid_mask)
    psd_err_s = psd_log_error(summer_real[:64], gen_jul_c, valid_mask)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)

    # Row 0: Winter real, Winter gen, Winter PSD
    im0 = axes[0, 0].imshow(
        np.where(valid_mask, winter_real[10], np.nan), cmap="RdBu_r", vmin=-18, vmax=12
    )
    axes[0, 0].set_title(f"Real Winter Day (mean={winter_real[:, valid_mask].mean():.1f}°C)")
    plt.colorbar(im0, ax=axes[0, 0], shrink=0.75)

    im1 = axes[0, 1].imshow(
        np.where(valid_mask, gen_jan_c[0], np.nan), cmap="RdBu_r", vmin=-18, vmax=12
    )
    axes[0, 1].set_title(f"FM Uncond Jan Sample (mean={gen_jan_c[:, valid_mask].mean():.1f}°C)")
    plt.colorbar(im1, ax=axes[0, 1], shrink=0.75)

    axes[0, 2].loglog(freqs[1:], psd_real_w[1:], label="Real Winter (Val)", linewidth=2)
    axes[0, 2].loglog(freqs[1:], psd_gen_w[1:], "--", label="FM Uncond Jan", linewidth=2)
    axes[0, 2].set_title(f"Winter PSD (log10 err={psd_err_w:.3f})")
    axes[0, 2].set_xlabel("Spatial frequency (cycles/pixel)")
    axes[0, 2].legend()

    # Row 1: Summer real, Summer gen, Summer PSD
    im2 = axes[1, 0].imshow(
        np.where(valid_mask, summer_real[15], np.nan), cmap="RdBu_r", vmin=0, vmax=30
    )
    axes[1, 0].set_title(f"Real Summer Day (mean={summer_real[:, valid_mask].mean():.1f}°C)")
    plt.colorbar(im2, ax=axes[1, 0], shrink=0.75)

    im3 = axes[1, 1].imshow(
        np.where(valid_mask, gen_jul_c[0], np.nan), cmap="RdBu_r", vmin=0, vmax=30
    )
    axes[1, 1].set_title(f"FM Uncond Jul Sample (mean={gen_jul_c[:, valid_mask].mean():.1f}°C)")
    plt.colorbar(im3, ax=axes[1, 1], shrink=0.75)

    axes[1, 2].loglog(freqs[1:], psd_real_s[1:], label="Real Summer (Val)", linewidth=2)
    axes[1, 2].loglog(freqs[1:], psd_gen_s[1:], "--", label="FM Uncond Jul", linewidth=2)
    axes[1, 2].set_title(f"Summer PSD (log10 err={psd_err_s:.3f})")
    axes[1, 2].set_xlabel("Spatial frequency (cycles/pixel)")
    axes[1, 2].legend()

    for ax in [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]]:
        ax.set_xticks([])
        ax.set_yticks([])

    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)

    audit = {
        "real_winter_mean_c": float(winter_real[:, valid_mask].mean()),
        "gen_jan_mean_c": float(gen_jan_c[:, valid_mask].mean()),
        "real_winter_std_c": float(winter_real[:, valid_mask].std()),
        "gen_jan_std_c": float(gen_jan_c[:, valid_mask].std()),
        "real_summer_mean_c": float(summer_real[:, valid_mask].mean()),
        "gen_jul_mean_c": float(gen_jul_c[:, valid_mask].mean()),
        "real_summer_std_c": float(summer_real[:, valid_mask].std()),
        "gen_jul_std_c": float(gen_jul_c[:, valid_mask].std()),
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
    parser.add_argument("--data-path", type=Path, default=Path("data/processed/tabsd_2km.npz"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["experiment"]["seed"]))
    device = get_device()
    print(f"Training {cfg['experiment']['name']} on device={device}")

    raw = np.load(args.data_path, allow_pickle=True)
    data = {k: raw[k] for k in raw.files}

    valid_mask = data["valid_mask"].astype(bool)
    temp_mean = float(data["temp_mean"])
    temp_std = float(data["temp_std"])
    terrain = data["terrain"].astype(np.float32)  # (C, H, W)

    train_ds = DailyFieldDataset(
        data["fields"], data["doy"], data["train_idx"], valid_mask, temp_mean, temp_std
    )
    val_ds = DailyFieldDataset(
        data["fields"], data["doy"], data["val_idx"], valid_mask, temp_mean, temp_std
    )

    batch_size = args.batch_size or int(cfg["training"]["batch_size"])
    epochs = args.epochs or int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["lr"])
    wd = float(cfg["training"]["weight_decay"])
    ema_decay = float(cfg["training"]["ema_decay"])
    grad_clip = float(cfg["training"]["grad_clip_norm"])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    mcfg = cfg["model"]
    use_cal = bool(mcfg.get("use_calendar_conditioning", True))
    model = TerrainConditionedUNet(
        in_channels=1,
        terrain_channels=terrain.shape[0],
        out_channels=1,
        base_channels=int(mcfg["base_channels"]),
        channel_mults=tuple(int(x) for x in mcfg["channel_mults"]),
        num_res_blocks=int(mcfg["num_res_blocks"]),
        patch_size=int(mcfg.get("patch_size", 1)),
        use_calendar_conditioning=use_cal,
        dropout=float(mcfg.get("dropout", 0.0)),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model parameters: {n_params / 1e6:.2f}M | Train days: {len(train_ds)} | Val days: {len(val_ds)}"
    )

    ema = ModelEMA(model, decay=ema_decay)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.05
    )

    terrain_t = torch.from_numpy(terrain[None, ...]).to(device)  # (1, C, H, W)
    mask_t = torch.from_numpy(valid_mask.astype(np.float32)[None, None, ...]).to(device)

    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = args.ckpt_dir / f"{cfg['experiment']['name']}_best.pt"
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

        # Evaluate EMA model every 5 epochs (and epoch 1 / last epoch)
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
                        "temp_mean": temp_mean,
                        "temp_std": temp_std,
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

    # Save training curve
    hist_path = args.outputs_dir / f"{cfg['experiment']['name']}_train_history.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Reload best EMA weights and run unconditional sample audit
    ckpt = torch.load(best_ckpt, map_location=device, weights_only=False)
    ema.ema.load_state_dict(ckpt["ema_state_dict"])
    audit = audit_unconditional_samples(
        ema_model=ema.ema,
        data=data,
        terrain_t=terrain_t,
        mask_t=mask_t,
        device=device,
        use_calendar=use_cal,
        out_fig=args.outputs_dir
        / "figures"
        / f"unconditional_audit_{cfg['experiment']['name']}.png",
        out_json=args.outputs_dir / f"unconditional_audit_{cfg['experiment']['name']}.json",
    )
    print("Unconditional audit:", json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
