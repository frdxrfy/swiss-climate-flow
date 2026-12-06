"""Supervised Conditional U-Net baseline utilities (bilinear station splatting & batched inference)."""

from __future__ import annotations

import numpy as np
import torch

from swiss_climate_flow.data.dataset import ClimateDataset
from swiss_climate_flow.data.operators import estimate_daily_lapse_rate
from swiss_climate_flow.models.flow_matching import doy_to_sincos
from swiss_climate_flow.models.unet import TerrainConditionedUNet


def splat_stations_to_grid(
    values: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bilinearly splat sparse station values and density mask onto a 2D grid (ConvCNP-style)."""
    val_grid = np.zeros((height, width), dtype=np.float32)
    wt_grid = np.zeros((height, width), dtype=np.float32)
    if len(values) == 0:
        return val_grid, wt_grid

    r0 = np.clip(np.floor(rows).astype(int), 0, height - 1)
    c0 = np.clip(np.floor(cols).astype(int), 0, width - 1)
    r1 = np.clip(r0 + 1, 0, height - 1)
    c1 = np.clip(c0 + 1, 0, width - 1)
    dr = (rows - r0).astype(np.float32)
    dc = (cols - c0).astype(np.float32)

    w00 = (1.0 - dr) * (1.0 - dc)
    w01 = (1.0 - dr) * dc
    w10 = dr * (1.0 - dc)
    w11 = dr * dc

    vals = values.astype(np.float32)
    for rr, cc, ww in ((r0, c0, w00), (r0, c1, w01), (r1, c0, w10), (r1, c1, w11)):
        np.add.at(val_grid, (rr, cc), vals * ww)
        np.add.at(wt_grid, (rr, cc), ww)

    norm_val = np.where(wt_grid > 1e-6, val_grid / np.maximum(wt_grid, 1e-6), 0.0)
    return norm_val.astype(np.float32), np.clip(wt_grid, 0.0, 1.0).astype(np.float32)


def build_cond_unet(terrain_channels: int = 7) -> TerrainConditionedUNet:
    """Amortized 1 km Conditional U-Net matching the 11.3M Patch4 OT-CFM backbone capacity."""
    return TerrainConditionedUNet(
        in_channels=2,
        terrain_channels=terrain_channels,
        out_channels=2,
        base_channels=64,
        channel_mults=(1, 2, 4),
        num_res_blocks=1,
        patch_size=4,
        use_calendar_conditioning=True,
        time_conditioned_refine=False,
        dropout=0.0,
    )


@torch.no_grad()
def predict_cond_unet_days(
    model: torch.nn.Module,
    ds: ClimateDataset,
    day_indices: np.ndarray,
    terrain_t: torch.Tensor,
    obs_matrix: np.ndarray,
    obs_mask: np.ndarray,
    device: torch.device,
    elev_adjust: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-pass batched Conditional U-Net inference returning (mean, std) grids."""
    model.eval()
    st_r, st_c = ds.station_rows, ds.station_cols
    st_e = ds.stations_meta["east_lv95"].values
    st_n = ds.stations_meta["north_lv95"].values
    st_elev = ds.stations_meta["station_elev_m"].values
    elev_diff_km = ds.station_elev_diff_m / 1000.0

    cond_list = []
    doy_list = []
    for i, d_idx in enumerate(day_indices):
        y_raw = obs_matrix[i, obs_mask]
        ok = np.isfinite(y_raw)
        if elev_adjust:
            lapse = estimate_daily_lapse_rate(
                st_e[obs_mask], st_n[obs_mask], st_elev[obs_mask], y_raw
            )
            y_grid = y_raw[ok] - lapse * elev_diff_km[obs_mask][ok]
        else:
            y_grid = y_raw[ok]
        y_norm = (y_grid - ds.temp_mean) / ds.temp_std
        val_g, wt_g = splat_stations_to_grid(
            y_norm, st_r[obs_mask][ok], st_c[obs_mask][ok], ds.height, ds.width
        )
        cond_list.append(np.stack([val_g, wt_g], axis=0))
        doy_list.append(int(ds.doy[d_idx]))

    cond_all = torch.from_numpy(np.stack(cond_list, axis=0))
    doy_all = torch.tensor(doy_list, dtype=torch.long)

    means, stds = [], []
    bs = 16
    for s in range(0, len(day_indices), bs):
        xb = cond_all[s : s + bs].to(device)
        db = doy_to_sincos(doy_all[s : s + bs].to(device))
        tb = torch.ones((xb.shape[0],), device=device, dtype=xb.dtype)
        out = model(xb, tb, terrain_t, db)
        mu_c = out[:, 0].cpu().numpy() * ds.temp_std + ds.temp_mean
        sd_c = torch.exp(out[:, 1].clamp(min=-3.5, max=1.5)).cpu().numpy() * ds.temp_std
        means.append(mu_c)
        stds.append(sd_c)

    mean_grids = np.concatenate(means, axis=0)
    std_grids = np.concatenate(stds, axis=0)
    vm = ds.valid_mask
    mean_grids[:, ~vm] = 0.0
    std_grids[:, ~vm] = 0.0
    return mean_grids.astype(np.float32), std_grids.astype(np.float32)
