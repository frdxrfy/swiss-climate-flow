"""Preprocessing utilities: LV95 grid geometry, terrain features, 2 km downsampling, SMN alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
import xarray as xr

# Raw TabsD 1 km LV95 grid (240 rows x 370 cols, North-up after flipping N axis)
RAW_H = 240
RAW_W = 370
E_MIN_CENTER = 2474500.0
N_MAX_CENTER = 1303500.0
GRID_STEP_M = 1000.0

# Symmetric padding to U-Net-friendly 256 x 384 (divisible by 32)
PAD_TOP = 8
PAD_BOTTOM = 8
PAD_LEFT = 7
PAD_RIGHT = 7
PAD_H_1KM = RAW_H + PAD_TOP + PAD_BOTTOM  # 256
PAD_W_1KM = RAW_W + PAD_LEFT + PAD_RIGHT  # 384
PAD_H_2KM = PAD_H_1KM // 2  # 128
PAD_W_2KM = PAD_W_1KM // 2  # 192

# Geographic region bounding boxes in LV95 (for spatial-block hold-out)
# Valais + Southern Alps block: E in [2560000, 2680000], N in [1085000, 1155000]
VALAIS_BBOX_LV95 = (2550000.0, 2685000.0, 1080000.0, 1155000.0)


def lv95_to_1km_rowcol(east: np.ndarray, north: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert LV95 (E, N) meters to continuous padded 1 km (row, col) pixel indices."""
    col = (np.asarray(east, dtype=np.float64) - E_MIN_CENTER) / GRID_STEP_M + PAD_LEFT
    row = (N_MAX_CENTER - np.asarray(north, dtype=np.float64)) / GRID_STEP_M + PAD_TOP
    return row, col


def rowcol_1km_to_2km(row_1km: np.ndarray, col_1km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert padded 1 km pixel coordinates to exact 2x2-averaged 2 km pixel coordinates."""
    return (np.asarray(row_1km, dtype=np.float64) - 0.5) / 2.0, (
        np.asarray(col_1km, dtype=np.float64) - 0.5
    ) / 2.0


def rowcol_to_lv95(
    row: np.ndarray, col: np.ndarray, resolution_km: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Convert padded (row, col) indices back to LV95 (E, N) meters."""
    if resolution_km == 2:
        row = np.asarray(row, dtype=np.float64) * 2.0 + 0.5
        col = np.asarray(col, dtype=np.float64) * 2.0 + 0.5
    east = (np.asarray(col, dtype=np.float64) - PAD_LEFT) * GRID_STEP_M + E_MIN_CENTER
    north = N_MAX_CENTER - (np.asarray(row, dtype=np.float64) - PAD_TOP) * GRID_STEP_M
    return east, north


def pad_grid(arr: np.ndarray, fill_value: float = np.nan) -> np.ndarray:
    """Pad (..., 240, 370) array symmetrically to (..., 256, 384)."""
    pad_width = [(0, 0)] * (arr.ndim - 2) + [(PAD_TOP, PAD_BOTTOM), (PAD_LEFT, PAD_RIGHT)]
    return np.pad(arr, pad_width, mode="constant", constant_values=fill_value)


def downsample_2x_masked(
    arr: np.ndarray,
    valid_mask_1km: np.ndarray,
    min_valid_subpixels: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Masked 2x2 average pooling from (..., 256, 384) to (..., 128, 192)."""
    *lead, h, w = arr.shape
    assert (h, w) == (PAD_H_1KM, PAD_W_1KM)
    m = valid_mask_1km.astype(np.float32)
    m_blocks = m.reshape(PAD_H_2KM, 2, PAD_W_2KM, 2)
    counts = m_blocks.sum(axis=(1, 3))  # (128, 192)
    mask_2km = counts >= min_valid_subpixels

    vals = np.where(valid_mask_1km, arr, 0.0)
    v_blocks = vals.reshape(*lead, PAD_H_2KM, 2, PAD_W_2KM, 2)
    sums = v_blocks.sum(axis=(-3, -1))
    denom = np.maximum(counts, 1.0)
    avg = sums / denom
    avg = np.where(mask_2km, avg, 0.0).astype(np.float32)
    return avg, mask_2km


def bilinear_sample_2d(field: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinearly sample a 2D (..., H, W) array at continuous (rows, cols) coordinates."""
    h, w = field.shape[-2], field.shape[-1]
    rows = np.asarray(rows, dtype=np.float64)
    cols = np.asarray(cols, dtype=np.float64)

    r0 = np.clip(np.floor(rows).astype(int), 0, h - 1)
    c0 = np.clip(np.floor(cols).astype(int), 0, w - 1)
    r1 = np.clip(r0 + 1, 0, h - 1)
    c1 = np.clip(c0 + 1, 0, w - 1)

    dr = (rows - r0).astype(np.float32)
    dc = (cols - c0).astype(np.float32)

    v00 = field[..., r0, c0]
    v01 = field[..., r0, c1]
    v10 = field[..., r1, c0]
    v11 = field[..., r1, c1]

    return (1 - dr) * (1 - dc) * v00 + (1 - dr) * dc * v01 + dr * (1 - dc) * v10 + dr * dc * v11


def compute_terrain_features(
    elev_m: np.ndarray,
    valid_mask: np.ndarray,
    pixel_size_m: float,
) -> tuple[np.ndarray, list[str], dict[str, float]]:
    """Build static terrain conditioning tensor (C, H, W) from raw elevation in meters."""
    h, w = elev_m.shape
    # Fill NaNs smoothly via nearest/median only for gradient computation at boundary
    elev_clean = elev_m.copy().astype(np.float32)
    med_elev = float(np.nanmedian(elev_clean[valid_mask]))
    elev_clean = np.where(np.isfinite(elev_clean), elev_clean, med_elev)

    # Spatial gradients in m per km
    dy, dx = np.gradient(elev_clean, pixel_size_m / 1000.0)
    slope = np.hypot(dx, dy)
    aspect = np.arctan2(dy, dx)
    flat = slope < 1e-3
    aspect_sin = np.where(flat, 0.0, np.sin(aspect))
    aspect_cos = np.where(flat, 0.0, np.cos(aspect))

    # Standardize elevation & slope using valid pixels only
    elev_mean = float(elev_clean[valid_mask].mean())
    elev_std = float(elev_clean[valid_mask].std() + 1e-6)
    slope_mean = float(slope[valid_mask].mean())
    slope_std = float(slope[valid_mask].std() + 1e-6)

    elev_norm = np.where(valid_mask, (elev_clean - elev_mean) / elev_std, 0.0)
    slope_norm = np.where(valid_mask, (slope - slope_mean) / slope_std, 0.0)
    aspect_sin = np.where(valid_mask, aspect_sin, 0.0)
    aspect_cos = np.where(valid_mask, aspect_cos, 0.0)

    # Normalized grid coordinates in [-1, 1]
    yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, h, dtype=np.float32),
        np.linspace(-1.0, 1.0, w, dtype=np.float32),
        indexing="ij",
    )

    features = np.stack(
        [
            elev_norm.astype(np.float32),
            slope_norm.astype(np.float32),
            aspect_sin.astype(np.float32),
            aspect_cos.astype(np.float32),
            xx,
            yy,
            valid_mask.astype(np.float32),
        ],
        axis=0,
    )
    names = ["elevation", "slope", "aspect_sin", "aspect_cos", "norm_x", "norm_y", "valid_mask"]
    stats = {
        "elev_mean_m": elev_mean,
        "elev_std_m": elev_std,
        "slope_mean_m_per_km": slope_mean,
        "slope_std_m_per_km": slope_std,
    }
    return features, names, stats


def load_dem_1km_padded(dem_path: Path) -> np.ndarray:
    """Load aligned 240x370 North-up DEM and pad to 256x384."""
    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float32)
    assert dem.shape == (RAW_H, RAW_W), f"Unexpected DEM shape {dem.shape}"
    return pad_grid(dem, fill_value=np.nan)


def load_tabsd_year(nc_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one yearly TabsD NetCDF, flipping N-axis to North-up and padding to 256x384."""
    with xr.open_dataset(nc_path) as ds:
        # TabsD N coordinate runs South->North; flip axis=1 so row 0 is North (1303500)
        n_vals = ds["N"].values
        arr = ds["TabsD"].values.astype(np.float32)
        if n_vals[0] < n_vals[-1]:
            arr = arr[:, ::-1, :].copy()
        dates = ds["time"].values.astype("datetime64[D]")
    return pad_grid(arr, fill_value=np.nan), dates


def load_rhiresd_year(nc_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load one yearly RhiresD NetCDF, aligned to exact TabsD (240x370) LV95 grid and padded."""
    with xr.open_dataset(nc_path) as ds:
        # RhiresD spans slightly wider N [1059500..1323500]; slice exact TabsD LV95 centers
        n_min = N_MAX_CENTER - (RAW_H - 1) * GRID_STEP_M  # 1064500.0
        e_max = E_MIN_CENTER + (RAW_W - 1) * GRID_STEP_M  # 2843500.0
        n_vals = ds["N"].values
        n_slice = slice(n_min, N_MAX_CENTER) if n_vals[0] < n_vals[-1] else slice(N_MAX_CENTER, n_min)
        sub = ds["RhiresD"].sel(N=n_slice, E=slice(E_MIN_CENTER, e_max))
        arr = sub.values.astype(np.float32)
        if sub["N"].values[0] < sub["N"].values[-1]:
            arr = arr[:, ::-1, :].copy()
        assert arr.shape[-2:] == (RAW_H, RAW_W), f"Unexpected sliced RhiresD shape {arr.shape}"
        arr = np.where(np.isfinite(arr), np.maximum(arr, 0.0), np.nan)
        dates = ds["time"].values.astype("datetime64[D]")
    return pad_grid(arr, fill_value=np.nan), dates
