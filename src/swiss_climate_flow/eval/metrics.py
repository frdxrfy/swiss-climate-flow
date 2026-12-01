"""Deterministic, probabilistic, and spatial-realism evaluation metrics."""

from __future__ import annotations

import numpy as np
from scipy.special import erf


def point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, Bias, and R^2 on finite pairs."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    ok = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(ok):
        return {"rmse": float("nan"), "mae": float("nan"), "bias": float("nan"), "r2": float("nan")}
    yt, yp = yt[ok], yp[ok]
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else float("nan")
    return {"rmse": rmse, "mae": mae, "bias": bias, "r2": r2}


def gaussian_crps(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Closed-form CRPS for Gaussian predictive distributions N(mean, std^2)."""
    yt = np.asarray(y_true, dtype=np.float64)
    mu = np.asarray(mean, dtype=np.float64)
    sig = np.maximum(np.asarray(std, dtype=np.float64), 1e-6)
    z = (yt - mu) / sig
    cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    return sig * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))


def ensemble_crps(y_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Empirical CRPS for an ensemble of shape (K, ...), evaluated against y_true (...)."""
    yt = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(samples, dtype=np.float64)
    k = s.shape[0]
    term1 = np.mean(np.abs(s - yt[None, ...]), axis=0)
    # O(K log K) exact computation of 0.5 / K^2 * sum_{i,j} |s_i - s_j| via sorted samples
    s_sorted = np.sort(s, axis=0)
    weights = (2.0 * np.arange(k, dtype=np.float64) - k + 1.0).reshape((k,) + (1,) * yt.ndim)
    term2 = np.sum(weights * s_sorted, axis=0) / (k * k)
    return term1 - term2


def gaussian_coverage_90(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Fraction of y_true falling inside the Gaussian 90% prediction interval (+/- 1.64485 sigma)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    mu = np.asarray(mean, dtype=np.float64).ravel()
    sig = np.maximum(np.asarray(std, dtype=np.float64).ravel(), 1e-6)
    ok = np.isfinite(yt) & np.isfinite(mu) & np.isfinite(sig)
    if not np.any(ok):
        return float("nan")
    return float(np.mean(np.abs(yt[ok] - mu[ok]) <= 1.6448536269514722 * sig[ok]))


def ensemble_coverage_90(y_true: np.ndarray, samples: np.ndarray) -> float:
    """Fraction of y_true falling inside empirical [5%, 95%] interval of ensemble (K, ...)."""
    yt = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(samples, dtype=np.float64)
    lo = np.quantile(s, 0.05, axis=0)
    hi = np.quantile(s, 0.95, axis=0)
    ok = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(ok):
        return float("nan")
    return float(np.mean((yt[ok] >= lo[ok]) & (yt[ok] <= hi[ok])))


def spread_skill_ratio(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    """Ratio of RMS predictive std (spread) to RMSE of predictive mean (skill). Ideal = 1.0."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    mu = np.asarray(mean, dtype=np.float64).ravel()
    sig = np.asarray(std, dtype=np.float64).ravel()
    ok = np.isfinite(yt) & np.isfinite(mu) & np.isfinite(sig)
    if not np.any(ok):
        return float("nan")
    rmse = np.sqrt(np.mean((mu[ok] - yt[ok]) ** 2))
    spread = np.sqrt(np.mean(sig[ok] ** 2))
    return float(spread / max(rmse, 1e-8))


def spatial_gradient_metrics(
    true_fields: np.ndarray,
    pred_fields: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float]:
    """Compare spatial gradient magnitudes inside interior valid pixels to detect over-smoothing."""
    # Interior mask where 4-neighbors are valid
    interior = valid_mask.copy()
    interior[0, :] = interior[-1, :] = interior[:, 0] = interior[:, -1] = False
    interior &= (
        np.roll(valid_mask, 1, axis=0)
        & np.roll(valid_mask, -1, axis=0)
        & np.roll(valid_mask, 1, axis=1)
        & np.roll(valid_mask, -1, axis=1)
    )
    gt_y, gt_x = np.gradient(true_fields, axis=(-2, -1))
    pr_y, pr_x = np.gradient(pred_fields, axis=(-2, -1))
    gt_mag = np.hypot(gt_x, gt_y)[..., interior]
    pr_mag = np.hypot(pr_x, pr_y)[..., interior]
    return {
        "grad_rmse": float(np.sqrt(np.mean((pr_mag - gt_mag) ** 2))),
        "grad_ratio": float(np.mean(pr_mag) / max(float(np.mean(gt_mag)), 1e-8)),
    }


def radially_averaged_psd(
    fields: np.ndarray,
    valid_mask: np.ndarray,
    n_bins: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute radially averaged 2D power spectral density over the valid Swiss domain.

    Accepts fields of shape (H, W) or (N, H, W). Removes per-field mean over valid pixels,
    zeros outside valid_mask, computes 2D FFT power, and averages in radial frequency shells.
    """
    arr = np.asarray(fields, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    h, w = arr.shape[-2], arr.shape[-1]
    m = valid_mask.astype(bool)

    means = arr[:, m].mean(axis=1, keepdims=True)  # (N, 1)
    centered = np.zeros_like(arr)
    centered[:, m] = arr[:, m] - means

    fft2 = np.fft.rfft2(centered, norm="ortho")
    power = np.mean(np.abs(fft2) ** 2, axis=0)  # (H, W//2 + 1)

    fy = np.fft.fftfreq(h)
    fx = np.fft.rfftfreq(w)
    freq_r = np.hypot(fy[:, None], fx[None, :])

    max_f = 0.5
    edges = np.linspace(0.0, max_f, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    psd = np.zeros(n_bins, dtype=np.float64)
    for i in range(n_bins):
        sel = (freq_r >= edges[i]) & (freq_r < edges[i + 1])
        psd[i] = float(power[sel].mean()) if np.any(sel) else np.nan
    return centers, psd


def psd_log_error(
    true_fields: np.ndarray,
    pred_fields: np.ndarray,
    valid_mask: np.ndarray,
    n_bins: int = 32,
) -> float:
    """Mean absolute log10 spectral power error across radial frequency bins."""
    _, psd_true = radially_averaged_psd(true_fields, valid_mask, n_bins=n_bins)
    _, psd_pred = radially_averaged_psd(pred_fields, valid_mask, n_bins=n_bins)
    ok = np.isfinite(psd_true) & np.isfinite(psd_pred) & (psd_true > 1e-12) & (psd_pred > 1e-12)
    return float(np.mean(np.abs(np.log10(psd_pred[ok]) - np.log10(psd_true[ok]))))
