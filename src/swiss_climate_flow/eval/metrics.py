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


def ensemble_crps(y_true: np.ndarray, samples: np.ndarray, fair: bool = True) -> np.ndarray:
    """Empirical CRPS for an ensemble of shape (K, ...), evaluated against y_true (...).

    With fair=True (default) the spread term uses 1 / (K (K - 1)) instead of 1 / K^2, so the
    score is an unbiased estimate of the CRPS of the distribution the members are drawn from
    (Ferro, 2014). This makes a K-member ensemble directly comparable with the closed-form
    Gaussian CRPS of the kriging baselines; fair=False penalizes small ensembles.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(samples, dtype=np.float64)
    k = s.shape[0]
    term1 = np.mean(np.abs(s - yt[None, ...]), axis=0)
    if k < 2:
        return term1
    # O(K log K) exact computation of 0.5 * sum_{i,j} |s_i - s_j| via sorted samples
    s_sorted = np.sort(s, axis=0)
    weights = (2.0 * np.arange(k, dtype=np.float64) - k + 1.0).reshape((k,) + (1,) * yt.ndim)
    half_pair_sum = np.sum(weights * s_sorted, axis=0)
    term2 = half_pair_sum / (k * (k - 1)) if fair else half_pair_sum / (k * k)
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


def ensemble_coverage(y_true: np.ndarray, samples: np.ndarray, level: float = 0.9) -> float:
    """Rank-based (PIT) central-interval coverage of an ensemble (K, ...), valid for any K.

    The rank of each observation among the K members places its PIT value in a cell of width
    1 / (K + 1) (wider when the observation ties with members, e.g. dry precipitation days).
    The score is the fraction of that cell inside [(1 - level) / 2, (1 + level) / 2], so a
    calibrated ensemble scores `level` in expectation. The naive empirical [5%, 95%] quantile
    interval does not: for a calibrated Gaussian ensemble it covers only ~72% at K = 8,
    ~78% at K = 12 and ~81% at K = 16, which understates ensemble calibration.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    s = np.asarray(samples, dtype=np.float64)
    k = s.shape[0]
    yt = yt.reshape(-1)
    s = s.reshape(k, -1)
    ok = np.isfinite(yt) & np.all(np.isfinite(s), axis=0)
    if not np.any(ok):
        return float("nan")
    yt, s = yt[ok], s[:, ok]
    n_below = np.sum(s < yt[None, :], axis=0)
    n_ties = np.sum(s == yt[None, :], axis=0)
    cell_lo = n_below / (k + 1.0)
    cell_hi = (n_below + n_ties + 1.0) / (k + 1.0)
    a, b = 0.5 * (1.0 - level), 0.5 * (1.0 + level)
    overlap = np.clip(np.minimum(cell_hi, b) - np.maximum(cell_lo, a), 0.0, None)
    return float(np.mean(overlap / (cell_hi - cell_lo)))


def ensemble_coverage_90(y_true: np.ndarray, samples: np.ndarray) -> float:
    """Rank-based 90% coverage of an ensemble (K, ...); see ensemble_coverage."""
    return ensemble_coverage(y_true, samples, level=0.9)


def spread_skill_ratio(
    y_true: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    ensemble_size: int | None = None,
) -> float:
    """Ratio of RMS predictive std (spread) to RMSE of predictive mean (skill). Ideal = 1.0.

    For a Gaussian predictive (kriging, Cond-UNet) leave ensemble_size=None. When mean and std
    come from a K-member ensemble (std computed with np.std, ddof=0), pass ensemble_size=K to
    apply the finite-ensemble factor sqrt((K + 1) / (K - 1)) (Fortin et al., 2014): without it a
    perfectly calibrated ensemble scores sqrt((K - 1) / (K + 1)), e.g. 0.92 at K = 12.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    mu = np.asarray(mean, dtype=np.float64).ravel()
    sig = np.asarray(std, dtype=np.float64).ravel()
    ok = np.isfinite(yt) & np.isfinite(mu) & np.isfinite(sig)
    if not np.any(ok):
        return float("nan")
    rmse = np.sqrt(np.mean((mu[ok] - yt[ok]) ** 2))
    spread = np.sqrt(np.mean(sig[ok] ** 2))
    if ensemble_size is not None and ensemble_size > 1:
        spread *= np.sqrt((ensemble_size + 1.0) / (ensemble_size - 1.0))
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


def precip_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold_mm: float = 1.0,
) -> dict[str, float]:
    """Compute Critical Success Index (CSI), F1, POD, FAR for daily precipitation exceedance."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    ok = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(ok):
        return {"csi": float("nan"), "f1": float("nan"), "pod": float("nan"), "far": float("nan")}
    obs_w = yt[ok] >= threshold_mm
    prd_w = yp[ok] >= threshold_mm
    tp = float(np.sum(obs_w & prd_w))
    fp = float(np.sum((~obs_w) & prd_w))
    fn = float(np.sum(obs_w & (~prd_w)))
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else float("nan")
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else float("nan")
    pod = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    far = fp / (tp + fp) if (tp + fp) > 0 else float("nan")
    return {"csi": csi, "f1": f1, "pod": pod, "far": far}


def precip_quantile_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compare extreme precipitation tail quantiles (95th and 99th percentiles)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    ok = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(ok):
        return {
            "q95_true": float("nan"),
            "q95_pred": float("nan"),
            "q99_true": float("nan"),
            "q99_pred": float("nan"),
            "q99_rel_err": float("nan"),
        }
    q95_t = float(np.percentile(yt[ok], 95))
    q95_p = float(np.percentile(yp[ok], 95))
    q99_t = float(np.percentile(yt[ok], 99))
    q99_p = float(np.percentile(yp[ok], 99))
    rel99 = float((q99_p - q99_t) / max(q99_t, 1e-6))
    return {
        "q95_true": q95_t,
        "q95_pred": q95_p,
        "q99_true": q99_t,
        "q99_pred": q99_p,
        "q99_rel_err": rel99,
    }


def paired_bootstrap_ci(
    vals_a: np.ndarray,
    vals_b: np.ndarray | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap mean and (1-alpha) CI for a metric array or paired difference (vals_a - vals_b)."""
    a = np.asarray(vals_a, dtype=np.float64).ravel()
    if vals_b is not None:
        b = np.asarray(vals_b, dtype=np.float64).ravel()
        ok = np.isfinite(a) & np.isfinite(b)
        diff = a[ok] - b[ok]
    else:
        diff = a[np.isfinite(a)]
    if diff.size == 0:
        return {"mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    boot_means = diff[idx].mean(axis=1)
    return {
        "mean": float(diff.mean()),
        "ci_lo": float(np.quantile(boot_means, alpha / 2.0)),
        "ci_hi": float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
        "n": int(diff.size),
    }
