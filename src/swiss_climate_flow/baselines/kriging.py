"""Geostatistical baselines: Ordinary Kriging (OK) and Kriging with External Drift (KED/RK)."""

from __future__ import annotations

import warnings

import numpy as np
from pykrige.ok import OrdinaryKriging


def _fit_ok(
    x_km: np.ndarray,
    y_km: np.ndarray,
    z: np.ndarray,
    variogram_model: str = "spherical",
    nlags: int = 10,
) -> OrdinaryKriging:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return OrdinaryKriging(
            x_km.astype(np.float64),
            y_km.astype(np.float64),
            z.astype(np.float64),
            variogram_model=variogram_model,
            nlags=nlags,
            verbose=False,
            enable_plotting=False,
        )


def predict_ordinary_kriging(
    obs_east_m: np.ndarray,
    obs_north_m: np.ndarray,
    obs_values: np.ndarray,
    target_east_m: np.ndarray,
    target_north_m: np.ndarray,
    variogram_model: str = "spherical",
) -> tuple[np.ndarray, np.ndarray]:
    """Run Ordinary Kriging at arbitrary target (E, N) points. Returns (mean, std)."""
    ok = np.isfinite(obs_values)
    xe = obs_east_m[ok] / 1000.0
    yn = obs_north_m[ok] / 1000.0
    zv = obs_values[ok]

    tx = np.asarray(target_east_m, dtype=np.float64) / 1000.0
    ty = np.asarray(target_north_m, dtype=np.float64) / 1000.0
    orig_shape = tx.shape

    # Guard against near-constant day
    if len(zv) < 3 or np.std(zv) < 1e-6:
        mean = np.full(orig_shape, float(np.mean(zv)), dtype=np.float32)
        std = np.full(orig_shape, 1e-3, dtype=np.float32)
        return mean, std

    model = _fit_ok(xe, yn, zv, variogram_model=variogram_model)
    z_pred, ss_pred = model.execute("points", tx.ravel(), ty.ravel())
    mean = np.asarray(z_pred, dtype=np.float32).reshape(orig_shape)
    std = np.sqrt(np.maximum(np.asarray(ss_pred, dtype=np.float32), 1e-6)).reshape(orig_shape)
    return mean, std


def predict_ked(
    obs_east_m: np.ndarray,
    obs_north_m: np.ndarray,
    obs_elev_m: np.ndarray,
    obs_values: np.ndarray,
    target_east_m: np.ndarray,
    target_north_m: np.ndarray,
    target_elev_m: np.ndarray,
    variogram_model: str = "spherical",
    ridge_alpha: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Kriging with External Drift via Ridge-stabilized Regression Kriging (elevation + E + N).

    Fits linear drift m(E, N, z) = b0 + b1*E + b2*N + b3*z on observed stations, runs
    Ordinary Kriging on the residuals, and combines residual kriging variance with drift
    parameter uncertainty. Mathematically equivalent to KED under stationary residuals
    while remaining numerically stable even at 80% station hold-out.
    """
    ok = np.isfinite(obs_values) & np.isfinite(obs_elev_m)
    xe = obs_east_m[ok] / 1000.0
    yn = obs_north_m[ok] / 1000.0
    ze = obs_elev_m[ok] / 1000.0
    yv = obs_values[ok].astype(np.float64)

    tx = np.asarray(target_east_m, dtype=np.float64) / 1000.0
    ty = np.asarray(target_north_m, dtype=np.float64) / 1000.0
    tz = np.asarray(target_elev_m, dtype=np.float64) / 1000.0
    orig_shape = tx.shape

    # Center covariates for numerical conditioning
    ex_m, yn_m, ze_m = xe.mean(), yn.mean(), ze.mean()
    ex_s = max(float(xe.std()), 1.0)
    yn_s = max(float(yn.std()), 1.0)
    ze_s = max(float(ze.std()), 0.1)

    X_obs = np.column_stack(
        [np.ones_like(xe), (xe - ex_m) / ex_s, (yn - yn_m) / yn_s, (ze - ze_m) / ze_s]
    )
    X_tgt = np.column_stack(
        [
            np.ones(tx.size),
            (tx.ravel() - ex_m) / ex_s,
            (ty.ravel() - yn_m) / yn_s,
            (tz.ravel() - ze_m) / ze_s,
        ]
    )

    # Ridge-regularized OLS for external drift (do not penalize intercept)
    reg = np.diag([0.0, ridge_alpha, ridge_alpha, ridge_alpha])
    xtx_inv = np.linalg.inv(X_obs.T @ X_obs + reg)
    beta = xtx_inv @ (X_obs.T @ yv)
    residuals = yv - X_obs @ beta
    trend_tgt = X_tgt @ beta

    # Residual variance estimate for drift uncertainty
    dof = max(len(yv) - X_obs.shape[1], 1)
    sigma2_res = float(np.sum(residuals**2) / dof)
    drift_var = sigma2_res * np.sum((X_tgt @ xtx_inv) * X_tgt, axis=1)

    if len(residuals) < 3 or np.std(residuals) < 1e-6:
        mean = trend_tgt.astype(np.float32).reshape(orig_shape)
        std = np.sqrt(np.maximum(drift_var, 1e-6)).astype(np.float32).reshape(orig_shape)
        return mean, std

    model = _fit_ok(xe, yn, residuals, variogram_model=variogram_model)
    r_pred, r_ss = model.execute("points", tx.ravel(), ty.ravel())
    mean = (trend_tgt + np.asarray(r_pred, dtype=np.float64)).astype(np.float32).reshape(orig_shape)
    total_var = np.maximum(np.asarray(r_ss, dtype=np.float64), 1e-6) + np.maximum(drift_var, 0.0)
    std = np.sqrt(total_var).astype(np.float32).reshape(orig_shape)
    return mean, std
