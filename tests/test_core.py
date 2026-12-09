"""Unit tests for geometry, operators, splits, metrics, Kriging, U-Net, OT-CFM, and guidance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from swiss_climate_flow.baselines.kriging import predict_ked, predict_ordinary_kriging
from swiss_climate_flow.data.dataset import select_terrain_channels
from swiss_climate_flow.data.operators import BilinearStationOperator, estimate_daily_lapse_rate
from swiss_climate_flow.data.preprocessing import (
    PAD_H_2KM,
    PAD_W_2KM,
    bilinear_sample_2d,
    lv95_to_1km_rowcol,
    rowcol_1km_to_2km,
    rowcol_to_lv95,
)
from swiss_climate_flow.eval.metrics import (
    ensemble_coverage_90,
    ensemble_crps,
    gaussian_coverage_90,
    gaussian_crps,
    point_metrics,
    psd_log_error,
    spatial_gradient_metrics,
)
from swiss_climate_flow.eval.splits import build_standard_splits
from swiss_climate_flow.guidance.samplers import sample_flow_dps, sample_pnp_flow
from swiss_climate_flow.models.flow_matching import (
    doy_to_sincos,
    otcfm_masked_loss,
    sample_unconditional,
)
from swiss_climate_flow.models.unet import TerrainConditionedUNet


def test_lv95_roundtrip_and_linear_interpolation() -> None:
    east = np.array([2550123.0, 2680456.0, 2750789.0])
    north = np.array([1120345.0, 1210678.0, 1265432.0])
    r1, c1 = lv95_to_1km_rowcol(east, north)
    e_back, n_back = rowcol_to_lv95(r1, c1, resolution_km=1)
    assert np.allclose(east, e_back, atol=1e-4)
    assert np.allclose(north, n_back, atol=1e-4)

    r2, c2 = rowcol_1km_to_2km(r1, c1)
    e2_back, n2_back = rowcol_to_lv95(r2, c2, resolution_km=2)
    assert np.allclose(east, e2_back, atol=1e-4)
    assert np.allclose(north, n2_back, atol=1e-4)

    # Exact linear ramp f(E, N) = 2e-5 * (E - 2.6e6) - 3e-5 * (N - 1.2e6)
    rr, cc = np.meshgrid(np.arange(PAD_H_2KM), np.arange(PAD_W_2KM), indexing="ij")
    ee, nn = rowcol_to_lv95(rr, cc, resolution_km=2)
    field = (2e-5 * (ee - 2.6e6) - 3e-5 * (nn - 1.2e6)).astype(np.float32)
    sampled = bilinear_sample_2d(field, r2, c2)
    expected = 2e-5 * (east - 2.6e6) - 3e-5 * (north - 1.2e6)
    assert np.allclose(sampled, expected, atol=1e-4)


def test_bilinear_operator_adjoint_and_prox() -> None:
    h, w = 32, 48
    rng = np.random.default_rng(0)
    rows = rng.uniform(2.0, h - 3.0, size=20)
    cols = rng.uniform(2.0, w - 3.0, size=20)
    op = BilinearStationOperator(h, w, rows, cols)

    x = torch.randn(3, h, w)
    y = torch.randn(3, 20)
    lhs = (op.forward(x) * y).sum()
    rhs = (x * op.adjoint(y)).sum()
    assert torch.allclose(lhs, rhs, atol=1e-4)

    # Proximal step with tiny reg should nearly satisfy A x = y
    z = torch.randn(2, h, w)
    y_tgt = torch.randn(2, 20)
    x_prox = op.proximal_step(z, y_tgt, reg=1e-5)
    err = (op.forward(x_prox) - y_tgt).abs().max().item()
    assert err < 1e-3


def test_metrics_and_splits() -> None:
    rng = np.random.default_rng(1)
    y_true = rng.normal(10.0, 5.0, size=200)
    samples = y_true[None, :] + rng.normal(0.0, 1.0, size=(32, 200))
    mu = samples.mean(axis=0)
    sig = samples.std(axis=0)

    pm = point_metrics(y_true, mu)
    assert pm["rmse"] < 0.5 and pm["r2"] > 0.98
    assert np.mean(gaussian_crps(y_true, mu, sig)) > 0
    assert np.mean(ensemble_crps(y_true, samples)) > 0
    assert 0.7 <= gaussian_coverage_90(y_true, mu, sig) <= 1.0
    assert 0.7 <= ensemble_coverage_90(y_true, samples) <= 1.0

    mask = np.ones((32, 48), dtype=bool)
    f1 = rng.normal(0, 1, size=(4, 32, 48))
    assert psd_log_error(f1, f1, mask) < 1e-6
    gm = spatial_gradient_metrics(f1, f1, mask)
    assert gm["grad_rmse"] < 1e-6 and abs(gm["grad_ratio"] - 1.0) < 1e-6

    df = pd.DataFrame(
        {
            "east_lv95": rng.uniform(2500000, 2800000, 60),
            "north_lv95": rng.uniform(1090000, 1280000, 60),
            "station_elev_m": rng.uniform(300, 2600, 60),
        }
    )
    splits = build_standard_splits(df)
    assert "random_50_s0" in splits and "regional_valais" in splits and "high_alt_1500m" in splits


def test_kriging_recovers_elevation_lapse_rate() -> None:
    rng = np.random.default_rng(2)
    e = rng.uniform(2500000, 2800000, 60)
    n = rng.uniform(1100000, 1280000, 60)
    z = rng.uniform(300, 2500, 60)
    temp = 15.0 - 0.0065 * z + rng.normal(0, 0.2, 60)

    e_t = rng.uniform(2520000, 2780000, 15)
    n_t = rng.uniform(1120000, 1260000, 15)
    z_t = rng.uniform(400, 2400, 15)
    temp_t = 15.0 - 0.0065 * z_t

    ok_mu, ok_std = predict_ordinary_kriging(e, n, temp, e_t, n_t)
    ked_mu, ked_std = predict_ked(e, n, z, temp, e_t, n_t, z_t)
    assert np.all(np.isfinite(ok_mu)) and np.all(ok_std > 0)
    assert np.all(np.isfinite(ked_mu)) and np.all(ked_std > 0)
    # KED must drastically beat OK on pure elevation-driven signal
    assert point_metrics(temp_t, ked_mu)["rmse"] < 0.5 * point_metrics(temp_t, ok_mu)["rmse"]


def test_unet_otcfm_and_guidance_smoke() -> None:
    h, w = 32, 48
    model = TerrainConditionedUNet(
        in_channels=1,
        terrain_channels=7,
        base_channels=16,
        channel_mults=(1, 2, 2),
        num_res_blocks=1,
        patch_size=2,
        time_conditioned_refine=True,
    )
    terrain = torch.randn(1, 7, h, w)
    valid_mask = torch.ones(1, 1, h, w)
    x1 = torch.randn(4, 1, h, w)
    doy = doy_to_sincos(torch.tensor([15, 100, 200, 320]))

    loss = otcfm_masked_loss(model, x1, terrain, doy, valid_mask)
    assert torch.isfinite(loss)
    loss.backward()

    # Unconditional sampling
    u_samp = sample_unconditional(
        model, terrain, doy[:1], valid_mask, num_samples=2, num_steps=3, seed=0
    )
    assert u_samp.shape == (2, 1, h, w) and torch.all(torch.isfinite(u_samp))

    # Guided sampling (FlowDPS & PnP-Flow)
    op = BilinearStationOperator(h, w, np.array([5.5, 15.2, 24.7]), np.array([8.1, 22.4, 39.3]))
    y_obs = torch.tensor([0.5, -0.3, 1.1])
    s_dps = sample_flow_dps(
        model, op, y_obs, terrain, doy[:1], valid_mask, ensemble_size=2, num_steps=3, seed=0
    )
    s_pnp = sample_pnp_flow(
        model, op, y_obs, terrain, doy[:1], valid_mask, ensemble_size=2, num_steps=4, seed=0
    )
    assert s_dps.shape == (2, 1, h, w) and torch.all(torch.isfinite(s_dps))
    assert s_pnp.shape == (2, 1, h, w) and torch.all(torch.isfinite(s_pnp))


def test_lapse_rate_and_terrain_ablation_and_plotting(tmp_path) -> None:
    import matplotlib.pyplot as plt

    from swiss_climate_flow.eval.plotting import apply_publication_style, finalize_figure

    rng = np.random.default_rng(7)
    e = rng.uniform(2500000, 2800000, 50)
    n = rng.uniform(1100000, 1280000, 50)
    z = rng.uniform(300, 2600, 50)
    # Normal lapse rate (-6.5 C/km) plus horizontal gradient
    t_norm = 12.0 + 0.01 * ((e - 2.6e6) / 1000.0) - 6.5 * (z / 1000.0)
    est_norm = estimate_daily_lapse_rate(e, n, z, t_norm)
    assert abs(est_norm - (-6.5)) < 0.05

    # Winter temperature inversion (+2.5 C/km)
    t_inv = -4.0 + 2.5 * (z / 1000.0)
    est_inv = estimate_daily_lapse_rate(e, n, z, t_inv)
    assert abs(est_inv - 2.5) < 0.05

    # Terrain channel ablation
    ter = np.zeros((7, 16, 24), dtype=np.float32)
    names = ("elevation", "slope", "aspect_sin", "aspect_cos", "norm_x", "norm_y", "valid_mask")
    ter_nt, names_nt = select_terrain_channels(ter, names, ablation="no_terrain")
    assert ter_nt.shape == (3, 16, 24)
    assert names_nt == ("norm_x", "norm_y", "valid_mask")

    # Poster plotting export (PNG + vector PDF)
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [1, 2])
    saved = finalize_figure(fig, tmp_path / "test_fig", formats=("png", "pdf"), dpi=100)
    assert len(saved) == 2 and all(p.exists() and p.stat().st_size > 100 for p in saved)


def test_precip_metrics_bootstrap_and_cond_unet_splat() -> None:
    from swiss_climate_flow.baselines.cond_unet import splat_stations_to_grid
    from swiss_climate_flow.eval.metrics import (
        paired_bootstrap_ci,
        precip_binary_metrics,
        precip_quantile_metrics,
    )

    yt = np.array([0.0, 0.2, 1.5, 5.0, 12.0, 25.0, 0.0, 18.0])
    yp = np.array([0.1, 0.0, 1.2, 4.5, 11.0, 24.0, 0.0, 15.0])
    b1 = precip_binary_metrics(yt, yp, threshold_mm=1.0)
    b10 = precip_binary_metrics(yt, yp, threshold_mm=10.0)
    assert abs(b1["csi"] - 1.0) < 1e-6 and abs(b10["csi"] - 1.0) < 1e-6

    qm = precip_quantile_metrics(yt, yp)
    assert qm["q99_true"] > 20.0 and abs(qm["q99_rel_err"]) < 0.1

    a = np.array([0.8, 0.9, 0.85, 0.95, 0.88, 0.92])
    b = np.array([1.2, 1.3, 1.25, 1.35, 1.28, 1.32])
    ci = paired_bootstrap_ci(a, b, n_boot=500)
    assert ci["mean"] < -0.35 and ci["ci_hi"] < -0.3

    val_g, wt_g = splat_stations_to_grid(
        np.array([2.5, -1.0]), np.array([5.5, 10.0]), np.array([6.25, 12.0]), 16, 24
    )
    assert val_g.shape == (16, 24) and wt_g.shape == (16, 24)
    assert abs(val_g[10, 12] - (-1.0)) < 1e-5 and abs(wt_g[10, 12] - 1.0) < 1e-5
    assert abs(val_g[5, 6] - 2.5) < 1e-5 and wt_g[5, 6] > 0.0


def test_finite_ensemble_calibration_metrics_are_unbiased() -> None:
    """A calibrated K-member ensemble must score coverage ~0.90, SSR ~1, and Gaussian CRPS."""
    from swiss_climate_flow.eval.metrics import spread_skill_ratio

    rng = np.random.default_rng(7)
    n, k = 40_000, 12
    mu = rng.normal(0.0, 3.0, n)
    sig = rng.uniform(0.5, 2.0, n)
    y_true = mu + sig * rng.normal(size=n)
    samples = mu[None, :] + sig[None, :] * rng.normal(size=(k, n))

    # Naive [5%, 95%] quantiles of 12 members undercover a calibrated ensemble (~0.78)
    lo, hi = np.quantile(samples, 0.05, axis=0), np.quantile(samples, 0.95, axis=0)
    assert np.mean((y_true >= lo) & (y_true <= hi)) < 0.82
    assert abs(ensemble_coverage_90(y_true, samples) - 0.90) < 0.01

    ens_mean, ens_std = samples.mean(axis=0), samples.std(axis=0)
    assert spread_skill_ratio(y_true, ens_mean, ens_std) < 0.95
    assert abs(spread_skill_ratio(y_true, ens_mean, ens_std, ensemble_size=k) - 1.0) < 0.03

    crps_gauss = np.mean(gaussian_crps(y_true, mu, sig))
    assert abs(np.mean(ensemble_crps(y_true, samples)) - crps_gauss) / crps_gauss < 0.02
    assert np.mean(ensemble_crps(y_true, samples, fair=False)) > 1.05 * crps_gauss

    # Ties (e.g. dry days): observation equal to every member gets the uniform-PIT value
    assert abs(ensemble_coverage_90(np.zeros(4), np.zeros((k, 4))) - 0.90) < 1e-9


def test_tpi_and_ked_terrain_covariates_capture_valley_cold_pool() -> None:
    from swiss_climate_flow.baselines.terrain_covariates import (
        KedCovariateSpec,
        TerrainCovariateBuilder,
        smoothed_elevation,
    )

    # V-shaped valley along column 30 with linear slopes on both sides
    h, w = 40, 60
    cols_grid = np.tile(np.arange(w, dtype=float), (h, 1))
    dem = 500.0 + 40.0 * np.abs(cols_grid - 30.0)
    mask = np.ones((h, w), dtype=bool)
    tpi = dem - smoothed_elevation(dem, mask, radius_km=5)
    assert tpi[20, 30] < -100.0  # valley floor sits below its surroundings
    assert abs(tpi[20, 10]) < 1e-6  # planar slope has zero topographic position

    # Masked cells are excluded from the window mean instead of pulling it to zero
    half_mask = mask.copy()
    half_mask[:, :20] = False
    flat = np.where(half_mask, 1200.0, 0.0)
    assert np.allclose(smoothed_elevation(flat, half_mask, radius_km=5)[:, 20:], 1200.0)

    # Temperature with a lapse rate plus a valley cold pool proportional to TPI
    spec = KedCovariateSpec(tpi_radii_km=(5.0,))
    terrain = np.zeros((1, h, w), dtype=np.float32)
    builder = TerrainCovariateBuilder(terrain, ("elevation",), dem, mask, spec)
    rng = np.random.default_rng(3)
    rows = rng.uniform(2, h - 3, 120)
    cols = rng.uniform(2, w - 3, 120)
    from swiss_climate_flow.data.preprocessing import bilinear_sample_2d

    z = bilinear_sample_2d(dem, rows, cols)
    cov = builder(rows, cols, z)
    temp = 12.0 - 0.0065 * z + 0.03 * cov[:, 0] + rng.normal(0.0, 0.1, 120)
    east, north = cols * 1000.0, rows * 1000.0
    obs, hid = np.arange(120) < 80, np.arange(120) >= 80

    plain, _ = predict_ked(east[obs], north[obs], z[obs], temp[obs], east[hid], north[hid], z[hid])
    terr, _ = predict_ked(
        east[obs], north[obs], z[obs], temp[obs], east[hid], north[hid], z[hid],
        obs_extra=cov[obs], target_extra=cov[hid],
    )
    rmse_plain = np.sqrt(np.mean((plain - temp[hid]) ** 2))
    rmse_terr = np.sqrt(np.mean((terr - temp[hid]) ** 2))
    assert rmse_terr < 0.5 * rmse_plain
