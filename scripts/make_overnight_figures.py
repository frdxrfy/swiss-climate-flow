"""Generate publication & poster figures for 1 km RhiresD precipitation and 144-day TabsD benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swiss_climate_flow.data.dataset import ClimateDataset
from swiss_climate_flow.eval.plotting import (
    FigureStyle,
    annotate_bars,
    apply_publication_style,
    clean_map_axis,
    finalize_figure,
)
from swiss_climate_flow.eval.splits import build_standard_splits

USI = {
    "black": "#111111",
    "slate": "#2C4A6E",
    "gold": "#E6A817",
    "gold_fill": "#FFCC52",
    "crimson": "#A63A3A",
    "gray": "#8A8A85",
    "teal": "#3D7A80",
}


def _mask_bbox(mask: np.ndarray, pad: int = 3) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    return (
        max(0, int(ys.min()) - pad),
        min(mask.shape[0], int(ys.max()) + pad + 1),
        max(0, int(xs.min()) - pad),
        min(mask.shape[1], int(xs.max()) + pad + 1),
    )


def make_rhiresd_figures(root: Path) -> None:
    """Create poster Section 07 figure (1x3 storm) and full 6-panel fig8 (PNG + PDF)."""
    ds = ClimateDataset.load(root / "data/processed", resolution_km=1, target="RhiresD")
    ex = np.load(root / "outputs/rhiresd_1km_test_examples.npz", allow_pickle=True)
    df = pd.read_csv(root / "outputs/rhiresd_1km_test.csv")
    df["sg"] = df["split"].str.replace(r"_s\d+$", "", regex=True)

    vm = ds.valid_mask
    r0, r1, c0, c1 = _mask_bbox(vm)
    obs_mask = build_standard_splits(ds.stations_meta)["random_50_s0"]
    sc = ds.station_cols - c0
    sr = ds.station_rows - r0

    # Pick 2023-11-14 Alpine atmospheric river storm (max 97.7 mm; FM 5.49 vs OK 8.69 vs KED 11.95 mm!)
    s_idx = int(np.where(ex["storm_dates"] == "2023-11-14")[0][0])
    s_date = str(ex["storm_dates"][s_idx])
    gt_full = np.where(vm, ex["storm_gt"][s_idx], np.nan)
    ked_full = np.where(vm, ex["storm_ked"][s_idx], np.nan)
    ok_full = np.where(vm, ex["storm_ok"][s_idx], np.nan)
    fm_full = np.where(vm, ex["storm_fm_mean"][s_idx], np.nan)
    sd_full = np.where(vm, ex["storm_fm_std"][s_idx], np.nan)

    ked_rmse = float(np.sqrt(np.nanmean((ked_full - gt_full) ** 2)))
    ok_rmse = float(np.sqrt(np.nanmean((ok_full - gt_full) ** 2)))
    fm_rmse = float(np.sqrt(np.nanmean((fm_full - gt_full) ** 2)))
    vmax = float(np.nanpercentile(gt_full, 99.2))

    gt = gt_full[r0:r1, c0:c1]
    ked_m = ked_full[r0:r1, c0:c1]
    fm_m = fm_full[r0:r1, c0:c1]
    fm_sd = sd_full[r0:r1, c0:c1]

    # 1. Poster Section 07 compact 1x3 figure (aspect ~3.1:1 so it sits cleanly below mini table)
    apply_publication_style(FigureStyle(font_size=14.5, axes_linewidth=2.0))
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.35), constrained_layout=True)
    for ax, arr, title, show_st in [
        (axes[0], gt, f"(a) Ground Truth ({s_date})", True),
        (axes[1], ked_m, f"(b) KED log1p (RMSE = {ked_rmse:.2f} mm)", False),
        (axes[2], fm_m, f"(c) FM-FlowDPS (RMSE = {fm_rmse:.2f} mm)", False),
    ]:
        im = ax.imshow(arr, cmap="YlGnBu", vmin=0.0, vmax=vmax)
        if show_st:
            ax.scatter(
                sc[obs_mask], sr[obs_mask], c=USI["gold_fill"], s=22,
                edgecolors=USI["black"], linewidths=0.6, label="Obs (50%)", zorder=4,
            )
            ax.scatter(
                sc[~obs_mask], sr[~obs_mask], c=USI["crimson"], marker="x", s=24,
                linewidths=1.2, label="Hidden", zorder=5,
            )
            ax.legend(
                loc="lower right", fontsize=10.5, frameon=True,
                facecolor="white", framealpha=0.92, edgecolor="#D8D8D4",
            )
        ax.set_title(title, fontsize=14)
        clean_map_axis(ax)
        cb = fig.colorbar(im, ax=ax, shrink=0.80, pad=0.02)
        cb.set_label("mm/d", fontsize=11.5)
        cb.ax.tick_params(labelsize=11)

    finalize_figure(fig, root / "docs/poster/poster_fig4_rhiresd_section07", formats=("png",), dpi=300)

    # 2. Full 6-panel publication figure fig8_1km_rhiresd_precipitation (PNG + PDF)
    apply_publication_style(FigureStyle(font_size=12.5, axes_linewidth=1.8))
    fig8, ax8 = plt.subplots(2, 3, figsize=(15.5, 8.6), constrained_layout=True)

    # Top row: Ground Truth, KED log1p, FM-FlowDPS Mean
    for ax, arr, title, show_st in [
        (ax8[0, 0], gt, f"(a) Ground Truth 1 km ({s_date})", True),
        (ax8[0, 1], ked_m, f"(b) KED log1p (RMSE={ked_rmse:.2f} mm; OK={ok_rmse:.2f})", False),
        (ax8[0, 2], fm_m, f"(c) FM-FlowDPS Mean (RMSE={fm_rmse:.2f} mm, −54%)", False),
    ]:
        im = ax.imshow(arr, cmap="YlGnBu", vmin=0.0, vmax=vmax)
        if show_st:
            ax.scatter(sc[obs_mask], sr[obs_mask], c=USI["gold_fill"], s=18, edgecolors=USI["black"], linewidths=0.5, label="Observed (50%)", zorder=4)
            ax.scatter(sc[~obs_mask], sr[~obs_mask], c=USI["crimson"], marker="x", s=20, linewidths=1.1, label="Hidden (50%)", zorder=5)
            ax.legend(loc="lower right", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.92)
        ax.set_title(title, fontsize=12.5)
        clean_map_axis(ax)
        cb = fig8.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
        cb.set_label("mm/day", fontsize=10.5)

    # Bottom-left: Ensemble uncertainty std
    im_sd = ax8[1, 0].imshow(fm_sd, cmap="viridis", vmin=0.0, vmax=float(np.nanpercentile(fm_sd, 98)))
    ax8[1, 0].set_title("(d) FM-FlowDPS Ensemble Std (K = 12)", fontsize=12.5)
    clean_map_axis(ax8[1, 0])
    cb_sd = fig8.colorbar(im_sd, ax=ax8[1, 0], shrink=0.78, pad=0.02)
    cb_sd.set_label("mm/day", fontsize=10.5)

    # Bottom-middle: Heavy Rain CSI (>10 mm/day) across key splits
    csi_splits = [
        ("grid_consistent", "random_50", "Grid\nRand 50%"),
        ("grid_consistent", "regional_valais", "Grid\nValais"),
        ("grid_consistent", "high_alt_1500m", "Grid\nAlpine >1.5k"),
        ("real_station", "random_50", "Real SMN\nRand 50%"),
        ("real_station", "high_alt_1500m", "Real SMN\nAlpine >1.5k"),
    ]
    x = np.arange(len(csi_splits))
    w = 0.26
    for j, (m, lbl, col) in enumerate([
        ("OK_LOG1P", "OK (log1p)", USI["gray"]),
        ("KED_LOG1P", "KED (log1p)", USI["crimson"]),
        ("FM_FLOW_DPS", "FM-FlowDPS (Ours)", USI["gold_fill"]),
    ]):
        vals = [
            float(df[(df["regime"] == reg) & (df["sg"] == sg) & (df["method"] == m)]["station_csi_10mm"].mean())
            for reg, sg, _ in csi_splits
        ]
        bars = ax8[1, 1].bar(x + (j - 1) * w, vals, width=w, color=col, edgecolor=USI["black"], linewidth=1.3, label=lbl)
        if m == "FM_FLOW_DPS":
            annotate_bars(ax8[1, 1], bars, fmt="{:.2f}", fontsize=9.5, bold_indices=set(range(len(vals))))
    ax8[1, 1].set_xticks(x)
    ax8[1, 1].set_xticklabels([s[2] for s in csi_splits], fontsize=9.5)
    ax8[1, 1].set_ylabel("Heavy Rain CSI (>10 mm/day) ↑")
    ax8[1, 1].set_title("(e) Heavy Precipitation Skill (1 km Test)", fontsize=12.5)
    ax8[1, 1].set_ylim(0.0, 1.00)
    ax8[1, 1].grid(axis="y", alpha=0.22)
    ax8[1, 1].legend(loc="upper center", ncol=2, fontsize=9.2, frameon=True, facecolor="white", framealpha=0.92)

    # Bottom-right: Spatial PSD log10 error (lower is sharper/better)
    psd_splits = [
        ("grid_consistent", "random_50", "Grid\nRand 50%"),
        ("grid_consistent", "regional_valais", "Grid\nValais"),
        ("grid_consistent", "high_alt_1500m", "Grid\nAlpine >1.5k"),
        ("real_station", "random_50", "Real SMN\nRand 50%"),
    ]
    x2 = np.arange(len(psd_splits))
    for j, (m, lbl, col) in enumerate([
        ("OK_LOG1P", "OK (log1p)", USI["gray"]),
        ("KED_LOG1P", "KED (log1p)", USI["crimson"]),
        ("FM_FLOW_DPS", "FM-FlowDPS (Ours)", USI["slate"]),
    ]):
        vals = [
            float(df[(df["regime"] == reg) & (df["sg"] == sg) & (df["method"] == m)]["psd_log_err"].mean())
            for reg, sg, _ in psd_splits
        ]
        bars = ax8[1, 2].bar(x2 + (j - 1) * w, vals, width=w, color=col, edgecolor=USI["black"], linewidth=1.3, label=lbl)
        if m == "FM_FLOW_DPS":
            annotate_bars(ax8[1, 2], bars, fmt="{:.2f}", fontsize=9.5, bold_indices=set(range(len(vals))))
    ax8[1, 2].set_xticks(x2)
    ax8[1, 2].set_xticklabels([s[2] for s in psd_splits], fontsize=9.5)
    ax8[1, 2].set_ylabel("Spectral PSD log10 Error ↓")
    ax8[1, 2].set_title("(f) 1 km Spatial Spectrum Fidelity", fontsize=12.5)
    ax8[1, 2].set_ylim(0.0, 0.38)
    ax8[1, 2].grid(axis="y", alpha=0.22)
    ax8[1, 2].legend(loc="upper left", fontsize=9.5)

    finalize_figure(fig8, root / "docs/poster_figures/fig8_1km_rhiresd_precipitation", formats=("png", "pdf"), dpi=300)
    print("Generated RhiresD poster_fig4 and fig8 (PNG + PDF).")


def make_cond_unet_and_144d_figure(root: Path) -> None:
    """Create fig9 comparing OK, KED, Cond-UNet, and FM-FlowDPS on 144-day Test + PSD/SSR trade-off."""
    sum_path = root / "outputs/tabsd_1km_test_144d_summary.csv"
    boot_path = root / "outputs/tabsd_1km_test_144d_bootstrap.json"
    cond_36_path = root / "outputs/cond_unet_tabsd_test_1km.csv"
    fm_36_path = root / "outputs/fm_guidance_tabsd_1km_main_test.csv"
    if not sum_path.exists():
        print("144-day summary CSV not yet present; skipping fig9.")
        return

    df_s = pd.read_csv(sum_path)
    boot = json.loads(boot_path.read_text(encoding="utf-8"))
    df_c36 = pd.read_csv(cond_36_path)
    df_f36 = pd.read_csv(fm_36_path)

    apply_publication_style(FigureStyle(font_size=12.5, axes_linewidth=1.8))
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), constrained_layout=True)

    # (a) 144-day Test Station RMSE with 95% Bootstrap CI error bars across splits
    split_specs = [
        ("grid_consistent", "random_50_s0", "Grid\nRand 50%"),
        ("grid_consistent", "regional_valais", "Grid\nValais"),
        ("grid_consistent", "high_alt_1500m", "Grid\nAlpine >1.5k"),
        ("real_station", "random_50_s0", "Real SMN\nRand 50%"),
        ("real_station", "high_alt_1500m", "Real SMN\nAlpine >1.5k"),
    ]
    x = np.arange(len(split_specs))
    w = 0.26
    for j, (m_grid, m_real, lbl, col) in enumerate([
        ("KED", "KED", "KED (Elevation Drift)", USI["crimson"]),
        ("COND_UNET", "COND_UNET_ELEV", "Cond-UNet (Amortized)", USI["slate"]),
        ("FM_FLOW_DPS", "FM_FLOW_DPS_ELEV", "FM-FlowDPS (Zero-Shot)", USI["gold_fill"]),
    ]):
        means, err_lo, err_hi = [], [], []
        for reg, sp, _ in split_specs:
            m_use = m_real if reg == "real_station" else m_grid
            row = df_s[(df_s["regime"] == reg) & (df_s["split"] == sp) & (df_s["method"] == m_use)].iloc[0]
            mu = float(row["station_rmse_mean"])
            means.append(mu)
            err_lo.append(max(0.0, mu - float(row["station_rmse_ci_lo"])))
            err_hi.append(max(0.0, float(row["station_rmse_ci_hi"]) - mu))
        axes[0].bar(
            x + (j - 1) * w, means, width=w, color=col, edgecolor=USI["black"], linewidth=1.3,
            yerr=[err_lo, err_hi], capsize=3, error_kw={"elinewidth": 1.3, "ecolor": USI["black"]},
            label=lbl,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s[2] for s in split_specs], fontsize=9.5)
    axes[0].set_ylabel("Held-Out Station RMSE (°C, 95% CI)")
    axes[0].set_title("(a) 144-Day Untouched Test (2022–2024)", fontsize=12.5)
    axes[0].set_ylim(0, 2.75)
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].legend(loc="upper left", fontsize=9.5)

    # (b) Seasonal Breakdown on 144-day Grid Random 50% (DJF / MAM / JJA / SON)
    seasons = ["DJF", "MAM", "JJA", "SON"]
    s_data = boot["grid_consistent__random_50_s0"]["by_season_station_rmse"]
    xs = np.arange(len(seasons))
    for j, (key, lbl, col) in enumerate([
        ("KED", "KED", USI["crimson"]),
        ("COND_UNET", "Cond-UNet", USI["slate"]),
        ("FM_FLOW_DPS", "FM-FlowDPS", USI["gold_fill"]),
    ]):
        vals = [float(s_data[s][key]) for s in seasons]
        bars = axes[1].bar(xs + (j - 1) * w, vals, width=w, color=col, edgecolor=USI["black"], linewidth=1.3, label=lbl)
        if key in {"KED", "FM_FLOW_DPS"}:
            annotate_bars(axes[1], bars, fmt="{:.2f}", fontsize=9.2)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(["Winter\n(DJF)", "Spring\n(MAM)", "Summer\n(JJA)", "Autumn\n(SON)"], fontsize=10)
    axes[1].set_ylabel("Held-Out Station RMSE (°C)")
    axes[1].set_title("(b) Seasonal Breakdown (144 Days, 50% Hidden)", fontsize=12.5)
    axes[1].set_ylim(0, 1.85)
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].legend(loc="upper right", fontsize=9.5)

    # (c) Generative vs. Amortized OOD Trade-Off: Alpine >1,500 m Sharpness (PSD) & Calibration (|1-SSR|)
    cats = ["Grid Alpine\nPSD Err ↓", "Real Alpine\nPSD Err ↓", "Grid Alpine\n|1−SSR| ↓", "Real Alpine\n|1−SSR| ↓"]
    c_ga = df_c36[(df_c36["regime"] == "grid_consistent") & (df_c36["split"] == "high_alt_1500m") & (df_c36["method"] == "COND_UNET")]
    c_ra = df_c36[(df_c36["regime"] == "real_station") & (df_c36["split"] == "high_alt_1500m") & (df_c36["method"] == "COND_UNET_ELEV")]
    f_ga = df_f36[(df_f36["regime"] == "grid_consistent") & (df_f36["split"] == "high_alt_1500m") & (df_f36["method"] == "FM_FLOW_DPS")]
    f_ra = df_f36[(df_f36["regime"] == "real_station") & (df_f36["split"] == "high_alt_1500m") & (df_f36["method"] == "FM_FLOW_DPS_ELEV")]

    c_vals = [
        float(c_ga["psd_log_err"].mean()),
        float(c_ra["psd_log_err"].mean()),
        float(abs(1.0 - c_ga["station_ssr"].mean())),
        float(abs(1.0 - c_ra["station_ssr"].mean())),
    ]
    f_vals = [
        float(f_ga["psd_log_err"].mean()),
        float(f_ra["psd_log_err"].mean()),
        float(abs(1.0 - f_ga["station_ssr"].mean())),
        float(abs(1.0 - f_ra["station_ssr"].mean())),
    ]
    xc = np.arange(len(cats))
    w2 = 0.34
    b1 = axes[2].bar(xc - w2 / 2, c_vals, width=w2, color=USI["slate"], edgecolor=USI["black"], linewidth=1.3, label="Cond-UNet (Amortized)")
    b2 = axes[2].bar(xc + w2 / 2, f_vals, width=w2, color=USI["gold_fill"], edgecolor=USI["black"], linewidth=1.3, label="FM-FlowDPS (Zero-Shot)")
    annotate_bars(axes[2], b1, fmt="{:.2f}", fontsize=9.5)
    annotate_bars(axes[2], b2, fmt="{:.2f}", fontsize=9.5, bold_indices={0, 1, 2, 3})
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(cats, fontsize=9.5)
    axes[2].set_ylabel("Error / Miscalibration (Lower is Better) ↓")
    axes[2].set_title("(c) OOD Alpine Sharpness & Calibration", fontsize=12.5)
    axes[2].set_ylim(0, max(c_vals + f_vals) * 1.25)
    axes[2].grid(axis="y", alpha=0.22)
    axes[2].legend(loc="upper left", fontsize=9.5)

    finalize_figure(fig, root / "docs/poster_figures/fig9_cond_unet_and_144d_ci", formats=("png", "pdf"), dpi=300)
    print("Generated fig9_cond_unet_and_144d_ci (PNG + PDF).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RhiresD and 144-day benchmark figures.")
    parser.add_argument("--only-rhiresd", action="store_true")
    parser.add_argument("--only-144d", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if not args.only_144d:
        make_rhiresd_figures(root)
    if not args.only_rhiresd:
        make_cond_unet_and_144d_figure(root)


if __name__ == "__main__":
    main()
