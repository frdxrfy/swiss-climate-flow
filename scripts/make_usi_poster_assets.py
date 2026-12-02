"""Generate 3 column-tailored, USI-palette figures for the vertical A0 posterskill layout."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from swiss_climate_flow.data.dataset import ClimateDataset
from swiss_climate_flow.data.preprocessing import VALAIS_BBOX_LV95, lv95_to_1km_rowcol
from swiss_climate_flow.eval.plotting import (
    FigureStyle,
    annotate_bars,
    apply_publication_style,
    clean_map_axis,
    finalize_figure,
)
from swiss_climate_flow.eval.splits import build_standard_splits

# Disciplined USI Swiss Graphic Design palette (Charcoal + Informatics Gold + Slate + Muted Crimson)
USI = {
    "black": "#111111",
    "slate": "#2C4A6E",       # Deep Alpine Slate (proposed FM-FlowDPS)
    "gold": "#E6A817",        # Print-legible Informatics Gold accent (Elev-Adj / highlight)
    "gold_fill": "#FFCC52",   # Official USI Faculty of Informatics Pantone 121U
    "crimson": "#A63A3A",     # Muted Crimson (KED baseline)
    "gray": "#8A8A85",        # Neutral Gray (OK baseline)
    "teal": "#3D7A80",        # Muted Teal (PnP-Flow)
}


def _mask_bbox(mask: np.ndarray, pad: int = 3) -> tuple[int, int, int, int]:
    """Return tight (r0, r1, c0, c1) crop box around valid Swiss pixels."""
    ys, xs = np.where(mask)
    r0 = max(0, int(ys.min()) - pad)
    r1 = min(mask.shape[0], int(ys.max()) + pad + 1)
    c0 = max(0, int(xs.min()) - pad)
    c1 = min(mask.shape[1], int(xs.max()) + pad + 1)
    return r0, r1, c0, c1


def make_fig1_domain(ds1: ClimateDataset, out_dir: Path) -> None:
    """2-panel domain + elevation offset figure tailored to left column (aspect ~2.1:1)."""
    apply_publication_style(FigureStyle(font_size=15.5, axes_linewidth=2.0))
    fig, (ax_map, ax_hist) = plt.subplots(
        1, 2, figsize=(12.4, 5.7), gridspec_kw={"width_ratios": [1.5, 1.0]}, constrained_layout=True
    )

    r0, r1, c0, c1 = _mask_bbox(ds1.valid_mask)
    dem_plot = np.where(ds1.valid_mask, ds1.dem_m, np.nan)[r0:r1, c0:c1]
    im = ax_map.imshow(dem_plot, cmap="terrain", vmin=200, vmax=3800)

    df_st = ds1.stations_meta
    high = df_st["station_elev_m"].values > 1500.0
    sc = ds1.station_cols - c0
    sr = ds1.station_rows - r0
    ax_map.scatter(
        sc[~high], sr[~high],
        c=USI["black"], s=34, edgecolors="white", linewidths=0.8,
        label=f"Stations ≤ 1,500 m (n={int((~high).sum())})", zorder=4,
    )
    ax_map.scatter(
        sc[high], sr[high],
        c=USI["gold_fill"], marker="D", s=46, edgecolors=USI["black"], linewidths=0.9,
        label=f"Alpine > 1,500 m (n={int(high.sum())})", zorder=5,
    )

    e0, e1, n0, n1 = VALAIS_BBOX_LV95
    r_top, c_left = lv95_to_1km_rowcol(np.array([e0]), np.array([n1]))
    r_bot, c_right = lv95_to_1km_rowcol(np.array([e1]), np.array([n0]))
    rect = mpatches.Rectangle(
        (float(c_left[0]) - c0, float(r_top[0]) - r0),
        float(c_right[0] - c_left[0]),
        float(r_bot[0] - r_top[0]),
        fill=False, edgecolor=USI["black"], linestyle="--", linewidth=2.3,
        label="Valais hold-out block", zorder=6,
    )
    ax_map.add_patch(rect)
    ax_map.set_title("(a) 1 km Swiss Topography & 148 Stations", fontsize=15.5)
    clean_map_axis(ax_map)
    ax_map.legend(loc="lower right", fontsize=11.5, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D8D8D4")
    cb = fig.colorbar(im, ax=ax_map, shrink=0.84, pad=0.02)
    cb.set_label("Elevation (m a.s.l.)", fontsize=13)
    cb.ax.tick_params(labelsize=12)

    d1 = np.abs(df_st["elev_diff_1km_m"].values)
    d2 = np.abs(df_st["elev_diff_2km_m"].values)
    bins = np.linspace(0, 620, 16)
    ax_hist.hist(
        d2, bins=bins, alpha=0.45, color=USI["gray"], edgecolor=USI["black"], linewidth=1.2,
        label=f"2 km grid (mean = {d2.mean():.0f} m)",
    )
    ax_hist.hist(
        d1, bins=bins, alpha=0.88, color=USI["black"], edgecolor=USI["black"], linewidth=1.2,
        label=f"1 km grid (mean = {d1.mean():.0f} m)",
    )
    ax_hist.axvline(d1.mean(), color=USI["gold"], linestyle="--", linewidth=2.8)
    ax_hist.set_xlabel("|Station Elev. − Cell Elev.| (m)", fontsize=14)
    ax_hist.set_ylabel("Stations", fontsize=14)
    ax_hist.set_title("(b) Sub-Grid Elevation Offset", fontsize=15.5)
    ax_hist.legend(loc="upper right", fontsize=12.5)
    ax_hist.grid(axis="y", alpha=0.22)

    finalize_figure(fig, out_dir / "poster_fig1_domain", formats=("png",), dpi=300)


def make_fig2_winter_6panel(ds1: ClimateDataset, outputs_dir: Path, out_dir: Path) -> None:
    """Clean 2x3 flagship 1 km winter reconstruction figure tailored to right column (~1.85:1)."""
    krig = np.load(outputs_dir / "kriging_test_1km_examples.npz", allow_pickle=True)
    fm = np.load(outputs_dir / "fm_tabsd_1km_main_test_examples.npz", allow_pickle=True)
    day_indices = fm["day_indices"]
    dates = fm["dates"]
    vm = ds1.valid_mask
    r0, r1, c0, c1 = _mask_bbox(vm)
    obs_mask = build_standard_splits(ds1.stations_meta)["random_50_s0"]

    # Pick exact median winter day (2022-12-15)
    pos = int(np.where(dates == "2022-12-15")[0][0])
    d_idx = int(day_indices[pos])
    gt_full = np.where(vm, np.asarray(ds1.fields[d_idx], dtype=np.float32), np.nan)
    vmin, vmax = float(np.nanpercentile(gt_full, 2)), float(np.nanpercentile(gt_full, 98))

    ked_full = np.where(vm, krig["ked_mean"][pos], np.nan)
    fm_full = np.where(vm, fm["flow_dps_mean"][pos], np.nan)
    fm_std_full = np.where(vm, fm["flow_dps_std"][pos], np.nan)
    ked_rmse = float(np.sqrt(np.nanmean((ked_full - gt_full) ** 2)))
    fm_rmse = float(np.sqrt(np.nanmean((fm_full - gt_full) ** 2)))

    gt = gt_full[r0:r1, c0:c1]
    ked_m = ked_full[r0:r1, c0:c1]
    fm_m = fm_full[r0:r1, c0:c1]
    fm_std = fm_std_full[r0:r1, c0:c1]
    sc = ds1.station_cols - c0
    sr = ds1.station_rows - r0

    apply_publication_style(FigureStyle(font_size=15, axes_linewidth=2.0))
    fig, axes = plt.subplots(2, 3, figsize=(14.4, 7.6), constrained_layout=True)

    panels = [
        (gt, f"(a) Ground Truth 1 km ({dates[pos]})", "RdBu_r", vmin, vmax, True, "°C"),
        (ked_m, f"(b) KED w/ Elevation (RMSE = {ked_rmse:.2f} °C)", "RdBu_r", vmin, vmax, False, "°C"),
        (fm_m, f"(c) FM-FlowDPS Mean (RMSE = {fm_rmse:.2f} °C)", "RdBu_r", vmin, vmax, False, "°C"),
        (ked_m - gt, "(d) KED Error (Pred − Truth)", "coolwarm", -3.5, 3.5, False, "°C"),
        (fm_m - gt, "(e) FM-FlowDPS Error (Pred − Truth)", "coolwarm", -3.5, 3.5, False, "°C"),
        (fm_std, "(f) FM-FlowDPS Ensemble Std (K = 12)", "viridis", 0.0, float(np.nanpercentile(fm_std, 98)), False, "°C"),
    ]

    for ax, (arr, title, cmap, lo, hi, show_st, unit) in zip(axes.flat, panels):
        im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
        if show_st:
            ax.scatter(
                sc[obs_mask], sr[obs_mask],
                c=USI["gold_fill"], s=28, edgecolors=USI["black"], linewidths=0.7,
                label="Observed (50%)", zorder=4,
            )
            ax.scatter(
                sc[~obs_mask], sr[~obs_mask],
                c=USI["black"], marker="x", s=30, linewidths=1.4,
                label="Hidden (50%)", zorder=5,
            )
            ax.legend(loc="lower right", fontsize=11, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#D8D8D4")
        ax.set_title(title, fontsize=14.5)
        clean_map_axis(ax)
        cb = fig.colorbar(im, ax=ax, shrink=0.80, pad=0.02)
        cb.set_label(unit, fontsize=12.5)
        cb.ax.tick_params(labelsize=12)

    finalize_figure(fig, out_dir / "poster_fig2_winter_6panel", formats=("png",), dpi=300)


def make_fig3_benchmarks_2panel(outputs_dir: Path, out_dir: Path) -> None:
    """Clean 2-panel USI-palette benchmark figure tailored to right column (~2.3:1)."""
    df = pd.concat(
        [
            pd.read_csv(outputs_dir / "kriging_test_1km.csv"),
            pd.read_csv(outputs_dir / "fm_guidance_tabsd_1km_main_test.csv"),
        ],
        ignore_index=True,
    )
    df["split_group"] = df["split"].str.replace(r"_s\d+$", "", regex=True)

    apply_publication_style(FigureStyle(font_size=15.5, axes_linewidth=2.1))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.7), constrained_layout=True)

    # (a) Sparsity scaling (1 km Test Grid-Consistent)
    sub_gc = df[df["regime"] == "grid_consistent"]
    pcts = [20, 50, 80]
    for method, label, color, fmt, lw in [
        ("OK", "Ordinary Kriging (OK)", USI["gray"], "o--", 2.6),
        ("FM_PNP_FLOW", "FM + PnP-Flow", USI["teal"], "d-.", 2.6),
        ("KED", "KED (Elevation Drift)", USI["crimson"], "s-", 2.8),
        ("FM_FLOW_DPS", "FM + FlowDPS (Ours)", USI["black"], "^-", 3.4),
    ]:
        vals = [
            float(sub_gc[(sub_gc["split_group"] == f"random_{p}") & (sub_gc["method"] == method)]["station_rmse"].mean())
            for p in pcts
        ]
        ax1.plot(
            pcts, vals, fmt, color=color, lw=lw, markersize=9.5,
            markeredgecolor=USI["black"], markeredgewidth=1.0, label=label,
        )
    ax1.set_xlabel("Hidden Stations (%)", fontsize=14.5)
    ax1.set_ylabel("Held-Out Station RMSE (°C)", fontsize=14.5)
    ax1.set_title("(a) Sparsity Scaling (1 km Test)", fontsize=15.5)
    ax1.set_xticks(pcts)
    ax1.set_ylim(0, 4.7)
    ax1.grid(axis="y", alpha=0.22)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=12)

    # (b) Real SwissMetNet Stations (50% Hidden & High-Alt >1500m)
    sub_real = df[df["regime"] == "real_station"]
    groups = [("random_50", "Random 50%\n(Station RMSE)"), ("high_alt_1500m", "Alpine >1,500 m\n(Station RMSE)")]
    x = np.arange(len(groups))
    w = 0.25
    bar_specs = [
        ("KED", "KED Baseline", USI["crimson"], None),
        ("FM_FLOW_DPS", "FM-FlowDPS (Raw)", USI["slate"], None),
        ("FM_FLOW_DPS_ELEV", "FM-FlowDPS (Elev-Adj)", USI["gold_fill"], None),
    ]
    for j, (m, lbl, col, hatch) in enumerate(bar_specs):
        vals = [
            float(sub_real[(sub_real["split_group"] == sg) & (sub_real["method"] == m)]["station_rmse"].mean())
            for sg, _ in groups
        ]
        bars = ax2.bar(
            x + (j - 1) * w, vals, width=w, color=col, edgecolor=USI["black"],
            linewidth=1.6, hatch=hatch, label=lbl,
        )
        annotate_bars(ax2, bars, fmt="{:.2f}", fontsize=13, bold_indices={0, 1} if "ELEV" in m else None)

    ax2.set_xticks(x)
    ax2.set_xticklabels([g[1] for g in groups], fontsize=13.5)
    ax2.set_ylabel("Held-Out Real Station RMSE (°C)", fontsize=14.5)
    ax2.set_title("(b) Operational Real Stations (1 km Test)", fontsize=15.5)
    ax2.set_ylim(0, 3.15)
    ax2.grid(axis="y", alpha=0.22)
    ax2.legend(loc="upper left", fontsize=12)

    finalize_figure(fig, out_dir / "poster_fig3_benchmarks_2panel", formats=("png",), dpi=300)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ds1 = ClimateDataset.load(root / "data/processed", resolution_km=1)
    out_dir = root / "docs/poster"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_fig1_domain(ds1, out_dir)
    make_fig2_winter_6panel(ds1, root / "outputs", out_dir)
    make_fig3_benchmarks_2panel(root / "outputs", out_dir)
    print("Generated 3 tailored USI-palette poster figures in", out_dir)


if __name__ == "__main__":
    main()
