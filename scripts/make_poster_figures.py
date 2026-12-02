"""Generate poster-ready publication figures (PDF + 300 DPI PNG) in figures4papers house style."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter

from swiss_climate_flow.data.dataset import ClimateDataset
from swiss_climate_flow.data.preprocessing import VALAIS_BBOX_LV95, lv95_to_1km_rowcol
from swiss_climate_flow.eval.metrics import radially_averaged_psd
from swiss_climate_flow.eval.plotting import (
    METHOD_COLORS,
    METHOD_LABELS,
    PALETTE,
    FigureStyle,
    annotate_bars,
    apply_publication_style,
    clean_map_axis,
    finalize_figure,
)
from swiss_climate_flow.eval.splits import build_standard_splits


def _format_psd_xaxis(ax: plt.Axes) -> None:
    """Use crisp non-overlapping plain frequency ticks on log-log PSD axes."""
    ticks = [0.03, 0.05, 0.1, 0.2, 0.4]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticklabels([f"{t:g}" for t in ticks])


def fig1_domain_and_stations(ds1: ClimateDataset, out_dir: Path) -> None:
    """Fig 1: 1 km Swiss DEM + 148 SwissMetNet stations + 1 km vs 2 km elevation mismatch."""
    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.2))
    fig, (ax_map, ax_hist) = plt.subplots(
        1,
        2,
        figsize=(15.0, 5.4),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
        constrained_layout=True,
    )

    dem_plot = np.where(ds1.valid_mask, ds1.dem_m, np.nan)
    im = ax_map.imshow(dem_plot, cmap="terrain", vmin=200, vmax=3800)

    df_st = ds1.stations_meta
    high = df_st["station_elev_m"].values > 1500.0
    ax_map.scatter(
        ds1.station_cols[~high],
        ds1.station_rows[~high],
        c=PALETTE["blue_main"],
        s=34,
        edgecolors="white",
        linewidths=0.7,
        label=f"Stations ≤ 1500 m (n={int((~high).sum())})",
        zorder=4,
    )
    ax_map.scatter(
        ds1.station_cols[high],
        ds1.station_rows[high],
        c=PALETTE["red_strong"],
        marker="D",
        s=40,
        edgecolors="white",
        linewidths=0.7,
        label=f"Alpine stations > 1500 m (n={int(high.sum())})",
        zorder=5,
    )

    # Draw Valais regional hold-out block
    e0, e1, n0, n1 = VALAIS_BBOX_LV95
    r_top, c_left = lv95_to_1km_rowcol(np.array([e0]), np.array([n1]))
    r_bot, c_right = lv95_to_1km_rowcol(np.array([e1]), np.array([n0]))
    rect = mpatches.Rectangle(
        (float(c_left[0]), float(r_top[0])),
        float(c_right[0] - c_left[0]),
        float(r_bot[0] - r_top[0]),
        fill=False,
        edgecolor=PALETTE["ink"],
        linestyle="--",
        linewidth=2.0,
        label="Valais hold-out block",
        zorder=6,
    )
    ax_map.add_patch(rect)
    ax_map.set_title("(a) 1 km Swiss Topography & SwissMetNet Network (N = 148)")
    clean_map_axis(ax_map)
    ax_map.legend(
        loc="lower right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none"
    )
    cb = fig.colorbar(im, ax=ax_map, shrink=0.84, pad=0.02)
    cb.set_label("Elevation (m a.s.l.)", fontweight="bold")

    # Right panel: Station-vs-Grid elevation offset at 1 km vs 2 km
    d1 = np.abs(df_st["elev_diff_1km_m"].values)
    d2 = np.abs(df_st["elev_diff_2km_m"].values)
    bins = np.linspace(0, 650, 18)
    ax_hist.hist(
        d2,
        bins=bins,
        alpha=0.55,
        color=PALETTE["neutral_dark"],
        edgecolor="black",
        linewidth=1.2,
        label=f"2 km grid (mean = {d2.mean():.0f} m)",
    )
    ax_hist.hist(
        d1,
        bins=bins,
        alpha=0.82,
        color=PALETTE["blue_main"],
        edgecolor="black",
        linewidth=1.2,
        label=f"1 km grid (mean = {d1.mean():.0f} m)",
    )
    ax_hist.axvline(d1.mean(), color=PALETTE["blue_main"], linestyle="--", linewidth=2.2)
    ax_hist.axvline(d2.mean(), color=PALETTE["neutral_dark"], linestyle=":", linewidth=2.2)
    ax_hist.set_xlabel("|Station Elevation − Grid Cell Elevation| (m)")
    ax_hist.set_ylabel("Number of Stations")
    ax_hist.set_title("(b) Sub-Grid Elevation Offset: 1 km vs. 2 km")
    ax_hist.legend(loc="upper right")
    ax_hist.grid(axis="y", alpha=0.25)

    finalize_figure(fig, out_dir / "fig1_swiss_domain_and_stations")


def fig2_unconditional_prior(ds1: ClimateDataset, outputs_dir: Path, out_dir: Path) -> None:
    """Fig 2: 1 km unconditional Flow Matching prior visual + spectral audit."""
    samp_path = outputs_dir / "unconditional_samples_tabsd_1km_main.npz"
    audit_path = outputs_dir / "unconditional_audit_tabsd_1km_main.json"
    if not samp_path.exists() or not audit_path.exists():
        print("Skipping fig2 (1 km unconditional samples not found).")
        return

    s = np.load(samp_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    vm = ds1.valid_mask

    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.2))
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.6), constrained_layout=True)

    map_specs = [
        (
            axes[0, 0],
            s["winter_real"],
            -18,
            12,
            f"(a) Real 1 km Winter Day\n(lapse = {audit['real_lapse_jan_c_per_km']:.2f} °C/km)",
        ),
        (
            axes[0, 1],
            s["gen_jan"][0],
            -18,
            12,
            f"(b) FM Unconditional Jan Sample\n(lapse = {audit['gen_lapse_jan_c_per_km']:.2f} °C/km)",
        ),
        (
            axes[1, 0],
            s["summer_real"],
            0,
            30,
            f"(d) Real 1 km Summer Day\n(lapse = {audit['real_lapse_jul_c_per_km']:.2f} °C/km)",
        ),
        (
            axes[1, 1],
            s["gen_jul"][0],
            0,
            30,
            f"(e) FM Unconditional Jul Sample\n(lapse = {audit['gen_lapse_jul_c_per_km']:.2f} °C/km)",
        ),
    ]
    for ax, arr, lo, hi, title in map_specs:
        im = ax.imshow(np.where(vm, arr, np.nan), cmap="RdBu_r", vmin=lo, vmax=hi)
        ax.set_title(title)
        clean_map_axis(ax)
        cb = fig.colorbar(im, ax=ax, shrink=0.78, pad=0.02)
        cb.set_label("°C")

    freqs = s["freqs"]
    axes[0, 2].loglog(
        freqs[1:], s["psd_real_w"][1:], color=PALETTE["ink"], lw=2.8, label="Real Winter (Val)"
    )
    axes[0, 2].loglog(
        freqs[1:],
        s["psd_gen_w"][1:],
        "--",
        color=PALETTE["blue_main"],
        lw=2.6,
        label="FM Uncond Jan",
    )
    axes[0, 2].set_title(f"(c) Winter Spectrum (log10 err = {audit['psd_log_err_winter']:.3f})")
    axes[0, 2].set_xlabel("Spatial Frequency (cycles / km)")
    axes[0, 2].set_ylabel("Radially Averaged PSD")
    _format_psd_xaxis(axes[0, 2])
    axes[0, 2].legend()
    axes[0, 2].grid(alpha=0.25, which="both")

    axes[1, 2].loglog(
        freqs[1:], s["psd_real_s"][1:], color=PALETTE["ink"], lw=2.8, label="Real Summer (Val)"
    )
    axes[1, 2].loglog(
        freqs[1:],
        s["psd_gen_s"][1:],
        "--",
        color=PALETTE["blue_main"],
        lw=2.6,
        label="FM Uncond Jul",
    )
    axes[1, 2].set_title(f"(f) Summer Spectrum (log10 err = {audit['psd_log_err_summer']:.3f})")
    axes[1, 2].set_xlabel("Spatial Frequency (cycles / km)")
    axes[1, 2].set_ylabel("Radially Averaged PSD")
    _format_psd_xaxis(axes[1, 2])
    axes[1, 2].legend()
    axes[1, 2].grid(alpha=0.25, which="both")

    finalize_figure(fig, out_dir / "fig2_1km_unconditional_prior")


def fig3_4_spatial_reconstructions(
    ds1: ClimateDataset, outputs_dir: Path, out_dir: Path, eval_split: str = "test"
) -> None:
    """Figs 3 & 4: 1 km winter and summer 8-panel poster spatial comparisons."""
    krig_p = outputs_dir / f"kriging_{eval_split}_1km_examples.npz"
    fm_p = outputs_dir / f"fm_tabsd_1km_main_{eval_split}_examples.npz"
    if not krig_p.exists() or not fm_p.exists():
        print(f"Skipping figs 3-4 (missing {eval_split} 1 km examples).")
        return

    krig = np.load(krig_p, allow_pickle=True)
    fm = np.load(fm_p, allow_pickle=True)
    day_indices = fm["day_indices"]
    dates = fm["dates"]
    dt_sel = pd.to_datetime(dates)
    splits = build_standard_splits(ds1.stations_meta)
    obs_mask = splits["random_50_s0"]
    vm = ds1.valid_mask

    # Pick representative median-gap DJF winter and JJA summer Test days (no outlier cherry-picking)
    k_ens = int(fm["flow_dps_hid_samples"].shape[0]) if "flow_dps_hid_samples" in fm.files else 12

    def _pick_representative(months: list[int]) -> int:
        cands = np.where(np.isin(dt_sel.month, months))[0]
        gaps = []
        for p in cands:
            gt_p = np.asarray(ds1.fields[int(day_indices[p])], dtype=np.float32)[vm]
            ked_r = float(np.sqrt(np.mean((krig["ked_mean"][p][vm] - gt_p) ** 2)))
            fm_r = float(np.sqrt(np.mean((fm["flow_dps_mean"][p][vm] - gt_p) ** 2)))
            gaps.append((ked_r - fm_r, int(p)))
        gaps.sort(key=lambda x: x[0])
        return gaps[len(gaps) // 2][1]

    win_pos = _pick_representative([12, 1, 2])
    sum_pos = _pick_representative([6, 7, 8])

    apply_publication_style(FigureStyle(font_size=13, axes_linewidth=2.0))

    for fig_name, tag_label, pos in [
        ("fig3_1km_winter_reconstruction", "Winter", win_pos),
        ("fig4_1km_summer_reconstruction", "Summer", sum_pos),
    ]:
        d_idx = int(day_indices[pos])
        gt = np.where(vm, np.asarray(ds1.fields[d_idx], dtype=np.float32), np.nan)
        vmin, vmax = float(np.nanpercentile(gt, 2)), float(np.nanpercentile(gt, 98))

        ok_m = np.where(vm, krig["ok_mean"][pos], np.nan)
        ked_m = np.where(vm, krig["ked_mean"][pos], np.nan)
        fm_m = np.where(vm, fm["flow_dps_mean"][pos], np.nan)
        fm_s0 = np.where(vm, fm["flow_dps_sample0"][pos], np.nan)
        fm_std = np.where(vm, fm["flow_dps_std"][pos], np.nan)

        ok_rmse = float(np.sqrt(np.nanmean((ok_m - gt) ** 2)))
        ked_rmse = float(np.sqrt(np.nanmean((ked_m - gt) ** 2)))
        fm_rmse = float(np.sqrt(np.nanmean((fm_m - gt) ** 2)))

        fig, axes = plt.subplots(2, 4, figsize=(19.0, 8.6), constrained_layout=True)
        panels = [
            (gt, f"(a) Ground Truth 1 km ({dates[pos]})", "RdBu_r", vmin, vmax, True, "°C"),
            (
                ok_m,
                f"(b) Ordinary Kriging (RMSE={ok_rmse:.2f} °C)",
                "RdBu_r",
                vmin,
                vmax,
                False,
                "°C",
            ),
            (
                ked_m,
                f"(c) KED w/ Elevation (RMSE={ked_rmse:.2f} °C)",
                "RdBu_r",
                vmin,
                vmax,
                False,
                "°C",
            ),
            (
                fm_m,
                f"(d) FM-FlowDPS Mean (RMSE={fm_rmse:.2f} °C)",
                "RdBu_r",
                vmin,
                vmax,
                False,
                "°C",
            ),
            (fm_s0, "(e) FM-FlowDPS Single Sample", "RdBu_r", vmin, vmax, False, "°C"),
            (ked_m - gt, "(f) KED Error (Pred − Truth)", "coolwarm", -3.5, 3.5, False, "°C"),
            (fm_m - gt, "(g) FM-FlowDPS Error (Pred − Truth)", "coolwarm", -3.5, 3.5, False, "°C"),
            (
                fm_std,
                f"(h) FM-FlowDPS Uncertainty Std (K={k_ens})",
                "viridis",
                0.0,
                float(np.nanpercentile(fm_std, 98)),
                False,
                "°C",
            ),
        ]
        for ax, (arr, title, cmap, lo, hi, show_st, unit) in zip(axes.flat, panels):
            im = ax.imshow(arr, cmap=cmap, vmin=lo, vmax=hi)
            if show_st:
                ax.scatter(
                    ds1.station_cols[obs_mask],
                    ds1.station_rows[obs_mask],
                    c="#2ECC71",
                    s=20,
                    edgecolors="black",
                    linewidths=0.5,
                    label="Observed (50%)",
                    zorder=4,
                )
                ax.scatter(
                    ds1.station_cols[~obs_mask],
                    ds1.station_rows[~obs_mask],
                    c="#E91E63",
                    marker="x",
                    s=24,
                    linewidths=1.1,
                    label="Hidden (50%)",
                    zorder=5,
                )
                ax.legend(
                    loc="lower right",
                    fontsize=10,
                    frameon=True,
                    facecolor="white",
                    framealpha=0.88,
                    edgecolor="none",
                )
            ax.set_title(title, fontsize=12.5)
            clean_map_axis(ax)
            cb = fig.colorbar(im, ax=ax, shrink=0.76, pad=0.02)
            cb.set_label(unit, fontsize=11)

        fig.suptitle(
            f"1 km Swiss Daily Temperature Reconstruction — {tag_label} Test Case ({dates[pos]}, 50% Stations Hidden)",
            fontsize=16,
            fontweight="bold",
        )
        finalize_figure(fig, out_dir / fig_name)


def fig5_benchmark_hero(outputs_dir: Path, out_dir: Path, eval_split: str = "test") -> None:
    """Fig 5: 3-panel quantitative poster hero (sparsity curve, all 5 splits, real-station elev-adj)."""
    krig_csv = outputs_dir / f"kriging_{eval_split}_1km.csv"
    fm_csv = outputs_dir / f"fm_guidance_tabsd_1km_main_{eval_split}.csv"
    if not krig_csv.exists() or not fm_csv.exists():
        print(f"Skipping fig5 (missing {eval_split} 1 km CSVs).")
        return

    df = pd.concat([pd.read_csv(krig_csv), pd.read_csv(fm_csv)], ignore_index=True)
    df["split_group"] = df["split"].str.replace(r"_s\d+$", "", regex=True)

    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.3))
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8), constrained_layout=True)

    # Panel (a): Sparsity Scaling Curve (Grid-Consistent Station RMSE)
    ax = axes[0]
    sub_gc = df[df["regime"] == "grid_consistent"]
    pcts = [20, 50, 80]
    styles = [
        ("OK", "o--", 2.4),
        ("FM_PNP_FLOW", "d-.", 2.4),
        ("KED", "s-", 2.6),
        ("FM_FLOW_DPS", "^-", 3.2),
    ]
    for method, fmt, lw in styles:
        vals = [
            float(
                sub_gc[(sub_gc["split_group"] == f"random_{p}") & (sub_gc["method"] == method)][
                    "station_rmse"
                ].mean()
            )
            for p in pcts
        ]
        ax.plot(
            pcts,
            vals,
            fmt,
            color=METHOD_COLORS[method],
            linewidth=lw,
            markersize=9,
            markeredgecolor="black",
            markeredgewidth=0.9,
            label=METHOD_LABELS[method],
        )
    ax.set_xlabel("Hidden Stations (%)")
    ax.set_ylabel("Held-Out Station RMSE (°C)")
    ax.set_title("(a) Sparsity Scaling (1 km Test)")
    ax.set_xticks(pcts)
    ax.set_ylim(0, max(4.6, ax.get_ylim()[1] * 1.08))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=11.5)

    # Panel (b): All 5 Hold-Out Splits (Grid-Consistent Full-Grid RMSE, grouped bars)
    ax = axes[1]
    split_order = ["random_20", "random_50", "random_80", "regional_valais", "high_alt_1500m"]
    split_labels = ["Rand\n20%", "Rand\n50%", "Rand\n80%", "Valais\nBlock", "Alpine\n>1500 m"]
    bar_methods = ["KED", "FM_PNP_FLOW", "FM_FLOW_DPS"]
    x = np.arange(len(split_order))
    width = 0.26
    for j, m in enumerate(bar_methods):
        vals = [
            float(
                sub_gc[(sub_gc["split_group"] == sg) & (sub_gc["method"] == m)]["grid_rmse"].mean()
            )
            for sg in split_order
        ]
        bars = ax.bar(
            x + (j - 1) * width,
            vals,
            width=width,
            color=METHOD_COLORS[m],
            edgecolor="black",
            linewidth=1.5,
            label=METHOD_LABELS[m],
            hatch="//" if m == "FM_PNP_FLOW" else None,
        )
        annotate_bars(
            ax,
            bars,
            fmt="{:.2f}",
            fontsize=10,
            bold_indices=set(range(len(vals))) if m == "FM_FLOW_DPS" else None,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(split_labels)
    ax.set_ylabel("Full-Grid RMSE (°C)")
    ax.set_title("(b) All Hold-Out Regimes (1 km Test)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=11)

    # Panel (c): Operational Real Stations (50% Hidden) — Impact of Sub-Grid Elevation Adjustment
    ax = axes[2]
    sub_real = df[(df["regime"] == "real_station") & (df["split_group"] == "random_50")]
    real_methods = [
        m for m in ["KED", "FM_FLOW_DPS", "FM_FLOW_DPS_ELEV"] if m in set(sub_real["method"])
    ]
    metrics_c = [("station_rmse", "Held-Out\nStation RMSE"), ("grid_rmse", "Full-Grid\nRMSE")]
    xc = np.arange(len(metrics_c))
    w_c = 0.25
    for j, m in enumerate(real_methods):
        vals = [float(sub_real[sub_real["method"] == m][mk].mean()) for mk, _ in metrics_c]
        offset = (j - (len(real_methods) - 1) / 2.0) * w_c
        bars = ax.bar(
            xc + offset,
            vals,
            width=w_c,
            color=METHOD_COLORS[m],
            edgecolor="black",
            linewidth=1.6,
            label=METHOD_LABELS[m],
            hatch=".." if m == "FM_FLOW_DPS_ELEV" else None,
        )
        annotate_bars(
            ax,
            bars,
            fmt="{:.2f}",
            fontsize=11,
            bold_indices=set(range(len(vals))) if "ELEV" in m else None,
        )

    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for _, lbl in metrics_c])
    ax.set_ylabel("RMSE (°C)")
    ax.set_title("(c) Real SwissMetNet Stations (50% Hidden)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=11)

    finalize_figure(fig, out_dir / "fig5_1km_benchmark_hero")


def fig6_physics_and_uq(
    ds1: ClimateDataset, outputs_dir: Path, out_dir: Path, eval_split: str = "test"
) -> None:
    """Fig 6: 1 km PSD spectrum + DJF/JJA seasonal RMSE + ensemble spread-skill calibration."""
    krig_p = outputs_dir / f"kriging_{eval_split}_1km_examples.npz"
    fm_p = outputs_dir / f"fm_tabsd_1km_main_{eval_split}_examples.npz"
    krig_csv = outputs_dir / f"kriging_{eval_split}_1km.csv"
    fm_csv = outputs_dir / f"fm_guidance_tabsd_1km_main_{eval_split}.csv"
    if not (krig_p.exists() and fm_p.exists() and krig_csv.exists() and fm_csv.exists()):
        print(f"Skipping fig6 (missing {eval_split} 1 km files).")
        return

    krig = np.load(krig_p, allow_pickle=True)
    fm = np.load(fm_p, allow_pickle=True)
    df = pd.concat([pd.read_csv(krig_csv), pd.read_csv(fm_csv)], ignore_index=True)
    df["split_group"] = df["split"].str.replace(r"_s\d+$", "", regex=True)

    day_indices = fm["day_indices"]
    gt_grids = np.asarray(ds1.fields[day_indices], dtype=np.float32)
    vm = ds1.valid_mask

    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.3))
    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.5), constrained_layout=True)

    # (a) 1 km Power Spectral Density
    ax = axes[0]
    freqs, psd_gt = radially_averaged_psd(gt_grids, vm)
    _, psd_ok = radially_averaged_psd(krig["ok_mean"], vm)
    _, psd_ked = radially_averaged_psd(krig["ked_mean"], vm)
    _, psd_dps = radially_averaged_psd(fm["flow_dps_sample0"], vm)
    ax.loglog(freqs[1:], psd_gt[1:], color=PALETTE["ink"], lw=3.0, label="Ground Truth (1 km)")
    ax.loglog(freqs[1:], psd_ok[1:], "--", color=METHOD_COLORS["OK"], lw=2.3, label="OK")
    ax.loglog(freqs[1:], psd_ked[1:], "-.", color=METHOD_COLORS["KED"], lw=2.4, label="KED")
    ax.loglog(
        freqs[1:],
        psd_dps[1:],
        "-",
        color=METHOD_COLORS["FM_FLOW_DPS"],
        lw=2.8,
        label="FM-FlowDPS (Sample)",
    )
    if "pnp_flow_sample0" in fm.files:
        _, psd_pnp = radially_averaged_psd(fm["pnp_flow_sample0"], vm)
        ax.loglog(
            freqs[1:],
            psd_pnp[1:],
            ":",
            color=METHOD_COLORS["FM_PNP_FLOW"],
            lw=2.4,
            label="FM-PnPFlow (Sample)",
        )
    ax.set_xlabel("Spatial Frequency (cycles / km)")
    ax.set_ylabel("Radially Averaged PSD")
    ax.set_title("(a) 1 km Spatial Power Spectrum")
    _format_psd_xaxis(ax)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", fontsize=11)

    # (b) Seasonal DJF vs JJA Station RMSE (50% hidden grid-consistent)
    ax = axes[1]
    sub = df[(df["regime"] == "grid_consistent") & (df["split_group"] == "random_50")]
    seasons = [("djf_station_rmse", "Winter (DJF)"), ("jja_station_rmse", "Summer (JJA)")]
    xs = np.arange(len(seasons))
    w = 0.25
    for j, m in enumerate(["OK", "KED", "FM_FLOW_DPS"]):
        vals = [float(sub[sub["method"] == m][col].mean()) for col, _ in seasons]
        bars = ax.bar(
            xs + (j - 1) * w,
            vals,
            width=w,
            color=METHOD_COLORS[m],
            edgecolor="black",
            linewidth=1.6,
            label=METHOD_LABELS[m],
        )
        annotate_bars(
            ax, bars, fmt="{:.2f}", fontsize=11, bold_indices={0, 1} if m == "FM_FLOW_DPS" else None
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in seasons])
    ax.set_ylabel("Held-Out Station RMSE (°C)")
    ax.set_title("(b) Winter vs. Summer Error (50% Hidden)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.32)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=11)

    # (c) Ensemble Spread-Skill Calibration (FM-FlowDPS, 50% hidden)
    ax = axes[2]
    ht = fm["flow_dps_hid_true"]
    hs = fm["flow_dps_hid_samples"]  # (K, M)
    k_ens = int(hs.shape[0])
    pred_mean = hs.mean(axis=0)
    pred_std = hs.std(axis=0)
    sq_err = (pred_mean - ht) ** 2

    # 8 equal-count quantile bins of predicted std
    quantiles = np.quantile(pred_std, np.linspace(0, 1, 9))
    bin_spread, bin_rmse = [], []
    for b0, b1 in zip(quantiles[:-1], quantiles[1:]):
        sel = (pred_std >= b0) & (pred_std <= b1)
        if sel.sum() > 5:
            bin_spread.append(float(np.sqrt(np.mean(pred_std[sel] ** 2))))
            bin_rmse.append(float(np.sqrt(np.mean(sq_err[sel]))))

    lim = max(max(bin_spread, default=1.0), max(bin_rmse, default=1.0)) * 1.15
    ax.plot(
        [0, lim],
        [0, lim],
        "--",
        color=PALETTE["neutral_dark"],
        lw=2.0,
        label="Ideal calibration (y = x)",
    )
    ax.plot(
        bin_spread,
        bin_rmse,
        "o-",
        color=METHOD_COLORS["FM_FLOW_DPS"],
        lw=2.8,
        markersize=9,
        markeredgecolor="black",
        label=f"FM-FlowDPS (K = {k_ens})",
    )
    ssr = float(np.sqrt(np.mean(pred_std**2)) / max(np.sqrt(np.mean(sq_err)), 1e-8))
    ax.set_xlabel("Predicted Ensemble Spread (°C)")
    ax.set_ylabel("Empirical RMSE (°C)")
    ax.set_title(f"(c) Uncertainty Calibration (SSR = {ssr:.2f})")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=11.5)

    finalize_figure(fig, out_dir / "fig6_1km_physics_and_uq")


def fig7_ablations(outputs_dir: Path, out_dir: Path) -> None:
    """Fig 7: Alpha-ramped 2 km ablation study (No Terrain vs No Calendar vs Full Model vs KED)."""
    full_csv = outputs_dir / "benchmark_val_2km.csv"
    nt_csv = outputs_dir / "fm_guidance_tabsd_2km_baseline_no_terrain_val.csv"
    nc_csv = outputs_dir / "fm_guidance_tabsd_2km_baseline_no_calendar_val.csv"
    if not (full_csv.exists() and nt_csv.exists() and nc_csv.exists()):
        print("Skipping fig7 (missing 2 km ablation CSVs).")
        return

    df_full = pd.read_csv(full_csv)
    df_nt = pd.read_csv(nt_csv)
    df_nc = pd.read_csv(nc_csv)

    splits = [
        ("random_50_s0", "Random 50%\nHidden"),
        ("regional_valais", "Valais Regional\nBlock"),
        ("high_alt_1500m", "High Altitude\n(> 1500 m)"),
    ]

    def _get(df_src: pd.DataFrame, method: str, sp: str, col: str) -> float:
        sub = df_src[
            (df_src["regime"] == "grid_consistent")
            & (df_src["split"] == sp)
            & (df_src["method"] == method)
        ]
        return float(sub[col].mean())

    apply_publication_style(FigureStyle(font_size=14, axes_linewidth=2.3))
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.6), constrained_layout=True)

    series = [
        (
            "KED Baseline",
            PALETTE["red_strong"],
            0.90,
            "//",
            lambda sp, col: _get(df_full, "KED", sp, col),
        ),
        (
            "FM: No Terrain",
            PALETTE["blue_main"],
            0.28,
            None,
            lambda sp, col: _get(df_nt, "FM_FLOW_DPS", sp, col),
        ),
        (
            "FM: No Calendar",
            PALETTE["blue_main"],
            0.58,
            None,
            lambda sp, col: _get(df_nc, "FM_FLOW_DPS", sp, col),
        ),
        (
            "FM: Full Model (Ours)",
            PALETTE["blue_main"],
            1.00,
            None,
            lambda sp, col: _get(df_full, "FM_FLOW_DPS", sp, col),
        ),
    ]

    x = np.arange(len(splits))
    width = 0.19

    for ax, (metric_col, ylabel, title) in zip(
        axes,
        [
            (
                "station_rmse",
                "Held-Out Station RMSE (°C)",
                "(a) Ablation Impact on Held-Out Stations",
            ),
            ("grid_rmse", "Full-Grid RMSE (°C)", "(b) Ablation Impact on Full Swiss Grid"),
        ],
    ):
        for j, (label, color, alpha, hatch, fn) in enumerate(series):
            vals = [fn(sp, metric_col) for sp, _ in splits]
            offset = (j - 1.5) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width,
                color=color,
                alpha=alpha,
                edgecolor="black",
                linewidth=1.6,
                hatch=hatch,
                label=label,
            )
            annotate_bars(
                ax,
                bars,
                fmt="{:.2f}",
                fontsize=10.5,
                bold_indices={0, 1, 2} if "Full Model" in label else None,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in splits])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
        ax.grid(axis="y", alpha=0.25)

    axes[0].legend(loc="upper left", fontsize=11.5)
    fig.suptitle(
        "Conditioning Ablation Study (2 km Validation, FlowDPS)", fontsize=16, fontweight="bold"
    )
    finalize_figure(fig, out_dir / "fig7_ablations_2km")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all poster-ready figures (PNG + PDF).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/poster_figures"))
    parser.add_argument("--eval-split", choices=["val", "test"], default="test")
    args = parser.parse_args()

    ds1 = ClimateDataset.load(args.data_dir, resolution_km=1)
    fig1_domain_and_stations(ds1, args.out_dir)
    fig2_unconditional_prior(ds1, args.outputs_dir, args.out_dir)
    fig3_4_spatial_reconstructions(ds1, args.outputs_dir, args.out_dir, eval_split=args.eval_split)
    fig5_benchmark_hero(args.outputs_dir, args.out_dir, eval_split=args.eval_split)
    fig6_physics_and_uq(ds1, args.outputs_dir, args.out_dir, eval_split=args.eval_split)
    fig7_ablations(args.outputs_dir, args.out_dir)
    print(f"Poster figures saved to {args.out_dir}")


if __name__ == "__main__":
    main()
