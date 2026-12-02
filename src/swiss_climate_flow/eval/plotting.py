"""Publication-grade figure styling adapted from ChenLiu-1996/figures4papers for research posters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Semantic colorblind-safe palette from figures4papers (Nature MI / NeurIPS / ICML house style)
PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "blue_light": "#7FA9D6",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "teal": "#42949E",
    "violet": "#9A4D8E",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "neutral_dark": "#6E6E6E",
    "ink": "#1F1F1F",
    "highlight": "#FFD700",
}

METHOD_COLORS = {
    "OK": PALETTE["neutral_dark"],
    "KED": PALETTE["red_strong"],
    "FM_PNP_FLOW": PALETTE["teal"],
    "FM_FLOW_DPS": PALETTE["blue_main"],
    "FM_FLOW_DPS_ELEV": PALETTE["blue_secondary"],
}

METHOD_LABELS = {
    "OK": "Ordinary Kriging (OK)",
    "KED": "Kriging w/ External Drift (KED)",
    "FM_PNP_FLOW": "FM + PnP-Flow",
    "FM_FLOW_DPS": "FM + FlowDPS (Ours)",
    "FM_FLOW_DPS_ELEV": "FM + FlowDPS (Elev-Adj)",
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 15
    axes_linewidth: float = 2.2
    tick_width: float = 1.8
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    """Apply clean, poster-ready matplotlib rcParams with editable vector text."""
    st = style or FigureStyle()
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": list(st.font_family),
            "font.size": st.font_size,
            "axes.titlesize": st.font_size + 2,
            "axes.titleweight": "bold",
            "axes.labelsize": st.font_size,
            "axes.labelweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": st.axes_linewidth,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "xtick.major.width": st.tick_width,
            "ytick.major.width": st.tick_width,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "legend.frameon": False,
            "legend.fontsize": st.font_size - 1,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,  # Editable TrueType text for Illustrator / Figma posters
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def annotate_bars(
    ax: plt.Axes,
    bars,
    fmt: str = "{:.2f}",
    fontsize: int = 12,
    y_offset_frac: float = 0.02,
    bold_indices: set[int] | None = None,
) -> None:
    """Place crisp value annotations directly above bar patches (figures4papers style)."""
    ymin, ymax = ax.get_ylim()
    dy = (ymax - ymin) * y_offset_frac
    bold_indices = bold_indices or set()
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        if not np.isfinite(h):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + dy,
            fmt.format(h),
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold" if idx in bold_indices else "normal",
            color=PALETTE["ink"],
        )


def clean_map_axis(ax: plt.Axes) -> None:
    """Remove ticks and all spines on spatial map axes for clean poster presentation."""
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def finalize_figure(
    fig: plt.Figure,
    out_stem: Path,
    formats: tuple[str, ...] = ("png", "pdf"),
    dpi: int = 300,
    close: bool = True,
) -> list[Path]:
    """Save a publication figure to PNG (300 DPI) and vector PDF."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for ext in formats:
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
        saved.append(p)
    if close:
        plt.close(fig)
    return saved
