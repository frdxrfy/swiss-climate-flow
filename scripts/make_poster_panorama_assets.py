"""Build the image assets of the A0 "Panorama" poster (docs/poster/index.html).

The map panels are cut out of the figures written by make_usi_poster_assets.py
and get a transparent background, so they sit cleanly on the black hero band
or any other colour. The station relief, the noise thumbnail and the Alpine
skyline in the header are drawn from the 1 km DEM.

    uv run python scripts/make_usi_poster_assets.py        # poster_fig2_winter_6panel.png
    uv run python scripts/make_overnight_figures.py        # poster_fig4_rhiresd_section07.png
    uv run python scripts/make_poster_panorama_assets.py   # writes docs/poster/assets/
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage

from swiss_climate_flow.data.preprocessing import VALAIS_BBOX_LV95, lv95_to_1km_rowcol

ROOT = Path(__file__).resolve().parents[1]
POSTER = ROOT / "docs" / "poster"
OUT = POSTER / "assets"
META = ROOT / "data" / "processed" / "tabsd_1km_meta.npz"
STATIONS = ROOT / "data" / "processed" / "stations_meta.csv"

# Map panels to cut out, as (x0, y0, x1, y1) in pixels of each source figure.
PANELS = {
    "poster_fig2_winter_6panel.png": {
        "t_truth": (20, 87, 1200, 851),
        "t_ked": (1452, 87, 2643, 851),
        "t_ours": (2892, 87, 4082, 851),
        "t_ked_err": (20, 1227, 1200, 1997),
        "t_ours_err": (1452, 1227, 2643, 1997),
        "t_std": (2892, 1227, 4082, 1997),
    },
    "poster_fig4_rhiresd_section07.png": {
        "p_truth": (20, 155, 1200, 910),
        "p_ked": (1452, 155, 2643, 910),
        "p_ours": (2892, 155, 4082, 910),
    },
}
ALPINE_M = 1500


def trim(rgb: np.ndarray, pad: int = 6) -> np.ndarray:
    """Crop to the non-white content plus a small margin."""
    ys, xs = np.where(rgb.min(axis=2) < 245)
    return rgb[max(ys.min() - pad, 0): ys.max() + pad, max(xs.min() - pad, 0): xs.max() + pad]


def clear_background(rgb: np.ndarray) -> Image.Image:
    """Make the white that touches the image border transparent.

    White inside Switzerland is kept: the RdBu midpoint is #f7f7f7, below the
    threshold, and enclosed white (legend boxes) is not connected to the border.
    """
    light = rgb.min(axis=2)
    labels, _ = ndimage.label(light >= 250)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    bg = np.isin(labels, border[border > 0])
    alpha = np.where(bg, 0, 255).astype(np.uint8)
    fringe = ndimage.binary_dilation(bg) & ~bg & (light > 200)   # soften the 1-px edge
    alpha[fringe] = np.clip((255 - light[fringe]) * 4, 60, 255)
    return Image.fromarray(np.dstack([rgb.astype(np.uint8), alpha]), "RGBA")


def cut_panels() -> None:
    for figure, boxes in PANELS.items():
        src = Image.open(POSTER / figure).convert("RGBA")
        white = Image.new("RGBA", src.size, (255, 255, 255, 255))
        white.alpha_composite(src)
        rgb = np.asarray(white.convert("RGB"))
        for name, (x0, y0, x1, y1) in boxes.items():
            clear_background(trim(rgb[y0:y1, x0:x1])).save(OUT / f"{name}.png", optimize=True)


def load_dem() -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    meta = np.load(META)
    dem, mask = meta["dem_m"].astype(float), meta["valid_mask"].astype(bool)
    ys, xs = np.where(mask)
    pad = 3
    box = (ys.min() - pad, ys.max() + pad + 1, xs.min() - pad, xs.max() + pad + 1)
    return dem, mask, box


def save_raster(rgba: np.ndarray, path: Path, dpi: int, draw=None) -> None:
    h, w = rgba.shape[:2]
    fig = plt.figure(figsize=(w / 40, h / 40), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.imshow(rgba, interpolation="bilinear" if draw else "nearest")
    if draw:
        draw(ax)
    ax.set_xlim(-0.5, w - 0.5)
    ax.set_ylim(h - 0.5, -0.5)
    fig.savefig(path, transparent=True)
    plt.close(fig)


def station_relief(dem: np.ndarray, mask: np.ndarray, box) -> None:
    """Grey hillshade with the 148 stations and the Valais hold-out block."""
    r0, r1, c0, c1 = box
    filled = np.where(mask, dem, np.nanmean(dem[mask]))
    shade = LightSource(azdeg=315, altdeg=40).hillshade(filled, vert_exag=0.06, dx=1000, dy=1000)
    grey = 0.95 - 0.34 * np.clip((filled - 200) / 3600, 0, 1) - 0.34 * (1 - shade)
    rgba = np.zeros(filled.shape + (4,))
    rgba[..., :3] = np.clip(grey, 0, 1)[..., None]
    rgba[..., 3] = mask
    st = pd.read_csv(STATIONS)
    high = st["station_elev_m"].to_numpy() > ALPINE_M
    sc, sr = st["col_1km"].to_numpy() - c0, st["row_1km"].to_numpy() - r0
    e0, e1, n0, n1 = VALAIS_BBOX_LV95
    rt, cl = lv95_to_1km_rowcol(np.array([e0]), np.array([n1]))
    rb, cr = lv95_to_1km_rowcol(np.array([e1]), np.array([n0]))

    def draw(ax):
        ax.scatter(sc[~high], sr[~high], s=16, c="#141414", edgecolors="white", linewidths=0.6, zorder=4)
        ax.scatter(sc[high], sr[high], s=30, marker="^", c="#141414", edgecolors="white", linewidths=0.6, zorder=5)
        ax.add_patch(plt.Rectangle((cl[0] - c0, rt[0] - r0), cr[0] - cl[0], rb[0] - rt[0],
                                   fill=False, ec="#141414", ls=(0, (4, 3)), lw=1.4, zorder=6))

    save_raster(rgba[r0:r1, c0:c1], OUT / "domain_relief.png", dpi=300, draw=draw)


def noise_thumbnail(mask: np.ndarray, box) -> None:
    """Gaussian noise inside Switzerland: the starting point of the flow."""
    r0, r1, c0, c1 = box
    z = np.random.default_rng(0).standard_normal(mask.shape)
    rgba = plt.get_cmap("RdBu_r")(np.clip((z + 2.5) / 5, 0, 1))
    rgba[..., 3] = mask
    save_raster(rgba[r0:r1, c0:c1], OUT / "noise.png", dpi=133)


def skyline(dem: np.ndarray, mask: np.ndarray, box, width: float = 841, height: float = 60) -> None:
    """West-to-east Alpine skyline for the header: highest and typical elevation per 1 km column."""
    r0, r1, c0, c1 = box
    d = np.where(mask, dem, np.nan)[r0:r1, c0:c1]
    cols = [c for c in range(d.shape[1]) if np.isfinite(d[:, c]).any()]
    back = ndimage.gaussian_filter1d(np.array([np.nanmax(d[:, c]) for c in cols]), 0.6)
    front = ndimage.gaussian_filter1d(np.array([np.nanpercentile(d[:, c], 70) for c in cols]), 1.2)

    def path(v, lo=150.0, hi=4400.0):
        x = np.linspace(0, width, len(v))
        y = height - np.clip((v - lo) / (hi - lo), 0, 1) * height
        return f"M0 {height:g} " + " ".join(f"L{a:.1f} {b:.1f}" for a, b in zip(x, y)) + f" L{width:g} {height:g} Z"

    (OUT / "skyline.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:g} {height:g}" preserveAspectRatio="none">'
        f'<path d="{path(back)}" fill="#3A3A35"/><path d="{path(front)}" fill="#FFCC52"/></svg>\n'
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cut_panels()
    dem, mask, box = load_dem()
    station_relief(dem, mask, box)
    noise_thumbnail(mask, box)
    skyline(dem, mask, box)
    for path in sorted(OUT.iterdir()):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
