"""Download MeteoSwiss OGD TabsD (1991-2024), SwissMetNet daily CSVs, and aligned 1 km DEM."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from tqdm import tqdm

STAC_BASE = "https://data.geo.admin.ch/api/stac/v1"
TABSD_URL_TMPL = (
    "https://data.geo.admin.ch/ch.meteoschweiz.ogd-surface-derived-grid/archive-ch/"
    "ogd-surface-derived-grid-archive.tabsd_ch01r.swiss.lv95_"
    "{year}0101000000_{year}1231000000.nc"
)
RHIRESD_URL_TMPL = (
    "https://data.geo.admin.ch/ch.meteoschweiz.ogd-surface-derived-grid/archive-ch/"
    "ogd-surface-derived-grid-archive.rhiresd_ch01h.swiss.lv95_"
    "{year}0101000000_{year}1231000000.nc"
)
SMN_BASE = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn"
SWISSALTIREGIO_TIF = (
    "https://data.geo.admin.ch/ch.swisstopo.swissaltiregio/"
    "swissaltiregio/swissaltiregio_2056_5728.tif"
)

# Exact MeteoSwiss TabsD 1 km LV95 grid (North-up affine transform)
# Cell centers: E in [2474500, 2843500] (370 cols), N in [1064500, 1303500] (240 rows)
GRID_WEST = 2474000.0
GRID_NORTH = 1304000.0
GRID_RES = 1000.0
GRID_HEIGHT = 240
GRID_WIDTH = 370


def download_file(
    url: str, dest: Path, min_bytes: int = 1024, retries: int = 4
) -> tuple[Path, str]:
    """Download a file atomically with skip-if-exists check and 5xx backoff retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        return dest, "cached"

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with requests.get(url, stream=True, timeout=180) as r:
                if r.status_code == 404:
                    return dest, "404"
                if r.status_code in {429, 500, 502, 503, 504}:
                    raise requests.HTTPError(f"{r.status_code} transient error", response=r)
                r.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            tmp.replace(dest)
            return dest, "downloaded"
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(2.0 * (2**attempt))
    raise RuntimeError(f"Failed after {retries} attempts for {url}: {last_exc}") from last_exc


def download_tabsd(raw_dir: Path, start_year: int, end_year: int, workers: int) -> None:
    out_dir = raw_dir / "tabsd"
    out_dir.mkdir(parents=True, exist_ok=True)
    years = list(range(start_year, end_year + 1))
    print(f"Downloading TabsD NetCDF files ({start_year}-{end_year}, {len(years)} years)...")

    tasks = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for y in years:
            url = TABSD_URL_TMPL.format(year=y)
            dest = out_dir / f"tabsd_{y}.nc"
            tasks[ex.submit(download_file, url, dest, 50_000_000)] = y

        counts = {"downloaded": 0, "cached": 0, "failed": 0}
        for fut in tqdm(as_completed(tasks), total=len(tasks), desc="TabsD"):
            y = tasks[fut]
            try:
                _, status = fut.result()
                counts[status] = counts.get(status, 0) + 1
            except Exception as exc:  # noqa: BLE001
                counts["failed"] += 1
                print(f"  [ERROR] TabsD {y}: {exc}")
    print(f"TabsD done: {counts}")
    if counts["failed"] > 0:
        raise RuntimeError(f"Failed to download {counts['failed']} TabsD years")


def download_rhiresd(raw_dir: Path, start_year: int, end_year: int, workers: int) -> None:
    out_dir = raw_dir / "rhiresd"
    out_dir.mkdir(parents=True, exist_ok=True)
    years = list(range(start_year, end_year + 1))
    print(f"Downloading RhiresD NetCDF files ({start_year}-{end_year}, {len(years)} years)...")

    tasks = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for y in years:
            url = RHIRESD_URL_TMPL.format(year=y)
            dest = out_dir / f"rhiresd_{y}.nc"
            tasks[ex.submit(download_file, url, dest, 1_000_000)] = y

        counts = {"downloaded": 0, "cached": 0, "failed": 0}
        for fut in tqdm(as_completed(tasks), total=len(tasks), desc="RhiresD"):
            y = tasks[fut]
            try:
                _, status = fut.result()
                counts[status] = counts.get(status, 0) + 1
            except Exception as exc:  # noqa: BLE001
                counts["failed"] += 1
                print(f"  [ERROR] RhiresD {y}: {exc}")
    print(f"RhiresD done: {counts}")
    if counts["failed"] > 0:
        raise RuntimeError(f"Failed to download {counts['failed']} RhiresD years")


def download_smn(raw_dir: Path, workers: int) -> None:
    smn_dir = raw_dir / "smn"
    smn_dir.mkdir(parents=True, exist_ok=True)

    meta_url = f"{SMN_BASE}/ogd-smn_meta_stations.csv"
    meta_path = smn_dir / "ogd-smn_meta_stations.csv"
    download_file(meta_url, meta_path, min_bytes=500)

    df_meta = pd.read_csv(meta_path, sep=";", encoding="latin1")
    abbrs = sorted(df_meta["station_abbr"].dropna().astype(str).str.lower().unique())
    print(f"Downloading SwissMetNet daily historical CSVs for {len(abbrs)} stations...")

    csv_dir = smn_dir / "daily"
    csv_dir.mkdir(parents=True, exist_ok=True)

    tasks = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for abbr in abbrs:
            url = f"{SMN_BASE}/{abbr}/ogd-smn_{abbr}_d_historical.csv"
            dest = csv_dir / f"ogd-smn_{abbr}_d_historical.csv"
            tasks[ex.submit(download_file, url, dest, 100)] = abbr

        counts = {"downloaded": 0, "cached": 0, "404": 0, "failed": 0}
        for fut in tqdm(as_completed(tasks), total=len(tasks), desc="SMN daily"):
            abbr = tasks[fut]
            try:
                _, status = fut.result()
                counts[status] = counts.get(status, 0) + 1
            except Exception as exc:  # noqa: BLE001
                counts["failed"] += 1
                print(f"  [WARN] SMN {abbr}: {exc}")
    print(f"SMN done: {counts}")


def download_aligned_dem(raw_dir: Path) -> Path:
    """Read swissALTIRegio COG overview remotely and align to exact 1 km TabsD LV95 grid."""
    dest = raw_dir / "dem_swiss_1km_lv95.tif"
    if dest.exists() and dest.stat().st_size > 10_000:
        print(f"Aligned DEM already cached at {dest}")
        return dest

    print("Fetching swissALTIRegio overview via /vsicurl/ and aligning to 1 km TabsD LV95 grid...")
    dst_transform = from_origin(GRID_WEST, GRID_NORTH, GRID_RES, GRID_RES)
    dst_crs = "EPSG:2056"
    dst_arr = np.full((GRID_HEIGHT, GRID_WIDTH), np.nan, dtype=np.float32)

    # Read coarsest overview (64x = 640m resolution) which is ~1 MB over HTTP range requests,
    # then average-resample onto exact 1000m TabsD LV95 grid.
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"
    ):
        with rasterio.open(f"/vsicurl/{SWISSALTIREGIO_TIF}", overview_level=4) as src:
            print(
                f"  Opened remote COG overview: shape={(src.height, src.width)}, res={src.res}, crs={src.crs}"
            )
            src_data = src.read(1).astype(np.float32)
            if src.nodata is not None:
                src_data[src_data == src.nodata] = np.nan
            reproject(
                source=src_data,
                destination=dst_arr,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=np.nan,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )

    valid_pct = 100.0 * np.isfinite(dst_arr).mean()
    print(
        f"  Aligned DEM stats: valid={valid_pct:.1f}%, "
        f"min={np.nanmin(dst_arr):.1f}m, max={np.nanmax(dst_arr):.1f}m"
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        dest,
        "w",
        driver="GTiff",
        height=GRID_HEIGHT,
        width=GRID_WIDTH,
        count=1,
        dtype="float32",
        crs=dst_crs,
        transform=dst_transform,
        nodata=np.nan,
        compress="deflate",
    ) as dst:
        dst.write(dst_arr, 1)

    print(f"Saved aligned 1 km DEM to {dest}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MeteoSwiss OGD data and aligned DEM.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--start-year", type=int, default=1991)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-tabsd", action="store_true")
    parser.add_argument("--skip-smn", action="store_true")
    parser.add_argument("--skip-dem", action="store_true")
    parser.add_argument("--include-rhiresd", action="store_true")
    args = parser.parse_args()

    if not args.skip_dem:
        download_aligned_dem(args.raw_dir)
    if not args.skip_smn:
        download_smn(args.raw_dir, workers=args.workers)
    if not args.skip_tabsd:
        download_tabsd(args.raw_dir, args.start_year, args.end_year, workers=args.workers)
    if args.include_rhiresd:
        download_rhiresd(args.raw_dir, args.start_year, args.end_year, workers=args.workers)


if __name__ == "__main__":
    main()
