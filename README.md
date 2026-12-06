# Swiss Climate Field Reconstruction via Flow Matching

[![License: MIT](https://img.shields.io/badge/License-MIT-111111.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-2C4A6E.svg)](pyproject.toml)
[![USI Lugano](https://img.shields.io/badge/USI%20Lugano-MSc%20Generative%20AI-FFCC52.svg)](docs/poster/swiss_climate_flow_poster_a0.pdf)

Reconstructing daily $1\,\text{km} \times 1\,\text{km}$ temperature maps (`TabsD`) across Switzerland from sparse `SwissMetNet` ground station measurements using **MeteoSwiss Open Government Data (OGD)** and **swisstopo** topography.

![1 km Swiss Temperature Reconstruction via Flow Matching (FlowDPS)](docs/figures/flowdps_reconstruction.gif)

We train a **terrain- and season-conditioned Optimal Transport Conditional Flow Matching (OT-CFM)** prior on 28 years of historical daily fields (`1991–2018`), apply **training-free inference-time guidance** (**FlowDPS** and **PnP-Flow**, plus a daily lapse-rate elevation adjustment for operational point stations), and benchmark against **Ordinary Kriging (OK)** and **Kriging with External Drift (KED)** on untouched `2022–2024` test years.

## 1 km Untouched Test Highlights (`2022–2024`, 36 Stratified Days)

| Regime | Hold-Out Split | OK RMSE | KED RMSE | **FM-FlowDPS RMSE** | KED Grid RMSE | **FM-FlowDPS Grid RMSE** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Grid-Consistent | Random 20% hidden | 3.734 °C | 1.210 °C | **0.886 °C** | 1.087 °C | **0.802 °C** |
| Grid-Consistent | Random 50% hidden | 3.483 °C | 1.196 °C | **0.915 °C** | 1.151 °C | **0.899 °C** |
| Grid-Consistent | Random 80% hidden | 3.625 °C | 1.287 °C | **1.226 °C** | 1.244 °C | 1.299 °C |
| Grid-Consistent | Regional (Valais) | 3.801 °C | 1.420 °C | **1.327 °C** | 1.102 °C | **0.921 °C** |
| Grid-Consistent | High-Alt (>1,500 m) | 6.867 °C | 1.981 °C | **1.742 °C** | 1.421 °C | **1.241 °C** |
| Real Stations | Random 50% hidden | 3.927 °C | 1.325 °C | **1.189 °C** *(Elev-Adj)* | 1.216 °C | **0.916 °C** |
| Real Stations | High-Alt (>1,500 m) | 7.791 °C | 2.182 °C | **1.843 °C** *(Elev-Adj)* | 1.478 °C | **1.195 °C** |

- **Winter Alpine gain**: On 1 km Test (50% hidden, DJF winter), `FM-FlowDPS` cuts held-out station RMSE by **40.4%** vs. `KED` (`0.921 °C` vs. `1.544 °C`), capturing non-linear valley inversions and Foehn patterns that linear elevation drift misses.
- **144-day Test confirmation & Supervised Conditional U-Net baseline (`2022–2024`)**: Across 144 seasonally stratified test days, `FM-FlowDPS` significantly beats `KED` on Grid 50% (`−0.30 °C`, 95% CI `[−0.36, −0.24]`) and Real Alpine `>1,500 m` (`−0.22 °C`, `[−0.35, −0.08]`), beats an equal-capacity `11.3M` supervised `Cond-UNet` on real Winter stations (`1.37` vs. `1.43 °C`), statistically ties `Cond-UNet` on real Alpine `>1,500 m` (`1.70` vs. `1.68 °C`), stays **2.1× sharper** spatially (`PSD 0.075` vs. `0.162`), and avoids OOD calibration collapse (`SSR 0.89–0.94` vs. `0.66`).
- **1 km Daily Precipitation Extension (`RhiresD`, `log1p` OT-CFM)**: Using the identical `11.3M` backbone + `log1p` transform, `FM-FlowDPS` beats both `log1p` `OK` and `KED` on heavy rainfall (`CSI > 10 mm/day`) across all realistic splits (`0.73` vs. `0.61 / 0.54` on Alpine `>1,500 m`; `0.62` vs. `0.56 / 0.54` on real `SwissMetNet` `rre150d0`), cuts `2023-11-14` Alpine storm RMSE **−54%** vs. `KED` (`5.49` vs. `11.95 mm`), and reduces spatial PSD error **2.3×** vs. `OK`.
- **Poster & figures**: See [docs/poster/swiss_climate_flow_poster_a0.pdf](docs/poster/swiss_climate_flow_poster_a0.pdf) (complete vertical A0 USI poster including Section 07 `RhiresD`) and [docs/poster_figures/](docs/poster_figures) (`fig1`–`fig9`, 300 DPI PNG + vector PDF).

## Quickstart & Full Reproduction

```bash
# 1. Install dependencies & verify environment
uv sync
uv run python scripts/check_env.py
uv run pytest

# 2. Download MeteoSwiss OGD TabsD (1991-2024), SwissMetNet CSVs, and aligned 1 km DEM
uv run python scripts/download_ogd.py --start-year 1991 --end-year 2024

# 3. Preprocess aligned 1 km & 2 km datasets + 7 terrain channels + 148 aligned stations
uv run python scripts/preprocess.py

# 4. Run 1 km Kriging baselines (OK & KED) on Validation and Test
uv run python scripts/run_kriging.py --resolution 1 --eval-split val
uv run python scripts/run_kriging.py --resolution 1 --eval-split test

# 5. Train full 1 km OT-CFM prior (Patch4 + time-conditioned full-res refine head)
uv run python scripts/train_fm.py --config configs/tabsd_1km.yaml

# 6. Run 1 km Test guided inference (grid-consistent + elevation-adjusted real stations)
uv run python scripts/run_guidance.py --ckpt checkpoints/tabsd_1km_main_best.pt --eval-split test --include-elev-adj --flow-dps-scale 3.5

# 7. Run 2 km conditioning ablations (no_terrain & no_calendar)
uv run python scripts/train_fm.py --config configs/tabsd_2km.yaml --ablation no_terrain --epochs 20
uv run python scripts/train_fm.py --config configs/tabsd_2km.yaml --ablation no_calendar --epochs 20

# 8. Generate all poster-ready figures (PNG + vector PDF)
uv run python scripts/make_poster_figures.py --eval-split test

# 9. Optional: 1 km RhiresD precipitation track + Supervised Cond-UNet + 144-day CIs
uv run python scripts/download_ogd.py --start-year 1991 --end-year 2024 --workers 3 --skip-dem --skip-smn --skip-tabsd --include-rhiresd
uv run python scripts/preprocess_rhiresd.py
uv run python scripts/train_fm.py --config configs/rhiresd_1km.yaml
uv run python scripts/eval_rhiresd.py --eval-split test
uv run python scripts/train_cond_unet.py --epochs 30 --eval-split test
uv run python scripts/eval_tabsd_expanded.py --per-month 4
uv run python scripts/make_overnight_figures.py
```

## Repository Structure

```text
swiss-climate-flow/
├── configs/                  # Experiment configs (tabsd_2km.yaml, tabsd_1km.yaml)
├── docs/
│   ├── OPERATING_PLAN.md     # 14-day project plan
│   ├── TEAMMATE_REPORT.md    # ASD-STE100 status update
│   └── poster_figures/       # 7 poster-ready figures (300 DPI PNG + editable PDF)
├── scripts/
│   ├── check_env.py          # PyTorch MPS/CUDA/CPU & geospatial import check
│   ├── download_ogd.py       # MeteoSwiss OGD STAC + swisstopo DEM downloader
│   ├── preprocess.py         # LV95 alignment, terrain channels, 1 km & 2 km datasets
│   ├── run_kriging.py        # Ordinary Kriging (OK) & KED benchmarks (1 km / 2 km)
│   ├── train_fm.py           # OT-CFM 2D U-Net training (+ no_terrain / no_calendar ablations)
│   ├── run_guidance.py       # FlowDPS, FlowDPS (Elev-Adj), and PnP-Flow inference
│   └── make_poster_figures.py # Poster-ready publication figure suite (figures4papers style)
├── src/swiss_climate_flow/
│   ├── data/                 # Unified 1 km/2 km ClimateDataset, LV95 geometry, bilinear A(x) + lapse estimator
│   ├── models/               # Terrain-conditioned Patch U-Net (w/ FiLM refine) & masked OT-CFM
│   ├── guidance/             # FlowDPS (PiGDM-style) & PnP-Flow posterior samplers
│   ├── baselines/            # Ordinary Kriging & Ridge-stabilized KED
│   ├── eval/                 # Hold-out splits, metrics (RMSE/CRPS/Coverage/PSD), poster plotting style
│   └── utils.py              # Device selection, seeding, YAML config loader
└── tests/                    # Automated pytest suite
```

## Data Sources, Attribution & License

- **Code License**: Released under the [MIT License](LICENSE) (© 2026 Ferdinando Giordano & Gianluca Viviano, Università della Svizzera italiana, Lugano).
- **MeteoSwiss Open Government Data (OGD)**: `ch.meteoschweiz.ogd-surface-derived-grid` (`TabsD`) and `ch.meteoschweiz.ogd-smn` (`SwissMetNet`), accessed via `https://data.geo.admin.ch/api/stac/v1` under Swiss OGD / CC BY 4.0 terms. **Source: MeteoSwiss.**
- **swisstopo Elevation**: `ch.swisstopo.swissaltiregio` aligned to the 1 km LV95 (`EPSG:2056`) grid under Swiss OGD terms. **Source: Federal Office of Topography swisstopo.**
- Raw and processed climate datasets are excluded from version control; run `scripts/download_ogd.py` and `scripts/preprocess.py` to reproduce locally.
