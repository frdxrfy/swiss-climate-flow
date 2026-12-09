# Swiss Climate Field Reconstruction via Flow Matching

[![License: MIT](https://img.shields.io/badge/License-MIT-111111.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-2C4A6E.svg)](pyproject.toml)
[![USI Lugano](https://img.shields.io/badge/USI%20Lugano-MSc%20Generative%20AI-FFCC52.svg)](docs/poster/swiss_climate_flow_poster_a0.pdf)

Reconstructing daily $1\,\text{km} \times 1\,\text{km}$ temperature (`TabsD`) and precipitation (`RhiresD`) maps across Switzerland from sparse `SwissMetNet` ground station measurements using **MeteoSwiss Open Government Data (OGD)** and **swisstopo** topography.

![1 km Swiss Temperature Reconstruction via Flow Matching (FlowDPS)](docs/figures/flowdps_reconstruction.gif)

We train a **terrain- and season-conditioned Optimal Transport Conditional Flow Matching (OT-CFM)** prior (`11.3M` Patch4 U-Net + full-resolution FiLM refinement head) on 28 years of historical daily fields (`1991–2018`), apply **training-free inference-time guidance** (**FlowDPS** and **PnP-Flow**, plus a daily Ridge lapse-rate elevation adjustment for operational point stations), and benchmark against **Ordinary Kriging (OK)**, **Kriging with External Drift (KED)**, and an equal-capacity **11.3M supervised Conditional U-Net** on untouched `2022–2024` test years.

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
- **Poster & figures**: See [docs/poster/swiss_climate_flow_poster_a0.pdf](docs/poster/swiss_climate_flow_poster_a0.pdf) (vertical A0 USI poster, ASD-STE100 edition) and [docs/poster_figures/](docs/poster_figures) (`fig1`–`fig9`, 300 DPI PNG + vector PDF).

### 144-Day Untouched Test (`2022–2024`) & Supervised `Cond-UNet` Comparison

| Regime & Split (144 Days) | OK | KED | Cond-UNet (11.3M) | **FM-FlowDPS (Zero-Shot)** | FM − KED (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Grid · Random 50% | 3.455 °C | 1.167 °C | 0.704 °C | **0.867 °C** | **−0.300 [−0.360, −0.241]** |
| Grid · Valais block | 3.686 °C | 1.356 °C | 0.854 °C | **1.155 °C** | **−0.201 [−0.303, −0.100]** |
| Grid · Alpine >1,500 m | 6.675 °C | 2.232 °C | 1.507 °C | **1.597 °C** | **−0.635 [−0.820, −0.453]** |
| Real SMN · Random 50% (Adj) | 3.890 °C | 1.183 °C | 1.048 °C | **1.133 °C** | −0.051 [−0.105, +0.003] |
| **Real SMN · Winter DJF (36d)** | — | 1.747 °C | 1.433 °C | **1.374 °C** | **−0.373 [−0.497, −0.248]** |
| **Real SMN · Alpine >1,500 m (Adj)** | 7.610 °C | 1.918 °C | 1.683 °C | **1.703 °C** | **−0.215 [−0.350, −0.082]** |

Zero-shot `FM-FlowDPS` beats the supervised `Cond-UNet` on real Winter stations (`1.37` vs. `1.43 °C`), statistically ties it on real Alpine peaks (`1.70` vs. `1.68 °C`), stays **2.1× sharper** spatially (`PSD 0.075` vs. `0.162`), and avoids OOD calibration collapse (`SSR 0.89–0.94` vs. `0.66`). See [fig9_cond_unet_and_144d_ci.png](docs/poster_figures/fig9_cond_unet_and_144d_ci.png).

### 1 km Daily Precipitation Extension (`RhiresD`, `log1p` OT-CFM, `2022–2024` Test)

| Regime & Split | OK (`log1p`) CSI>10 / RMSE | KED (`log1p`) CSI>10 / RMSE | **FM-FlowDPS CSI>10 / RMSE** | PSD Err (`OK → Ours`) |
| :--- | :---: | :---: | :---: | :---: |
| Grid · Random 50% | 0.666 / 2.44 mm | 0.639 / 2.87 mm | **0.695 (+9%)** / 2.77 mm | 0.29 → **0.13** |
| Grid · Valais block | 0.454 / 3.40 mm | 0.284 / 3.65 mm | **0.473 (+67%)** / **3.24 mm** | 0.24 → **0.09** |
| Grid · Alpine >1,500 m | 0.606 / 2.85 mm | 0.542 / 4.52 mm | **0.732 (+35%)** / **2.59 mm** | 0.27 → **0.11** |
| Real SMN · Random 50% | 0.558 / 3.31 mm | 0.539 / 3.67 mm | **0.620 (+15%)** / 3.66 mm | 0.32 → **0.13** |

On the `2023-11-14` Alpine storm (`max 97.7 mm/day`), `FM-FlowDPS` cuts RMSE **−54%** vs. `KED` (`5.49` vs. `11.95 mm`; `OK 8.69 mm`) and wins the `2023-08-27` flood (`11.87` vs. `14.11 mm`). See [fig8_1km_rhiresd_precipitation.png](docs/poster_figures/fig8_1km_rhiresd_precipitation.png).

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
├── configs/                  # Experiment configs (tabsd_2km.yaml, tabsd_1km.yaml, rhiresd_1km.yaml)
├── docs/
│   ├── figures/              # FlowDPS 1 km GIF/MP4 & 2 km diagnostics
│   ├── poster/               # Interactive posterskill A0 USI poster (index.html, A0 PDF, PNG)
│   └── poster_figures/       # 9 publication figures (300 DPI PNG + editable vector PDF)
├── scripts/
│   ├── download_ogd.py       # MeteoSwiss OGD STAC (TabsD, RhiresD, SMN) + swisstopo DEM
│   ├── preprocess.py         # TabsD LV95 alignment, 7 terrain channels, 1 km & 2 km datasets
│   ├── preprocess_rhiresd.py # 1 km RhiresD alignment + SwissMetNet rre150d0 extraction
│   ├── run_kriging.py        # Ordinary Kriging (OK) & KED benchmarks (1 km / 2 km)
│   ├── train_fm.py           # OT-CFM 2D U-Net training (TabsD, RhiresD, ablations)
│   ├── train_cond_unet.py    # 11.3M supervised Conditional U-Net baseline
│   ├── run_guidance.py       # FlowDPS, FlowDPS (Elev-Adj), and PnP-Flow inference
│   ├── eval_rhiresd.py       # 1 km RhiresD benchmark (OK/KED/FlowDPS + Alpine storms)
│   ├── eval_tabsd_expanded.py # 144-day TabsD benchmark with paired bootstrap 95% CIs
│   └── make_*_figures.py     # Poster, publication, and FlowDPS GIF generators
├── src/swiss_climate_flow/
│   ├── data/                 # Unified TabsD/RhiresD ClimateDataset, LV95 geometry, bilinear A(x)
│   ├── models/               # Terrain-conditioned Patch4 U-Net (w/ FiLM refine) & OT-CFM
│   ├── guidance/             # FlowDPS (PiGDM-style) & PnP-Flow posterior samplers
│   ├── baselines/            # Ordinary Kriging, Ridge-stabilized KED, and Cond-UNet utils
│   ├── eval/                 # Splits, RMSE/CRPS/CSI/PSD/bootstrap CIs, publication plotting
│   └── utils.py              # Device selection, seeding, YAML config loader
└── tests/                    # Automated pytest suite (9/9 passing)
```

## Data Sources, Attribution & License

- **Code License**: Released under the [MIT License](LICENSE) (© 2026 Ferdinando Giordano & Gianluca Viviano, Università della Svizzera italiana, Lugano).
- **MeteoSwiss Open Government Data (OGD)**: `ch.meteoschweiz.ogd-surface-derived-grid` (`TabsD`, `RhiresD`) and `ch.meteoschweiz.ogd-smn` (`SwissMetNet` `tre200d0`, `rre150d0`), accessed via `https://data.geo.admin.ch/api/stac/v1` under Swiss OGD / CC BY 4.0 terms. **Source: MeteoSwiss.**
- **swisstopo Elevation**: `ch.swisstopo.swissaltiregio` aligned to the 1 km LV95 (`EPSG:2056`) grid under Swiss OGD terms. **Source: Federal Office of Topography swisstopo.**
- Raw and processed climate datasets are excluded from version control; run `scripts/download_ogd.py` and `scripts/preprocess.py` to reproduce locally.
