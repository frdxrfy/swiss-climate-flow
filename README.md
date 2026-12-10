# Swiss Climate Field Reconstruction via Flow Matching

[![License: MIT](https://img.shields.io/badge/License-MIT-111111.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-2C4A6E.svg)](pyproject.toml)
[![USI Lugano](https://img.shields.io/badge/USI%20Lugano-MSc%20Generative%20AI-FFCC52.svg)](docs/poster/swiss_climate_flow_poster_a0.pdf)

Reconstructing daily $1\,\text{km} \times 1\,\text{km}$ temperature (`TabsD`) and precipitation (`RhiresD`) maps across Switzerland from sparse `SwissMetNet` ground station measurements using **MeteoSwiss Open Government Data (OGD)** and **swisstopo** topography.

![1 km Swiss Temperature Reconstruction via Flow Matching (FlowDPS)](docs/figures/flowdps_reconstruction.gif)

We train a **terrain- and season-conditioned Optimal Transport Conditional Flow Matching (OT-CFM)** prior (`11.3M` Patch4 U-Net + full-resolution FiLM refinement head) on 28 years of historical daily fields (`1991–2018`). The prior never sees station data during training: at inference time we condition it on the observed stations with **FM-FlowDPS**, a training-free gradient guidance through the one-step denoised estimate with ΠGDM-style covariance weighting (following Pokle et al., 2024), plus a daily lapse-rate elevation adjustment for real point stations. We compare against **Ordinary Kriging (OK)**, **Kriging with External Drift (KED)**, and an equal-capacity **supervised Conditional U-Net** on untouched `2022–2024` test years.

**In short:** FM-FlowDPS clearly beats kriging, most of all in winter and in the Alps, but the supervised Cond-UNet is more accurate (by 0.1–0.4 °C RMSE). In exchange, FM offers a prior trained without any station data, realistic sample maps, and well-calibrated ensembles on grid-consistent splits.

## 1 km Test Results (`2022–2024`, 36 Stratified Days)

**Held-out station RMSE (°C)**. Lower is better; best per row in bold.

| Regime | Hidden stations | OK | KED | Cond-UNet | FM-FlowDPS (ours) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Grid-consistent | Random 20% | 3.734 | 1.210 | **0.688** | 0.846 |
| Grid-consistent | Random 50% | 3.483 | 1.196 | **0.740** | 0.921 |
| Grid-consistent | Random 80% | 3.625 | 1.287 | **0.806** | 1.161 |
| Grid-consistent | Regional (Valais) | 3.801 | 1.420 | **0.916** | 1.327 |
| Grid-consistent | High-Alt (>1,500 m) | 6.867 | 1.981 | **1.557** | 1.742 |
| Real stations¹ | Random 50% | 3.927 | 1.325 | **1.099** | 1.177 |
| Real stations¹ | Regional (Valais) | 4.150 | 1.517 | **1.280** | 1.637 |
| Real stations¹ | High-Alt (>1,500 m) | 7.791 | 2.182 | **1.634** | 1.844 |

**Full-grid RMSE against `TabsD` (°C)**

| Regime | Hidden stations | OK | KED | Cond-UNet | FM-FlowDPS (ours) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Grid-consistent | Random 20% | 3.378 | 1.087 | **0.559** | 0.789 |
| Grid-consistent | Random 50% | 3.594 | 1.151 | **0.620** | 0.909 |
| Grid-consistent | Random 80% | 3.809 | 1.244 | **0.724** | 1.173 |
| Grid-consistent | Regional (Valais) | 3.363 | 1.102 | **0.588** | 0.921 |
| Grid-consistent | High-Alt (>1,500 m) | 4.787 | 1.421 | **1.086** | 1.241 |
| Real stations¹ | Random 50% | 3.827 | 1.216 | **0.803** | 0.939 |
| Real stations¹ | Regional (Valais) | 3.491 | 1.178 | **0.736** | 0.930 |
| Real stations¹ | High-Alt (>1,500 m) | 5.076 | 1.478 | **1.094** | 1.195 |

Random splits are averaged over 3 station layouts for every method. *Grid-consistent*: observations are `TabsD` sampled at the station locations. *Real stations*: observations are the measured `SwissMetNet` daily means. FM-FlowDPS uses `K = 12` ensemble members and guidance settings chosen on the validation years only (`sweep_guidance.py` → `configs/guidance_1km.json`): guidance scale `3.5`, observation noise `0.03` (grid-consistent) and `0.015` (real stations).

¹ On real stations both neural models use the daily lapse-rate elevation adjustment (Elev-Adj). Without it FM-FlowDPS is clearly worse on real stations, e.g. `2.579` instead of `1.844 °C` above 1,500 m (earlier run with guidance scale 3.0 and observation noise 0.12).

## 144 Test Days (`2022–2024`) and Supervised `Cond-UNet` Comparison

**Held-out station RMSE (°C)** over 144 seasonally stratified test days, one station layout per split (`random_50_s0`), FM-FlowDPS with the validation-selected guidance and `K = 8`. KED uses the elevation that matches each regime². The last column is the paired bootstrap 95% CI of the daily RMSE difference (bold when it excludes zero).

| Regime & split (144 days) | OK | KED | Cond-UNet | FM-FlowDPS (ours) | FM − KED (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Grid-consistent · Random 50% | 3.455 | 1.110 | **0.704** | 0.867 | **−0.243 [−0.304, −0.186]** |
| Grid-consistent · Regional (Valais) | 3.686 | 1.287 | **0.854** | 1.155 | **−0.132 [−0.246, −0.025]** |
| Grid-consistent · High-Alt (>1,500 m) | 6.675 | 1.770 | **1.507** | 1.597 | **−0.173 [−0.316, −0.032]** |
| Real stations¹ · Random 50% | 3.890 | 1.183 | **1.048** | 1.132 | −0.051 [−0.105, +0.003] |
| Real stations¹ · Random 50%, winter (DJF, 36 days) | 3.507 | 1.747 | 1.433 | **1.374** | **−0.373 [−0.497, −0.248]** |
| Real stations¹ · High-Alt (>1,500 m) | 7.610 | 1.918 | **1.683** | 1.703 | **−0.214 [−0.349, −0.081]** |

See [fig9_cond_unet_and_144d_ci.png](docs/poster_figures/fig9_cond_unet_and_144d_ci.png) and the Cond-UNet discussion under Key Findings.

## Daily Precipitation (`RhiresD`, `log1p` OT-CFM, `2022–2024` Test)

**Held-out station scores.** Random splits are averaged over 3 station layouts. CSI > 10 mm/day: higher is better (change vs. KED in brackets). RMSE and PSD error: lower is better.

| Regime & Split | OK (`log1p`) CSI>10 / RMSE | KED (`log1p`) CSI>10 / RMSE | **FM-FlowDPS CSI>10 / RMSE** | PSD Err (`OK → Ours`) |
| :--- | :---: | :---: | :---: | :---: |
| Grid · Random 50% | 0.666 / 2.44 mm | 0.639 / 2.87 mm | **0.695 (+9%)** / 2.77 mm | 0.29 → **0.13** |
| Grid · Valais block | 0.454 / 3.40 mm | 0.284 / 3.65 mm | **0.473 (+67%)** / **3.24 mm** | 0.24 → **0.09** |
| Grid · Alpine >1,500 m | 0.606 / 2.85 mm | 0.542 / 4.52 mm | **0.732 (+35%)** / **2.59 mm** | 0.27 → **0.11** |
| Real SMN · Random 50% | 0.558 / 3.31 mm | 0.539 / 3.67 mm | **0.620 (+15%)** / 3.66 mm | 0.32 → **0.13** |

On the `2023-11-14` Alpine storm (`max 97.7 mm/day`), `FM-FlowDPS` cuts RMSE **−54%** vs. `KED` (`5.49` vs. `11.95 mm`; `OK 8.69 mm`) and wins the `2023-08-27` flood (`11.87` vs. `14.11 mm`). Both are single-day case studies; `log1p` OK has the lowest grid RMSE on every split (see Key Findings). See [fig8_1km_rhiresd_precipitation.png](docs/poster_figures/fig8_1km_rhiresd_precipitation.png).

## Key Findings

- **FM vs. kriging.** FM-FlowDPS has a lower held-out station RMSE than KED on all five grid-consistent splits and on real stations above 1,500 m. Over 144 seasonally stratified test days (paired bootstrap, 95% CI)² the difference is `−0.24 °C [−0.30, −0.19]` on grid-consistent 50% hidden and `−0.21 °C [−0.35, −0.08]` on real stations above 1,500 m. It is not better everywhere: on real stations with 50% hidden the difference is not significant (`−0.05 °C [−0.10, +0.00]`), KED is better in summer (JJA: `+0.17 °C [+0.11, +0.24]`), and in Valais with real stations KED is on par or better.
- **Winter is where FM helps most.** Over the 144 test days with 50% hidden, winter (DJF) station RMSE drops from `1.52 °C` (KED) to `0.99 °C` (`−35%`) on grid-consistent observations and from `1.75 °C` to `1.37 °C` (`−21%`) on real stations. In summer the two are tied (grid-consistent) or KED is better (real stations). Cold-air pooling and valley inversions are a likely reason: a valley-position covariate helps KED mainly in winter (next point), but it closes only 9–19% of this winter gap.
- **Does FM win only because it sees more terrain?** FM sees seven terrain channels, while the KED drift uses only elevation and coordinates. We therefore tried 28 KED variants whose drift also includes slope, aspect, and a topographic position index (TPI: elevation minus the mean elevation within 2–20 km, negative in valley bottoms), selected on the validation years only (`select_ked_covariates.py`). No terrain variant beats plain KED on average: the best validation score (`1.546 °C` mean RMSE) is plain KED with a stronger ridge, essentially equal to the default (`1.547 °C`), and the best variant with terrain covariates scores `1.549 °C`. TPI helps in the random and Valais splits but hurts the extrapolation above 1,500 m. The KED in the tables is therefore the validated kriging choice. As a secondary test analysis, KED + TPI (20 km) helps KED in winter (`−0.05 °C` grid-consistent, `−0.07 °C` real stations, both significant), yet FM stays better on grid-consistent 50% (`−0.24 °C [−0.29, −0.18]`) and above 1,500 m (grid `−0.21 [−0.36, −0.07]`, real `−0.18 [−0.33, −0.05]`). In Valais (`−0.08 [−0.19, +0.02]`) and on real stations at 50% (`−0.02 [−0.07, +0.03]`) the difference is not significant.
- **FM vs. supervised Cond-UNet.** The Cond-UNet uses the same `11.3M` backbone but is trained end-to-end to map station observations to fields. It is more accurate: lower station RMSE on all 8 splits above (by `0.08–0.41 °C`) and lower grid RMSE everywhere. Over 144 days the gap is `+0.16 °C [+0.13, +0.20]` (grid-consistent, 50%) and `+0.08 °C [+0.05, +0.12]` (real, 50%). Above 1,500 m the two are statistically tied (grid `+0.09 [−0.04, +0.21]`, real `+0.02 [−0.08, +0.12]`).
- **What FM offers in exchange.**
  - *No station data in training.* The prior only sees gridded fields; stations enter at inference through the observation operator. The same checkpoint can therefore in principle be reused with a different station network or observation type without retraining, while the Cond-UNet needs paired training data for each setting.
  - *Realistic samples.* Each ensemble member keeps the fine-scale spatial structure of `TabsD` (log-PSD error `0.075` for an FM sample vs. `0.162` for the Cond-UNet mean map, real stations above 1,500 m). The Cond-UNet outputs a single smooth mean map with per-pixel uncertainty.
  - *Calibrated ensembles on grid-consistent splits.* With the finite-ensemble correction (`K = 12` members), the spread-skill ratio is `1.03` at 50% hidden, `0.98` in Valais and `1.03` above 1,500 m (ideal = 1), and the rank-based 90% coverage is `0.89–0.91`. Above 1,500 m both baselines are over-confident: spread-skill `0.66` (Cond-UNet) and `0.51` (KED), 90% coverage `0.73` and `0.57`.
- **Daily precipitation (`RhiresD`, `log1p` OT-CFM).** Same backbone, trained on `log1p` fields. FM-FlowDPS has the best heavy-rain detection at held-out stations (`CSI > 10 mm/day`) on 5 of 7 splits, for example `0.73` vs. `0.61 / 0.54` (OK / KED) above 1,500 m and `0.62` vs. `0.56 / 0.54` on real `rre150d0` stations. Its samples also keep realistic spatial structure (log-PSD error 2–2.7× lower than OK on 6 of 7 splits). However, `log1p` OK has the lowest grid RMSE on all splits and the lowest station RMSE on 4 of 7, and with 80% of the stations hidden FM is the weakest of the three. The `2023-11-14` Alpine storm (`5.49` vs. `11.95 mm` RMSE against KED) is a single-day case study.
- **Negative result: PnP-Flow.** With the current hyperparameters, our PnP-Flow implementation (Martin et al., ICLR 2025) does not work in this setting: held-out station RMSE is `3.4–4.3 °C` on the grid-consistent splits, close to OK. All FM numbers above use FM-FlowDPS.
- **Poster & figures**: See [docs/poster/swiss_climate_flow_poster_a0.pdf](docs/poster/swiss_climate_flow_poster_a0.pdf) (vertical A0 USI poster) and [docs/poster_figures/](docs/poster_figures) (`fig1`–`fig9`, 300 DPI PNG + vector PDF).

² All 144-day KED figures use the elevation that matches each regime: grid elevation for grid-consistent pseudo-observations, station altitude for real stations (same rule as `run_kriging.py`). Earlier runs of `eval_tabsd_expanded.py` gave KED the station altitude for grid pseudo-observations too. That penalized KED and overstated FM's grid-consistent gains (`−0.30` instead of `−0.24 °C` at 50% hidden, `−0.64` instead of `−0.17 °C` above 1,500 m). The script is now fixed; real-station results are unchanged.

## Limitations

- **The reference grid is itself an interpolation.** `TabsD` is a MeteoSwiss analysis derived from the `SwissMetNet` network. Grid-consistent scores therefore measure how well each method reproduces that analysis, and the FM prior learns its statistics.
- **Under-dispersed on real stations.** On real stations the FM ensembles are too narrow (spread-skill ratio `0.80` at 50% hidden and in Valais, vs. `0.94` / `0.84` for KED). The observation noise does not fully cover the mismatch between a point station and a 1 km grid cell, and tuning it does not fix this: every setting tried on the validation years stays at `0.68–0.74`.
- **Guidance selection.** The guidance settings were selected on one station layout (`random_50_s0`) with `K = 8`. On real stations all observation-noise values tried are within `0.01 °C` of each other on the validation years, so that choice hardly matters.
- **Confidence intervals.** The 144-day bootstrap resamples days for a single station layout (`random_50_s0`). It does not capture the variability across station layouts.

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

# 6. Select FM guidance on Validation only, then run the 1 km Test once with it (K = 12)
uv run python scripts/sweep_guidance.py
uv run python scripts/run_guidance.py --ckpt checkpoints/tabsd_1km_main_best.pt --eval-split test --regimes grid_consistent --methods flow_dps --guidance-config configs/guidance_1km.json --ensemble-size 12 --tag tabsd_1km_tuned_test_gc
uv run python scripts/run_guidance.py --ckpt checkpoints/tabsd_1km_main_best.pt --eval-split test --regimes real_station --methods flow_dps --include-elev-adj --elev-adj-only --splits random_50_s0 random_50_s1 random_50_s2 regional_valais high_alt_1500m --guidance-config configs/guidance_1km.json --ensemble-size 12 --tag tabsd_1km_tuned_test_real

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
uv run python scripts/eval_tabsd_expanded.py --per-month 4 --guidance-config configs/guidance_1km.json --tag tuned
uv run python scripts/make_overnight_figures.py

# 10. Optional: KED with terrain covariates (selected on Validation) + regime-consistent 144-day KED
uv run python scripts/select_ked_covariates.py
uv run python scripts/run_kriging.py --resolution 1 --eval-split test --methods ked_terrain --ked-terrain-config configs/ked_terrain_tpi20.json --tag ked_tpi20
uv run python scripts/eval_ked_terrain_144d.py --per-day-csv outputs/tabsd_1km_test_144d_tuned_per_day.csv --ked-terrain-config configs/ked_terrain_tpi20.json --tag tuned_ked_tpi20
```

## Repository Structure

```text
swiss-climate-flow/
├── configs/                      # Training YAMLs, guidance_1km.json (validation-selected), ked_terrain_tpi20.json
├── docs/
│   ├── OPERATING_PLAN.md         # 14-day project plan
│   ├── TEAMMATE_REPORT.md        # ASD-STE100 status update
│   ├── figures/                  # README figures and reconstruction GIF / MP4
│   ├── poster/                   # A0 poster (HTML source, assets, rendered PDF)
│   └── poster_figures/           # fig1–fig9 (300 DPI PNG + editable PDF)
├── scripts/
│   ├── check_env.py              # PyTorch MPS/CUDA/CPU & geospatial import check
│   ├── download_ogd.py           # MeteoSwiss OGD STAC + swisstopo DEM downloader
│   ├── preprocess.py             # LV95 alignment, terrain channels, 1 km & 2 km TabsD datasets
│   ├── preprocess_rhiresd.py     # 1 km RhiresD precipitation dataset aligned to the TabsD grid
│   ├── run_kriging.py            # OK, KED & KED_TERRAIN benchmarks (1 km / 2 km)
│   ├── select_ked_covariates.py  # Choose KED terrain covariates on Validation only
│   ├── train_fm.py               # OT-CFM 2D U-Net training (+ no_terrain / no_calendar ablations)
│   ├── run_guidance.py           # FM-FlowDPS (± Elev-Adj) and PnP-Flow inference + metrics
│   ├── sweep_guidance.py         # Choose FlowDPS guidance scale / observation noise on Validation only
│   ├── train_cond_unet.py        # Supervised Conditional U-Net baseline
│   ├── eval_tabsd_expanded.py    # 144-day Test benchmark with paired bootstrap CIs
│   ├── eval_ked_terrain_144d.py  # Adds KED_TERRAIN (and regime-consistent KED) to the 144-day benchmark
│   ├── eval_rhiresd.py           # RhiresD precipitation benchmark (log1p OK / KED / FM)
│   ├── make_poster_figures.py    # Publication figure suite (fig1–fig7)
│   ├── make_overnight_figures.py # RhiresD and 144-day figures (fig8–fig9)
│   ├── make_reconstruction_gif.py # README reconstruction GIF / MP4
│   ├── make_usi_poster_assets.py # Column-tailored figures for the A0 poster
│   └── make_poster_panorama_assets.py # Map cut-outs, station relief and Alpine skyline for the A0 poster
├── src/swiss_climate_flow/
│   ├── data/                     # Unified 1 km/2 km ClimateDataset, LV95 geometry, bilinear A(x) + lapse estimator
│   ├── models/                   # Terrain-conditioned Patch U-Net (w/ FiLM refine) & masked OT-CFM
│   ├── guidance/                 # FM-FlowDPS (ΠGDM-style) & PnP-Flow posterior samplers
│   ├── baselines/                # Ordinary Kriging, Ridge-stabilized KED (+ terrain covariates), Conditional U-Net
│   ├── eval/                     # Hold-out splits, metrics (RMSE/CRPS/Coverage/SSR/PSD), plotting style
│   └── utils.py                  # Device selection, seeding, YAML config loader
└── tests/                        # Automated pytest suite
```

## Data Sources, Attribution & License

- **Code License**: Released under the [MIT License](LICENSE) (© 2026 Ferdinando Giordano & Gianluca Viviano, Università della Svizzera italiana, Lugano).
- **MeteoSwiss Open Government Data (OGD)**: `ch.meteoschweiz.ogd-surface-derived-grid` (`TabsD`, `RhiresD`) and `ch.meteoschweiz.ogd-smn` (`SwissMetNet` `tre200d0`, `rre150d0`), accessed via `https://data.geo.admin.ch/api/stac/v1` under Swiss OGD / CC BY 4.0 terms. **Source: MeteoSwiss.**
- **swisstopo Elevation**: `ch.swisstopo.swissaltiregio` aligned to the 1 km LV95 (`EPSG:2056`) grid under Swiss OGD terms. **Source: Federal Office of Topography swisstopo.**
- Raw and processed climate datasets are excluded from version control; run `scripts/download_ogd.py` and `scripts/preprocess.py` to reproduce locally.
