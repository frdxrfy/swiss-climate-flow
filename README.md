# Swiss Climate Field Reconstruction via Flow Matching

This project reconstructs daily Swiss temperature maps from sparse ground station measurements. We train a terrain-conditioned Flow Matching model on historical daily gridded fields (`TabsD`). At inference time, we apply training-free guidance (`FlowDPS` and `PnP-Flow`) to match observed `SwissMetNet` station values. We compare all reconstructions against Ordinary Kriging (`OK`) and Kriging with External Drift (`KED`).

## Glossary

- **TabsD:** MeteoSwiss daily mean temperature analysis on a 1 km Swiss LV95 grid.
- **SwissMetNet:** MeteoSwiss automatic ground weather station network (`tre200d0` daily mean temperature).
- **OK:** Ordinary Kriging baseline using station coordinates only.
- **KED:** Kriging with External Drift baseline using elevation and coordinates as a linear trend.
- **FlowDPS:** Gradient-based posterior guidance for Flow Matching models.
- **PnP-Flow:** Gradient-free proximal guidance for Flow Matching models.
- **RMSE:** Root Mean Squared Error in degrees Celsius. Lower values mean better accuracy.
- **CRPS:** Continuous Ranked Probability Score in degrees Celsius. Lower values mean better uncertainty estimates.

## Quick Start (Offline Evaluation on Bundled Cases)

The `cases/` directory contains 12 real `dev` days (the 15th of each month in 2020), 148 aligned stations, terrain features, and `float16` EMA weights. You can run the full evaluation loop offline without downloading the 4.4 GB raw archive.

1. Install Python dependencies:
   ```bash
   uv sync
   ```
2. Run the unit tests:
   ```bash
   uv run pytest
   ```
3. Run the evaluation loop on the 12 bundled `dev` cases (50% hidden stations):
   ```bash
   uv run python scripts/run_eval.py --mode sample
   ```
4. Append new runs to `log.csv` with the `--append-log` flag:
   ```bash
   uv run python scripts/run_eval.py --mode sample --append-log
   ```

The script prints held-out station `RMSE`, `CRPS`, 90% interval coverage, full-grid `RMSE`, spatial gradient ratio, and `PSD` error for `OK`, `KED`, `PnP-Flow`, and `FlowDPS`. On Apple M4 Pro (`mps`), all four methods finish in under 45 seconds. On CPU, pass `--methods ok ked` for a 2-second Kriging run, or `--ensemble-size 4` to run Flow Matching faster.

## Full Pipeline Reproduction (1991 to 2024)

Run these commands to rebuild the complete 34-year dataset (12,419 days) and retrain from scratch:

1. Verify PyTorch device and geospatial imports:
   ```bash
   uv run python scripts/check_env.py
   ```
2. Download `TabsD` (1991 to 2024), `SwissMetNet` daily CSV files, and the aligned 1 km swisstopo DEM:
   ```bash
   uv run python scripts/download_ogd.py --start-year 1991 --end-year 2024
   ```
3. Align coordinates, compute 7 terrain channels, and build the 1 km and 2 km datasets:
   ```bash
   uv run python scripts/preprocess.py
   ```
4. Run the full 36-day `dev` Kriging benchmark across all 11 hold-out splits and both regimes:
   ```bash
   uv run python scripts/run_kriging.py
   ```
5. Train the 2 km terrain-conditioned Flow Matching model (35 epochs, about 69 minutes on Apple M4 Pro):
   ```bash
   uv run python scripts/train_fm.py --config configs/tabsd_2km.yaml
   ```
6. Run the full 36-day `dev` guidance benchmark and create all comparison plots:
   ```bash
   uv run python scripts/run_guidance.py --skip-tune
   ```

## Experiment Log and Packaging

- `log.csv` tracks one row per run using these columns: `date,commit,label,split,cases,partial,mean_score,correct,cost_usd,note`.
- All `dev` runs use 2019 to 2021. The `test` split (2022 to 2024) remains untouched until final evaluation.
- Run `uv run python scripts/build_milestone_zip.py` to build a clean zip archive without `.venv/`, `.env`, `data/`, or `outputs/`.

## Current 2 km Dev Results (36 Days, 50% Hidden Stations)

| Regime | Method | Station RMSE (°C) | Station CRPS (°C) | Full-Grid RMSE (°C) | PSD Log10 Error |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Grid-consistent | OK | 2.869 | 1.559 | 3.009 | 1.023 |
| Grid-consistent | KED | 1.113 | 0.554 | 1.038 | 0.041 |
| Grid-consistent | PnP-Flow | 1.657 | 0.999 | 1.714 | 0.030 |
| Grid-consistent | **FlowDPS** | **0.775** | **0.413** | **0.714** | **0.005** |
| Real stations | OK | 3.742 | 2.017 | 3.444 | 1.223 |
| Real stations | KED | **1.442** | **0.712** | 1.162 | 0.057 |
| Real stations | **FlowDPS** | 1.573 | 0.910 | **0.903** | **0.036** |

Read [docs/TEAMMATE_REPORT.md](docs/TEAMMATE_REPORT.md) for all 6 diagnostic plots, challenges, and Week 2 tasks. Read [docs/OPERATING_PLAN.md](docs/OPERATING_PLAN.md) for the full project schedule.

## Repository Layout

```text
swiss-climate-flow/
├── cases/                    # Bundled 12-day dev sample and fp16 EMA weights (~10 MB)
├── configs/                  # YAML configs for 2 km and 1 km experiments
├── docs/                     # Operating plan, teammate report, and benchmark plots
├── scripts/                  # CLI scripts for data, training, evaluation, and zip export
├── src/swiss_climate_flow/   # Core library (data, models, guidance, baselines, eval)
├── tests/                    # Automated pytest checks
├── log.csv                   # Experiment run log
└── pyproject.toml            # Project metadata and locked dependencies
```

## Data Attribution

- **MeteoSwiss Open Government Data:** Collections `ch.meteoschweiz.ogd-surface-derived-grid` and `ch.meteoschweiz.ogd-smn` at `https://data.geo.admin.ch/api/stac/v1`. Source: MeteoSwiss.
- **swisstopo Elevation:** Collection `ch.swisstopo.swissaltiregio` aligned to the 1 km LV95 (`EPSG:2056`) grid. Source: swisstopo.
