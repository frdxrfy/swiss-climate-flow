# Swiss Climate Field Reconstruction via Flow Matching

MSc Generative AI course project: reconstructing daily $1\,\text{km} \times 1\,\text{km}$ temperature (`TabsD`) — and optionally precipitation (`RhiresD`) — maps across Switzerland from sparse `SwissMetNet` ground station measurements using MeteoSwiss Open Government Data (OGD).

We train a **terrain- and season-conditioned Optimal Transport Conditional Flow Matching (OT-CFM)** prior on historical daily gridded climate analyses (`1991–2018`), apply **inference-time guidance** (**FlowDPS / $\Pi$GDM-style** gradient guidance and **PnP-Flow**) to constrain generated spatial fields to match observed stations, and benchmark against **Ordinary Kriging (OK)** and **Kriging with External Drift (KED)** across held-out station experiments.

See [docs/OPERATING_PLAN.md](docs/OPERATING_PLAN.md) for the full operating plan and 14-day schedule.

## Quickstart & End-to-End Pipeline

```bash
# 1. Install dependencies
uv sync

# 2. Verify PyTorch MPS/CUDA/CPU and core geo/ML packages
uv run python scripts/check_env.py
uv run pytest

# 3. Download MeteoSwiss TabsD (1991-2024), SwissMetNet daily CSVs, and aligned 1 km DEM
uv run python scripts/download_ogd.py --start-year 1991 --end-year 2024

# 4. Preprocess into aligned 1 km & 2 km datasets + station tables + EDA
uv run python scripts/preprocess.py

# 5. Run 2 km Kriging baselines (OK & KED across all hold-out splits and both regimes)
uv run python scripts/run_kriging.py

# 6. Train terrain- & calendar-conditioned 2 km OT-CFM prior (~69 min on Mac M4 Pro MPS)
uv run python scripts/train_fm.py --config configs/tabsd_2km.yaml

# 7. Run FlowDPS & PnP-Flow guided inference benchmark + generate comparison figures
uv run python scripts/run_guidance.py --skip-tune
```

## 2 km Validation MVP Highlights (36 Seasonally Stratified Val Days, 2019–2021)

| Regime | Split | OK RMSE | KED RMSE | **FM-FlowDPS RMSE** | KED Grid RMSE | **FM-FlowDPS Grid RMSE** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Grid-Consistent | Random 20% hidden | 3.085 °C | 1.183 °C | **0.733 °C** | 0.969 °C | **0.591 °C** |
| Grid-Consistent | Random 50% hidden | 2.869 °C | 1.113 °C | **0.775 °C** | 1.038 °C | **0.714 °C** |
| Grid-Consistent | Random 80% hidden | 3.043 °C | 1.234 °C | **0.909 °C** | 1.183 °C | **0.874 °C** |
| Grid-Consistent | Regional (Valais) | 3.281 °C | 1.254 °C | **1.123 °C** | 0.968 °C | **0.716 °C** |
| Grid-Consistent | High-Alt (>1500 m) | 5.407 °C | 1.547 °C | **1.456 °C** | 1.151 °C | **1.063 °C** |
| Real Stations | Random 50% hidden | 3.742 °C | 1.442 °C | 1.573 °C* | 1.162 °C | **0.903 °C** |

*\*On real stations at 2 km, raw station RMSE reflects a `166 m` mean elevation offset between point stations and 2 km cell averages (`1.39 °C` irreducible grid-vs-station RMSE), whereas `FM-FlowDPS` still cuts full-grid RMSE by **22%** vs. KED.*

## Repository Structure

```text
swiss-climate-flow/
├── configs/                  # Experiment configs (tabsd_2km.yaml, tabsd_1km.yaml)
├── docs/                     # Operating plan & project notes
├── notebooks/                # EDA & custom presentation figures
├── scripts/
│   ├── check_env.py          # MPS/CUDA/CPU and geospatial import check
│   ├── download_ogd.py       # MeteoSwiss OGD STAC + swisstopo DEM downloader
│   ├── preprocess.py         # LV95 alignment, terrain features, 1 km & 2 km datasets
│   ├── run_kriging.py        # Ordinary Kriging (OK) & KED validation benchmark
│   ├── train_fm.py           # OT-CFM 2D U-Net training & unconditional audit
│   └── run_guidance.py       # FlowDPS & PnP-Flow guidance benchmark + figures
├── src/swiss_climate_flow/
│   ├── data/                 # Preprocessing, LV95 geometry, differentiable bilinear A(x)
│   ├── models/               # Terrain-conditioned Patch U-Net & masked OT-CFM
│   ├── guidance/             # FlowDPS (PiGDM-style) & PnP-Flow samplers
│   ├── baselines/            # Ordinary Kriging & Ridge-stabilized KED
│   ├── eval/                 # Hold-out splits & RMSE/CRPS/Coverage/PSD metrics
│   └── utils.py              # Device selection, seeding, YAML loading
└── tests/                    # Unit & smoke tests
```

## Data Sources & Attribution

- **MeteoSwiss Open Government Data (OGD)**: `ch.meteoschweiz.ogd-surface-derived-grid` (`TabsD`) and `ch.meteoschweiz.ogd-smn` (`SwissMetNet`), accessed via `https://data.geo.admin.ch/api/stac/v1`. Source: MeteoSwiss.
- **swisstopo Elevation**: `ch.swisstopo.swissaltiregio` aligned to the MeteoSwiss 1 km LV95 (`EPSG:2056`) grid. Source: swisstopo.
