# Swiss Climate Field Reconstruction via Flow Matching

MSc Generative AI course project: reconstructing daily $1\,\text{km} \times 1\,\text{km}$ temperature (`TabsD`) — and optionally precipitation (`RhiresD`) — maps across Switzerland from sparse `SwissMetNet` ground station measurements using MeteoSwiss Open Government Data (OGD).

We train a **terrain- and season-conditioned Optimal Transport Conditional Flow Matching (OT-CFM)** prior on historical daily gridded climate analyses, apply **inference-time guidance** (FlowDPS / Pokle-style gradient guidance & PnP-Flow) to condition on sparse observed stations, and benchmark against **Ordinary Kriging (OK)** and **Kriging with External Drift (KED)**.

See [docs/OPERATING_PLAN.md](docs/OPERATING_PLAN.md) for the full 14-day, two-person operating plan, methodology, and milestones.

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
uv sync

# 2. Verify PyTorch MPS / CUDA / CPU and core geo/ML imports
uv run python scripts/check_env.py

# 3. Run tests
uv run pytest
```

## Repository Structure

```text
swiss-climate-flow/
├── configs/                  # Experiment configs (2 km prototype & 1 km full-res)
├── docs/                     # Operating plan & project notes
├── notebooks/                # EDA & paper/presentation figures
├── scripts/                  # CLI entrypoints (env check, data, training, eval)
├── src/swiss_climate_flow/
│   ├── data/                 # MeteoSwiss OGD loaders, LV95 grid alignment, station operators
│   ├── models/               # Terrain-conditioned 2D U-Net & OT-CFM training/ODE sampling
│   ├── guidance/             # Inference-time guidance (FlowDPS/Pokle, PnP-Flow)
│   ├── baselines/            # Ordinary Kriging (OK) & Kriging with External Drift (KED)
│   ├── eval/                 # Hold-out splits & metrics (RMSE, MAE, CRPS, PSD, coverage)
│   └── utils.py              # Device selection, seeding, YAML config loading
└── tests/                    # Unit & smoke tests
```

## Data Sources & Attribution

- **MeteoSwiss Open Government Data (OGD)**: `ch.meteoschweiz.ogd-surface-derived-grid` (`TabsD`, `RhiresD`) and `ch.meteoschweiz.ogd-smn` (`SwissMetNet`), accessed via `https://data.geo.admin.ch/api/stac/v1`. Source: MeteoSwiss.
- **swisstopo Elevation**: Digital elevation model aligned to the MeteoSwiss 1 km LV95 (`EPSG:2056`) grid. Source: swisstopo.
