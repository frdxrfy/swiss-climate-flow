# Operating Plan: Swiss Climate Field Reconstruction via Flow Matching

## 1. Project Objective & Scope

Reconstruct daily $1\,\text{km} \times 1\,\text{km}$ climate fields across Switzerland (temperature and/or precipitation) from sparse ground station observations by:
1. Learning a **terrain- and season-conditioned generative prior** over historical daily gridded climate fields using **Optimal Transport Conditional Flow Matching (OT-CFM)**.
2. Solving the sparse spatial reconstruction inverse problem at inference time via **training-free inference-time guidance** (posterior sampling constrained to observed station values).
3. Evaluating reconstruction accuracy, spatial realism, and probabilistic calibration under held-out station experiments against strong geostatistical baselines (**Ordinary Kriging** and **Kriging with External Drift / Regression Kriging**).

```mermaid
flowchart LR
    A["MeteoSwiss OGD Gridded Data (TabsD / RhiresD)"] --> C["Preprocessing & LV95 Alignment (Mask + Normalization)"]
    B["swisstopo Elevation & Terrain Features (DEM, Slope, Aspect)"] --> C
    C --> D["Terrain-Conditioned Flow Matching Prior (OT-CFM U-Net)"]
    E["SwissMetNet Sparse Stations (Observed Subset)"] --> F["Inference-Time Guidance (FlowDPS / D-Flow / PnP-Flow)"]
    D --> F
    F --> G["Ensemble of 1 km Reconstructed Fields"]
    E --> H["Kriging Baselines (OK & KED with Elevation)"]
    H --> I["Evaluation Harness (Held-Out Stations + Full Grid)"]
    G --> I
```

---

## 2. Data Sources & Pipeline Design

All datasets are publicly available under Swiss Open Government Data (OGD) in the **Swiss LV95 (`EPSG:2056`)** coordinate reference system.

| Layer | Dataset | Access Endpoint / Format | Role |
| :--- | :--- | :--- | :--- |
| **Gridded Climate Fields** | MeteoSwiss `TabsD` (daily mean temp) and/or `RhiresD` (daily precip) at 1 km | STAC API: `https://data.geo.admin.ch/api/stac/v1` — Collection `ch.meteoschweiz.ogd-surface-derived-grid` (NetCDF) | Training & validation targets for the Flow Matching prior; full-field evaluation reference |
| **Ground Stations** | MeteoSwiss SwissMetNet (`ogd-smn`) daily station observations (~160 full + ~100 precip stations) | STAC Collection `ch.meteoschweiz.ogd-smn` (per-station daily CSV + station metadata with LV95 coordinates & elevation) | Real-world sparse observations & held-out station evaluation |
| **Elevation & Terrain** | swisstopo DEM (e.g., aggregated `swissALTIRegio` / `DHM25` / Copernicus DEM resampled to exact MeteoSwiss 1 km LV95 grid) | GeoTIFF / NetCDF aligned to exact grid cell centers | Static conditioning channels: elevation, slope, aspect ($\sin/\cos$), topographic position, normalized $(x, y)$, and valid Switzerland domain mask |

### Data Engineering Decisions
- **Grid Alignment & Padding**: MeteoSwiss 1 km grids span roughly $240 \times 370$ km with `NaN` values outside Switzerland. Pad symmetrically to a U-Net-friendly size divisible by 16 or 32 (e.g., $256 \times 384$) and pass an explicit binary **valid-domain mask** $M \in \{0, 1\}^{H \times W}$. Compute the Flow Matching loss strictly over valid pixels ($M = 1$).
- **Target Representation & Normalization**:
  - *Temperature (`TabsD`)*: Standardize globally or predict residuals relative to a smooth pixel-wise seasonal climatology $\bar{T}(x, y, \text{doy})$ (optional ablation — residual modeling often sharpens fine-scale terrain structure).
  - *Precipitation (`RhiresD`)*: Heavy-tailed and zero-inflated; apply a variance-stabilizing transform such as $\tilde{r} = \log(1 + r / \tau)$ (e.g., $\tau = 1\,\text{mm}$) and clip negatives to $0$ post-inversion.
- **Leakage-Free Chronological Split**: Never split randomly by day (consecutive days are strongly correlated). Use strict year-based splits, e.g.:
  - **Train**: e.g., 1981–2017 (or 1991–2018 depending on download/storage budget)
  - **Validation**: 2018–2020 (hyperparameter tuning, guidance tuning)
  - **Test**: 2021–2024 (held-out final benchmark)

---

## 3. Modeling & Guidance Methodology

### 3.1 Terrain-Conditioned Flow Matching Prior
- **Formulation**: Straight-path Optimal Transport Conditional Flow Matching (OT-CFM):
  $$x_t = (1 - t) x_0 + t x_1, \quad x_0 \sim \mathcal{N}(0, I), \quad t \in [0, 1]$$
  with target velocity $u_t = x_1 - x_0$ and masked training objective:
  $$\mathcal{L}(\theta) = \mathbb{E}_{t, x_0, x_1} \left[ \frac{\| M \odot (v_\theta(x_t, t, c) - (x_1 - x_0)) \|_2^2}{\|M\|_1} \right]$$
- **Conditioning $c$**:
  - Spatial channels concatenated to $x_t$: standardized elevation, slope, $\sin/\cos$ aspect, normalized LV95 $(x, y)$, binary Swiss mask $M$.
  - Scalar temporal conditioning injected alongside time embedding $t$: cyclical day-of-year $(\sin(2\pi d/365), \cos(2\pi d/365))$ so the prior reflects the correct seasonal regime.
- **Backbone**: Lightweight 2D U-Net with residual blocks, sinusoidal time + calendar embeddings, and self-attention at coarse bottleneck resolutions (fast to train on a single GPU and well-suited for pixel-aligned terrain inputs).
- **Sampling**: RK4 or midpoint ODE solver (20–50 NFE) for unconditional sanity checks.

### 3.2 Inference-Time Guidance (Core GenAI Component)
Given observed station vector $y \in \mathbb{R}^{N_{\text{obs}}}$ and linear observation operator $\mathcal{A}$ (bilinear interpolation or nearest-cell extraction at station coordinates):
$$y = \mathcal{A}(x_1) + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma_y^2 I)$$

We will implement and compare **two complementary training-free guidance methods**:
1. **Gradient-Based Flow Posterior Guidance (Pokle et al. / FlowDPS / $\Pi$GDM-style)**:
   - At each ODE step $t$, form the one-step clean prediction $\hat{x}_1(x_t) = x_t + (1 - t) v_\theta(x_t, t, c)$.
   - Compute the data-consistency gradient $g_t = \nabla_{x_t} \| y - \mathcal{A}(\hat{x}_1(x_t)) \|_2^2$ via backprop through $v_\theta$, and add a time-weighted guidance drift to the velocity field.
   - *Pros*: Single forward trajectory per sample, fast ensemble generation.
2. **Noise-Space Optimization (D-Flow) or Plug-and-Play Flow (PnP-Flow)**:
   - *D-Flow*: Optimize initial latent $x_0$ directly via L-BFGS / Adam through a short (e.g., 5–10 step) differentiable ODE integration to minimize $\| y - \mathcal{A}(\Phi(x_0)) \|_2^2 + \lambda R(x_0)$.
   - *PnP-Flow*: Alternating flow denoising and closed-form proximal data projection at observed coordinates (no backprop through the U-Net required — very memory-efficient).
   - *Pros*: Tighter constraint satisfaction at stations and strong baseline for comparing speed vs. accuracy tradeoffs.

### 3.3 Geostatistical Baselines (Kriging)
To ensure a credible scientific comparison in Alpine terrain, we will implement two Kriging baselines (e.g., via `PyKrige` / `GSTools`):
1. **Ordinary Kriging (OK)**: Pure spatial interpolation with fitted variogram (baseline that ignores topography).
2. **Kriging with External Drift (KED) / Regression Kriging (RK)**: Uses elevation (and coordinates) as an external linear drift plus Kriging on the residuals — the standard operational geostatistical benchmark for mountainous climates.

---

## 4. Evaluation Protocol & Metrics

> [!IMPORTANT]
> **Addressing Station-vs-Grid Mismatch**: MeteoSwiss `TabsD`/`RhiresD` are 1 km gridded analyses, while `SwissMetNet` stations are point sensors whose exact elevation can differ from the 1 km cell average. We will run **two complementary evaluation regimes** so this discrepancy is measured rather than hidden:
> 1. **Grid-Consistent Regime**: Extract station observations directly from the held-out gridded field at real SwissMetNet coordinates (clean inverse-problem benchmark).
> 2. **Real-Station Regime**: Condition on actual `SwissMetNet` daily CSV measurements and evaluate against held-out real stations (and full grid), tuning observation noise $\sigma_y$ appropriately.

### Hold-Out Experimental Splits
1. **Sparsity Sweep (Random Station Hold-Out)**: Repeat across multiple seeds, hiding **20%**, **50%**, and **80%** of stations to evaluate graceful degradation as measurements become sparse.
2. **Spatial-Block / Regional Hold-Out**: Mask an entire geographic region (e.g., Valais, Graubünden, or Ticino) to test whether the generative prior leverages terrain + learned spatial covariance better than Kriging under spatial extrapolation.
3. **High-Altitude Hold-Out**: Hold out stations above $1500\,\text{m}$ to test terrain-aware extrapolation (e.g., winter inversions, Alpine lapse rates).

### Metrics Suite
- **Pointwise Accuracy** (at held-out stations & full grid): RMSE, MAE, Bias, $R^2$.
- **Regime / Extreme Slices**: Seasonal RMSE (DJF vs. JJA), high-altitude RMSE ($>1500\,\text{m}$), and tail/extreme-day RMSE (top/bottom 5% anomalies).
- **Spatial Realism**: Radially Averaged Power Spectral Density (PSD) and spatial gradient magnitude comparison against ground truth (Kriging typically over-smooths fine-scale spatial variability).
- **Probabilistic Quality** (from $K = 16\text{–}32$ ensemble samples per day vs. Kriging variance):
  - Continuous Ranked Probability Score (**CRPS**)
  - Spread-Skill Ratio & 90% Prediction Interval Coverage

---

## 5. Phased Execution Plan & Milestones

| Phase | Goal | Key Deliverables | Exit Criteria |
| :--- | :--- | :--- | :--- |
| **Phase 0: Scoping & Setup** | Lock in variable choice, compute setup, and repo scaffolding | Project repo, environment (`pyproject.toml` / `uv`), experiment tracking config (W&B or local logs), locked scope | Clean reproducible dev environment & agreed scope |
| **Phase 1: Data & EDA** | Fetch MeteoSwiss OGD grids, SwissMetNet stations, and aligned 1 km DEM | Download scripts, aligned Zarr/NetCDF/NPZ dataset, EDA notebook/plots (missingness, elevation mismatch, seasonal stats) | Verified train/val/test tensors + station lookup tables |
| **Phase 2: Evaluation Harness & Kriging** | Build standardized hold-out splits and geostatistical baselines | Unified `evaluate.py`, OK & KED baselines across all hold-out splits and metrics | Reproducible baseline benchmark table on Val & Test |
| **Phase 3: Flow Matching Prior** | Train terrain- & calendar-conditioned OT-CFM U-Net | Training pipeline, checkpoints, unconditional sample audit (visuals, seasonal mean/std, PSD vs. truth) | Unconditional samples match real spatial spectra & terrain structure |
| **Phase 4: Inference-Time Guidance** | Implement & tune zero-shot conditional samplers | Gradient guidance (FlowDPS/Pokle-style) + D-Flow/PnP-Flow implementations; guidance strength & step-size sweeps on Val | Guided reconstructions match observed stations & improve over OK on Val |
| **Phase 5: Full Benchmarking & Ablations** | Run full Test-set evaluation & diagnostic ablations | Full comparison tables (FM vs. OK vs. KED), sparsity curves, ablation on terrain conditioning & calendar conditioning, ensemble UQ plots | Complete quantitative + qualitative results ready for report |
| **Phase 6: Report & Packaging** | Produce publication-grade figures, final report, and clean repo | Map visualizations (truth, Kriging, FM mean, FM samples, error & uncertainty maps), reproducible README, slides/paper | Submission-ready MSc project |

---

## 6. Proposed Repository Structure

```text
swiss-climate-flow/
├── configs/                 # Hydra/YAML configs (data, model, guidance, eval)
├── data/                    # Gitignored raw & processed datasets (NetCDF/Zarr)
├── scripts/
│   ├── download_ogd.py      # Fetch MeteoSwiss STAC grids + SwissMetNet + DEM
│   ├── preprocess.py        # Align LV95 1 km grid, compute terrain features, splits
│   ├── train_fm.py          # Train terrain-conditioned OT-CFM prior
│   ├── run_kriging.py       # Evaluate OK & KED baselines
│   ├── run_guidance.py      # Run inference-time guided reconstruction
│   └── evaluate.py          # Unified metrics & figure generation
├── src/swiss_climate_flow/
│   ├── data/                # Datasets, normalization, station operators A(x)
│   ├── models/              # 2D U-Net velocity network, OT-CFM loss & ODE solvers
│   ├── guidance/            # FlowDPS/Pokle guidance, D-Flow / PnP-Flow
│   ├── baselines/           # Ordinary Kriging & KED (PyKrige/GSTools)
│   └── eval/                # Metrics (RMSE, CRPS, PSD, coverage) & hold-out masks
├── notebooks/               # EDA & result visualization
└── pyproject.toml
```

---

## 7. Key Risks & Mitigations

1. **Compute Bottleneck**: Training 2D generative models at $256 \times 384$ and backpropagating through guidance steps can be GPU-heavy.
   - *Mitigation*: Start with a lean U-Net (15–30M params, mixed precision `bf16`/`fp16`), validate the entire pipeline end-to-end at **2 km resolution ($128 \times 192$)** first if GPU budget is tight, then scale to full **1 km ($256 \times 384$)**.
2. **Guidance Instability / Overfitting to Sparse Points**: Too-large guidance weights create "bull's-eye" spikes around observed stations while harming held-out accuracy.
   - *Mitigation*: Tune time-dependent weighting schedules and $\sigma_y$ on the validation set; compare against PnP-Flow / D-Flow which naturally preserve the learned data manifold.
3. **Precipitation Non-Gaussianity (if targeting `RhiresD`)**: Exact zeros and sharp convective cells complicate Gaussian noise-to-data OT paths and linear Kriging.
   - *Mitigation*: Prioritize **daily temperature (`TabsD`)** to lock down the full end-to-end pipeline first, then extend to **precipitation (`RhiresD`)** with log-transform $\log(1 + r/\tau)$ once the temperature pipeline is solid.
4. **Observation-Operator Discrepancy**: Real station readings differ slightly from MeteoSwiss 1 km grid cells.
   - *Mitigation*: Explicitly evaluate both Grid-Consistent and Real-Station regimes and report the gap transparently.

---

## 8. Locked-In Scope & 2-Week Two-Person Sprint Plan

### Locked-In Scope
- **Team & Timeline**: **2 people, 2 weeks (14 days)** — designed for parallel execution with a working end-to-end 2 km MVP by Day 6 and full 1 km results by Day 10.
- **Target Variable Strategy**: **Days 1–10 focus strictly on daily mean temperature (`TabsD`)** to guarantee a complete, rigorous project. **Daily precipitation (`RhiresD`)** is a scoped stretch goal for **Days 11–12** if temperature benchmarks are locked in ahead of schedule.
- **Compute Strategy (Apple M4 Pro / PyTorch MPS)**:
  - **Dataset fits in unified memory**: ~30–40 years of daily `TabsD` (~11k–14.6k frames at $256 \times 384$) is ~2–5 GB — fast in-memory training.
  - **Lean Backbone**: Compact 2D U-Net (~5–15M parameters, attention only at coarse scales) + optional residual formulation for rapid convergence (~10–20 min at 2 km, ~1–3 hrs at 1 km on MPS).
  - **MPS-Friendly Guidance Priority**: Focus on **FlowDPS / Pokle-style gradient guidance** and **PnP-Flow** (fast batched ensembles on MPS).
  - **Portability**: Hardware-agnostic PyTorch (`cuda` → `mps` → `cpu`).

### 14-Day Parallel Execution Schedule

| Days | Track A (Data, Baselines & Eval) | Track B (Flow Matching & Guidance) | Joint Sync / Milestone |
| :--- | :--- | :--- | :--- |
| **Days 1–2** | Download `TabsD`, `SwissMetNet` daily CSVs, and 1 km DEM via OGD STAC; align to LV95 grid + EDA | Set up `src/models` (2D U-Net + masked OT-CFM trainer) and verify MPS speed/precision on synthetic data | **M1 (End of Day 2)**: Clean processed dataset (`2 km` & `1 km` tensors) committed/shared |
| **Days 3–4** | Build unified hold-out mask generator (20/50/80% random, regional block, >1500m) + implement **OK & KED** Kriging baselines | Train terrain- & calendar-conditioned OT-CFM prior at **2 km**; audit unconditional samples & PSD | **M2 (End of Day 4)**: Kriging Val benchmarks done + realistic 2 km unconditional FM prior |
| **Days 5–6** | Implement full metric suite (RMSE, MAE, Bias, CRPS, PSD, coverage) + grid-consistent & real-station eval runners | Implement **FlowDPS / Pokle guidance** and **PnP-Flow**; tune guidance weights on Val at **2 km** | **M3 (End of Day 6 — MVP!)**: Complete 2 km FM vs. OK vs. KED comparison table |
| **Days 7–8** | Run full **1 km** OK & KED baselines on Val & Test; generate diagnostic error maps & elevation slice analysis | Scale winning OT-CFM U-Net to full **1 km ($256 \times 384$)** and verify unconditional quality | **M4 (End of Day 8)**: Trained 1 km FM prior + 1 km Kriging baseline locked |
| **Days 9–10** | Run final **1 km** test-set evaluation (all hold-out splits, both grid & real-station regimes) & compile tables | Tune & run **1 km** guided inference (FlowDPS + PnP-Flow, $K=16$ ensemble) + ablations (no-terrain / no-calendar) | **M5 (End of Day 10 — Core Freeze)**: All `TabsD` results complete |
| **Days 11–12** | *(Stretch)* Preprocess `RhiresD` + run Kriging; otherwise polish spatial maps, spectra & uncertainty plots | *(Stretch)* Train `RhiresD` log-transformed FM + guidance; otherwise finalize ablations & error analysis | **M6 (End of Day 12)**: Final figures & experiments frozen |
| **Days 13–14** | Write Data, Baselines, Evaluation & Results sections; clean repo & reproduction instructions | Write Method (OT-CFM + Guidance), Ablations & Discussion sections; finalize slides/report | **M7 (Day 14)**: Final submission |
