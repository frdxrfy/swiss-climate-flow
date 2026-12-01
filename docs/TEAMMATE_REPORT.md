# Project Status Report: Swiss Climate Field Reconstruction

**Date:** 2026-12-01
**Repository:** https://github.com/frdxrfy/swiss-climate-flow
**Status:** The 2 km temperature prototype is complete. All 7 unit tests pass.

## 1. Glossary of Terms

- **TabsD:** MeteoSwiss daily mean temperature map on a 1 km Swiss grid.
- **SwissMetNet:** The MeteoSwiss network of automatic ground weather stations.
- **Flow Matching model:** A neural network that transforms random noise into a daily temperature map.
- **FlowDPS:** A guidance method that uses gradients to match generated maps to observed stations.
- **PnP-Flow:** A guidance method that projects station values onto the map without gradients.
- **OK (Ordinary Kriging):** A spatial interpolation baseline that ignores elevation.
- **KED (Kriging with External Drift):** A spatial interpolation baseline that uses elevation and coordinates as a linear trend.
- **RMSE:** Root Mean Squared Error in degrees Celsius. Lower values mean higher accuracy.
- **CRPS:** Continuous Ranked Probability Score in degrees Celsius. Lower values mean better uncertainty estimates.
- **PSD:** Power Spectral Density. It measures spatial detail across small and large distances.

## 2. What We Completed

We built the full end-to-end pipeline for daily Swiss temperature at 2 km resolution. We also prepared the aligned 1 km dataset for Week 2.

1. **Collected open data:** We downloaded 34 years of `TabsD` maps (1991 to 2024, 12,419 days). We downloaded daily records for 158 `SwissMetNet` stations. We aligned the swisstopo elevation map to the exact Swiss LV95 1 km grid.
2. **Preprocessed two resolutions:** We aligned 148 active stations (elevation 203 m to 3,571 m, with 37 stations above 1,500 m). We computed 7 static terrain channels: elevation, slope, aspect sine, aspect cosine, x-coordinate, y-coordinate, and valid mask. We split the timeline strictly by year: Train (1991 to 2018), Validation (2019 to 2021), and Test (2022 to 2024).
3. **Built Kriging baselines:** We evaluated `OK` and `KED` on 36 Validation days (the 15th of each month across 2019 to 2021). We tested 5 hold-out schemes: random 20%, 50%, and 80% hidden stations, a Valais regional block, and stations above 1,500 m.
4. **Trained the Flow Matching model:** We trained a terrain-conditioned and season-conditioned 2D U-Net (3.95M parameters). Training ran for 35 epochs (68.8 minutes) on the Mac M4 Pro GPU. Validation loss decreased from `0.2402` at epoch 1 to `0.0383` at epoch 35.
5. **Added inference-time guidance:** We implemented `FlowDPS` and `PnP-Flow`. We generated 16 posterior samples per day and compared both methods against `OK` and `KED`.

![EDA Summary: 2 km elevation, stations, sample days, and station-vs-grid mismatch](figures/eda_summary.png)

![Unconditional Flow Matching Audit: real vs generated winter and summer maps and spectra](figures/unconditional_audit_tabsd_2km_baseline.png)

## 3. Validation Results at 2 km

We tested two evaluation regimes on the same 36 Validation days. The grid-consistent regime reads station inputs directly from the 2 km `TabsD` grid. The real-station regime uses raw `SwissMetNet` daily CSV measurements.

### Grid-Consistent Regime (2 km Validation)

| Hold-Out Split | OK Station RMSE | KED Station RMSE | FlowDPS Station RMSE | KED Grid RMSE | FlowDPS Grid RMSE | KED CRPS | FlowDPS CRPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random 20% hidden | 3.085 °C | 1.183 °C | **0.733 °C** | 0.969 °C | **0.591 °C** | 0.571 °C | **0.388 °C** |
| Random 50% hidden | 2.869 °C | 1.113 °C | **0.775 °C** | 1.038 °C | **0.714 °C** | 0.554 °C | **0.413 °C** |
| Random 80% hidden | 3.043 °C | 1.234 °C | **0.909 °C** | 1.183 °C | **0.874 °C** | 0.634 °C | **0.498 °C** |
| Regional block (Valais) | 3.281 °C | 1.254 °C | **1.123 °C** | 0.968 °C | **0.716 °C** | 0.670 °C | **0.626 °C** |
| High altitude (>1,500 m) | 5.407 °C | 1.547 °C | **1.456 °C** | 1.151 °C | **1.063 °C** | **0.820 °C** | 0.835 °C |

### Real-Station Regime (2 km Validation)

| Hold-Out Split | OK Grid RMSE | KED Grid RMSE | FlowDPS Grid RMSE | KED Station RMSE | FlowDPS Station RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random 20% hidden | 3.221 °C | 1.090 °C | **0.813 °C** | **1.516 °C** | 1.636 °C |
| Random 50% hidden | 3.444 °C | 1.162 °C | **0.903 °C** | **1.442 °C** | 1.573 °C |
| Random 80% hidden | 3.619 °C | 1.226 °C | **1.039 °C** | **1.474 °C** | 1.659 °C |
| Regional block (Valais) | 3.158 °C | 1.098 °C | **0.861 °C** | **1.517 °C** | 1.755 °C |
| High altitude (>1,500 m) | 4.614 °C | 1.397 °C | **1.375 °C** | **2.207 °C** | 2.759 °C |

`FlowDPS` beats `OK` and `KED` on full-grid RMSE across every split in both regimes. On 50% hidden stations, `FlowDPS` also matches the true spatial spectrum closely (`PSD` log10 error `0.005` compared to `0.041` for `KED` and `1.023` for `OK`).

![Sparsity Curves: RMSE and CRPS across 20%, 50%, and 80% hidden stations](figures/sparsity_curve_2km.png)

![Winter Reconstruction Comparison on 2020-01-15 with 50% hidden stations](figures/reconstruction_winter_2km.png)

![Summer Reconstruction Comparison on 2020-07-15 with 50% hidden stations](figures/reconstruction_summer_2km.png)

![Power Spectral Density Comparison at 50% hidden stations](figures/psd_comparison_2km.png)

## 4. Challenges We Encountered

We encountered 4 main challenges and resolved each one.

1. **Download timeouts on large NetCDF files:** Six yearly `TabsD` files timed out during parallel downloads (4.4 GB total). We made the download script cache completed files and re-ran it with 3 workers. All 34 years then completed with zero errors.
2. **Slow Apple GPU training speed:** Standard 2D convolutions at `128 × 192` took 445 seconds per epoch on Apple MPS. We added a lossless `2 × 2` pixel-unshuffle stem before the U-Net and a small refinement convolution after pixel-shuffle. This change reduced epoch time to 119 seconds (3.8× faster) with zero visible patch seams.
3. **Weak propagation in gradient-free guidance:** `PnP-Flow` updates only the pixels near observed stations (about 0.6% of the grid) at each step. Its error grew from `1.19 °C` (20% hidden) to `2.74 °C` (80% hidden). `FlowDPS` backpropagates station errors through global self-attention in the U-Net, which kept error low (`0.73 °C` to `0.91 °C`).
4. **Elevation mismatch on real stations:** Real `SwissMetNet` stations sit at point elevations that differ from 2 km cell averages by `166 m` on average. That height gap creates a `1.39 °C` baseline difference between raw stations and the 2 km grid. `KED` adjusts for point elevation directly, while our 2 km grid model currently reads the cell average. As a result, `FlowDPS` beats `KED` on full-grid RMSE (`0.90 °C` vs `1.16 °C`) but trails slightly on raw station RMSE (`1.57 °C` vs `1.44 °C`).

## 5. Next Steps for Week 2

1. **Train the 1 km Flow Matching model:** Use the ready 1 km dataset (`data/processed/tabsd_1km_fields.npy`) and `configs/tabsd_1km.yaml` (`patch_size=4`). Higher 1 km resolution also reduces the station elevation gap from `166 m` to `105 m`.
2. **Add an elevation offset for real stations:** Adjust the station observation operator by the local lapse rate times `(station_elev - grid_elev)`. Test whether `FlowDPS` then beats `KED` on raw station RMSE as well.
3. **Run final Test evaluation (2022 to 2024):** Freeze all hyperparameters on Validation. Evaluate `OK`, `KED`, `FlowDPS`, and `PnP-Flow` once on the untouched Test years.
4. **Run model ablations:** Train two small 2 km ablation models: one without terrain channels and one without day-of-year conditioning. Quantify how much each input improves reconstruction accuracy.
5. **Add precipitation (`RhiresD`) if time permits:** Download `RhiresD` from the same MeteoSwiss archive, apply a `log(1 + r)` transform, and reuse the same training and guidance code.
6. **Write the final report and slides:** Divide writing into Track A (Data, Baselines, Evaluation) and Track B (Flow Matching, Guidance, Ablations).
