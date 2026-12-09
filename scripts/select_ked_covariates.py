"""Choose the KED_TERRAIN drift covariates on the Validation years only (2019-2021).

Tries combinations of slope/aspect, topographic position (TPI) at several radii, and ridge
strength. Each candidate is scored by held-out station RMSE, pooled over the validation days,
averaged over the random seeds of each split, then averaged over all (regime, split) cells.
The best candidate is written to JSON for run_kriging.py --methods ked_terrain. Test years are
never loaded here.
"""

from __future__ import annotations

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from swiss_climate_flow.baselines.kriging import predict_ked
from swiss_climate_flow.baselines.terrain_covariates import (
    KedCovariateSpec,
    TerrainCovariateBuilder,
)
from swiss_climate_flow.data.dataset import ClimateDataset, select_stratified_days
from swiss_climate_flow.eval.metrics import point_metrics
from swiss_climate_flow.eval.splits import build_standard_splits

COVARIATE_SETS: list[tuple[bool, tuple[float, ...]]] = [
    (sa, radii)
    for sa, radii in product(
        (False, True), ((), (2.0,), (5.0,), (10.0,), (20.0,), (2.0, 10.0), (5.0, 20.0))
    )
]
RIDGE_ALPHAS = (1e-3, 1.0)


def score_candidate(
    spec: KedCovariateSpec,
    ds: ClimateDataset,
    regimes: dict[str, tuple[np.ndarray, np.ndarray]],
    splits: dict[str, np.ndarray],
) -> list[dict]:
    """Held-out station RMSE of one candidate for every (regime, split)."""
    st_e = ds.stations_meta["east_lv95"].values
    st_n = ds.stations_meta["north_lv95"].values
    builder = TerrainCovariateBuilder(
        ds.terrain, ds.terrain_names, ds.dem_m, ds.valid_mask, spec, ds.resolution_km
    )
    rows = []
    for regime, (obs_mat, st_elev) in regimes.items():
        cov_all = builder(ds.station_rows, ds.station_cols, st_elev)  # (N_st, P)
        for split_name, obs_mask in splits.items():
            hid = ~obs_mask
            y_true, y_pred = [], []
            for i in range(obs_mat.shape[0]):
                mu, _ = predict_ked(
                    st_e[obs_mask],
                    st_n[obs_mask],
                    st_elev[obs_mask],
                    obs_mat[i, obs_mask],
                    st_e[hid],
                    st_n[hid],
                    st_elev[hid],
                    ridge_alpha=spec.ridge_alpha,
                    obs_extra=cov_all[obs_mask],
                    target_extra=cov_all[hid],
                )
                y_true.append(obs_mat[i, hid])
                y_pred.append(mu)
            rmse = point_metrics(np.concatenate(y_true), np.concatenate(y_pred))["rmse"]
            rows.append(
                {
                    "candidate": spec.name,
                    "regime": regime,
                    "split": split_name,
                    "station_rmse": rmse,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Select KED_TERRAIN covariates on Validation.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--per-month-per-year", type=int, default=1)
    args = parser.parse_args()

    ds = ClimateDataset.load(args.data_dir, resolution_km=1)
    day_indices = select_stratified_days(
        ds.dates, ds.split_indices("val"), per_month_per_year=args.per_month_per_year
    )
    print(
        f"Selecting KED covariates on {len(day_indices)} Validation days "
        f"({ds.dates[day_indices[0]]}..{ds.dates[day_indices[-1]]})"
    )
    regimes = {
        "grid_consistent": (ds.grid_pseudo_observations(day_indices), ds.station_grid_elev_m),
        "real_station": (
            ds.station_real_temp[day_indices],
            ds.stations_meta["station_elev_m"].values.astype(np.float64),
        ),
    }
    splits = build_standard_splits(ds.stations_meta)

    candidates = [
        KedCovariateSpec(slope_aspect=sa, tpi_radii_km=radii, ridge_alpha=alpha)
        for (sa, radii), alpha in product(COVARIATE_SETS, RIDGE_ALPHAS)
    ]
    rows: list[dict] = []
    t0 = time.perf_counter()
    for k, spec in enumerate(candidates, start=1):
        rows += score_candidate(spec, ds, regimes, splits)
        print(
            f"[{k:2d}/{len(candidates)}] {spec.name} ({time.perf_counter() - t0:.0f}s)", flush=True
        )

    df = pd.DataFrame(rows)
    df["split_group"] = df["split"].str.replace(r"_s\d+$", "", regex=True)
    cell = df.groupby(["candidate", "regime", "split_group"])["station_rmse"].mean().reset_index()
    wide = cell.pivot_table(
        index="candidate", columns=["regime", "split_group"], values="station_rmse"
    )
    wide["mean_rmse"] = wide.mean(axis=1)
    wide = wide.sort_values("mean_rmse")

    best_name = str(wide.index[0])
    best = next(c for c in candidates if c.name == best_name)
    baseline = KedCovariateSpec().name  # plain KED: elevation + E + N, ridge 1e-3

    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.outputs_dir / "ked_terrain_selection_val_1km.csv", index=False)
    report = {
        "selected": best.to_dict(),
        "selected_name": best_name,
        "criterion": "mean held-out station RMSE over (regime, split group), Validation years",
        "val_days": len(day_indices),
        "val_date_range": [str(ds.dates[day_indices[0]]), str(ds.dates[day_indices[-1]])],
        "mean_rmse": {str(k): float(v) for k, v in wide["mean_rmse"].items()},
        "baseline_name": baseline,
    }
    out_json = args.outputs_dir / "ked_terrain_selection_val_1km.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    pd.set_option("display.width", 250)
    print("\n=== Validation station RMSE per (regime, split group), best first ===")
    print(wide.round(3).head(10).to_string())
    print(f"\nPlain KED ({baseline}): {wide.loc[baseline, 'mean_rmse']:.3f}")
    print(f"Selected  ({best_name}): {wide.loc[best_name, 'mean_rmse']:.3f} -> {out_json}")


if __name__ == "__main__":
    main()
