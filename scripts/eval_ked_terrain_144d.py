"""Add KED_TERRAIN to the 144-day 1 km TabsD Test benchmark without re-running the neural models.

Re-uses outputs/tabsd_1km_test_144d_per_day.csv (OK, KED, Cond-UNet, FM-FlowDPS per day) and
computes, on exactly the same days and station splits:
  - KED: plain KED with the elevation that matches each regime (grid elevation at the station
    for grid-consistent pseudo-observations, station altitude for real stations). The stored
    KED of eval_tabsd_expanded.py used the station altitude in both regimes.
  - KED_TERRAIN: KED whose drift also gets the covariates selected on Validation
    (select_ked_covariates.py).
Writes per-day RMSEs and paired bootstrap 95% CIs (FM vs. KED_TERRAIN, KED_TERRAIN vs. KED, ...).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from swiss_climate_flow.baselines.kriging import predict_ked
from swiss_climate_flow.baselines.terrain_covariates import (
    KedCovariateSpec,
    TerrainCovariateBuilder,
)
from swiss_climate_flow.data.dataset import ClimateDataset, select_stratified_days
from swiss_climate_flow.data.preprocessing import rowcol_to_lv95
from swiss_climate_flow.eval.metrics import paired_bootstrap_ci, point_metrics
from swiss_climate_flow.eval.splits import build_standard_splits

EVAL_SPECS = [
    ("grid_consistent", "random_50_s0"),
    ("grid_consistent", "regional_valais"),
    ("grid_consistent", "high_alt_1500m"),
    ("real_station", "random_50_s0"),
    ("real_station", "high_alt_1500m"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Add KED_TERRAIN to the 144-day Test benchmark.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--ked-terrain-config",
        type=Path,
        default=Path("outputs/ked_terrain_selection_val_1km.json"),
    )
    parser.add_argument("--per-month", type=int, default=4)
    parser.add_argument(
        "--per-day-csv",
        type=Path,
        default=Path("outputs/tabsd_1km_test_144d_per_day.csv"),
        help="Per-day output of eval_tabsd_expanded.py to extend.",
    )
    parser.add_argument("--tag", type=str, default="ked_terrain", help="Output file suffix.")
    args = parser.parse_args()

    cfg = json.loads(args.ked_terrain_config.read_text(encoding="utf-8"))
    spec = KedCovariateSpec.from_dict(cfg.get("selected", cfg))

    ds = ClimateDataset.load(args.data_dir, resolution_km=1, target="TabsD")
    day_indices = select_stratified_days(ds.dates, ds.test_idx, per_month_per_year=args.per_month)
    dates_sel = np.asarray([str(d) for d in ds.dates[day_indices]])

    df_old = pd.read_csv(args.per_day_csv)
    old_dates = np.asarray(sorted(df_old["date"].astype(str).unique()))
    if not np.array_equal(np.sort(dates_sel), old_dates):
        raise RuntimeError(f"Selected Test days differ from {args.per_day_csv}")
    print(
        f"KED_TERRAIN ({spec.name}) on {len(day_indices)} Test days, same as the stored benchmark"
    )

    builder = TerrainCovariateBuilder(
        ds.terrain, ds.terrain_names, ds.dem_m, ds.valid_mask, spec, ds.resolution_km
    )
    vm = ds.valid_mask
    vr, vc = np.nonzero(vm)
    grid_e, grid_n = rowcol_to_lv95(vr, vc, resolution_km=1)
    grid_z = ds.dem_m[vm].astype(np.float64)
    grid_cov = builder(vr, vc, grid_z)
    st_e = ds.stations_meta["east_lv95"].values
    st_n = ds.stations_meta["north_lv95"].values
    gt_grids = np.asarray(ds.fields[day_indices], dtype=np.float32)
    obs_by_regime = {
        "grid_consistent": (ds.grid_pseudo_observations(day_indices), ds.station_grid_elev_m),
        "real_station": (
            ds.station_real_temp[day_indices],
            ds.stations_meta["station_elev_m"].values.astype(np.float64),
        ),
    }
    splits = build_standard_splits(ds.stations_meta)

    rows = []
    for regime, sname in EVAL_SPECS:
        obs_mat, st_z = obs_by_regime[regime]
        obs_mask = splits[sname]
        hid = ~obs_mask
        st_cov = builder(ds.station_rows, ds.station_cols, st_z)
        tgt_e = np.concatenate([st_e[hid], grid_e])
        tgt_n = np.concatenate([st_n[hid], grid_n])
        tgt_z = np.concatenate([st_z[hid], grid_z])
        tgt_cov = np.concatenate([st_cov[hid], grid_cov])
        n_hid = int(hid.sum())

        for i in tqdm(range(len(day_indices)), desc=f"{regime[:4]}:{sname}"):
            y_obs = obs_mat[i, obs_mask]
            y_hid = obs_mat[i, hid]
            gt_day = gt_grids[i, vm]
            for method, extra in (("KED", None), ("KED_TERRAIN", st_cov)):
                mu, _ = predict_ked(
                    st_e[obs_mask],
                    st_n[obs_mask],
                    st_z[obs_mask],
                    y_obs,
                    tgt_e,
                    tgt_n,
                    tgt_z,
                    ridge_alpha=spec.ridge_alpha if extra is not None else 1e-3,
                    obs_extra=None if extra is None else extra[obs_mask],
                    target_extra=None if extra is None else tgt_cov,
                )
                rows.append(
                    {
                        "date": dates_sel[i],
                        "regime": regime,
                        "split": sname,
                        "method": method,
                        "station_rmse": point_metrics(y_hid, mu[:n_hid])["rmse"],
                        "grid_rmse": point_metrics(gt_day, mu[n_hid:])["rmse"],
                    }
                )

    df_new = pd.DataFrame(rows)
    df_old = df_old.copy()
    df_old["method"] = df_old["method"].replace({"KED": "KED_STORED"})
    df_old["date"] = df_old["date"].astype(str)
    df = pd.concat([df_old[df_new.columns.tolist() + ["season"]], df_new], ignore_index=True)
    season_of = df_old.drop_duplicates("date").set_index("date")["season"]
    df["season"] = df["date"].map(season_of)
    out_day = args.outputs_dir / f"tabsd_1km_test_144d_{args.tag}_per_day.csv"
    df.to_csv(out_day, index=False)

    summary, report = [], {"ked_terrain_spec": spec.to_dict(), "comparisons": {}}
    for (regime, sname), grp in df.groupby(["regime", "split"], sort=False):
        piv = {
            m: grp.pivot(index="date", columns="method", values=m)
            for m in ("station_rmse", "grid_rmse")
        }
        fm = "FM_FLOW_DPS_ELEV" if "FM_FLOW_DPS_ELEV" in piv["station_rmse"] else "FM_FLOW_DPS"
        cu = "COND_UNET_ELEV" if "COND_UNET_ELEV" in piv["station_rmse"] else "COND_UNET"
        for m in piv["station_rmse"].columns:
            summary.append(
                {
                    "regime": regime,
                    "split": sname,
                    "method": m,
                    "station_rmse": float(piv["station_rmse"][m].mean()),
                    "grid_rmse": float(piv["grid_rmse"][m].mean()),
                }
            )
        key = f"{regime}__{sname}"
        report["comparisons"][key] = {
            f"{a}_minus_{b}_{metric}": paired_bootstrap_ci(
                piv[metric][a].values, piv[metric][b].values
            )
            for a, b in (
                (fm, "KED_TERRAIN"),
                ("KED_TERRAIN", "KED"),
                ("KED", "KED_STORED"),
                (cu, "KED_TERRAIN"),
            )
            for metric in ("station_rmse", "grid_rmse")
        }
        if sname == "random_50_s0":
            by_season = {}
            for season, sg in grp.groupby("season"):
                sp = sg.pivot(index="date", columns="method", values="station_rmse")
                by_season[season] = {
                    **{m: float(sp[m].mean()) for m in ("KED", "KED_TERRAIN", cu, fm)},
                    f"{fm}_minus_KED_TERRAIN": paired_bootstrap_ci(
                        sp[fm].values, sp["KED_TERRAIN"].values
                    ),
                    "KED_TERRAIN_minus_KED": paired_bootstrap_ci(
                        sp["KED_TERRAIN"].values, sp["KED"].values
                    ),
                }
            report["comparisons"][key]["by_season_station_rmse"] = by_season

    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(args.outputs_dir / f"tabsd_1km_test_144d_{args.tag}_summary.csv", index=False)
    out_json = args.outputs_dir / f"tabsd_1km_test_144d_{args.tag}_bootstrap.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(
        df_sum.pivot_table(
            index=["regime", "split"], columns="method", values="station_rmse"
        ).round(3)
    )
    print(f"Saved -> {out_day}, {out_json}")


if __name__ == "__main__":
    main()
