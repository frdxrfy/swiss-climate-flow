"""Unified evaluation loop for Swiss Climate Field Reconstruction (OK, KED, FlowDPS, PnP-Flow).

Works offline out-of-the-box on the 12-day bundled cases/ dataset (--mode sample),
or on the full 36-day Validation set in data/processed/ (--mode full).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from swiss_climate_flow.baselines.kriging import predict_ked, predict_ordinary_kriging
from swiss_climate_flow.data.operators import BilinearStationOperator
from swiss_climate_flow.data.preprocessing import (
    PAD_H_2KM,
    PAD_W_2KM,
    bilinear_sample_2d,
    rowcol_to_lv95,
)
from swiss_climate_flow.eval.metrics import (
    ensemble_coverage_90,
    ensemble_crps,
    gaussian_coverage_90,
    gaussian_crps,
    point_metrics,
    psd_log_error,
    spatial_gradient_metrics,
)
from swiss_climate_flow.eval.splits import build_standard_splits
from swiss_climate_flow.guidance.samplers import sample_flow_dps, sample_pnp_flow
from swiss_climate_flow.models.flow_matching import doy_to_sincos
from swiss_climate_flow.models.unet import TerrainConditionedUNet
from swiss_climate_flow.utils import get_device

LOG_COLUMNS = [
    "date",
    "commit",
    "label",
    "split",
    "cases",
    "partial",
    "mean_score",
    "correct",
    "cost_usd",
    "note",
]


def _git_short_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _load_ema_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    mcfg = cfg["model"]
    model = TerrainConditionedUNet(
        in_channels=1,
        terrain_channels=len(cfg["data"]["terrain_features"]),
        out_channels=1,
        base_channels=int(mcfg["base_channels"]),
        channel_mults=tuple(int(x) for x in mcfg["channel_mults"]),
        num_res_blocks=int(mcfg["num_res_blocks"]),
        patch_size=int(mcfg.get("patch_size", 1)),
        use_calendar_conditioning=bool(mcfg.get("use_calendar_conditioning", True)),
        dropout=0.0,
    ).to(device)
    state = {
        k: v.float() if v.is_floating_point() else v for k, v in ckpt["ema_state_dict"].items()
    }
    model.load_state_dict(state)
    model.eval()
    return model, ckpt


def _eval_kriging(
    method: str,
    fields: np.ndarray,
    dem_m: np.ndarray,
    valid_mask: np.ndarray,
    df_stations: pd.DataFrame,
    obs_matrix: np.ndarray,
    obs_mask: np.ndarray,
    use_station_elev: bool,
) -> dict[str, float]:
    rr, cc = np.meshgrid(np.arange(PAD_H_2KM), np.arange(PAD_W_2KM), indexing="ij")
    grid_e, grid_n = rowcol_to_lv95(rr, cc, resolution_km=2)
    valid_e, valid_n, valid_z = grid_e[valid_mask], grid_n[valid_mask], dem_m[valid_mask]

    st_e = df_stations["east_lv95"].values
    st_n = df_stations["north_lv95"].values
    st_z = (
        df_stations["station_elev_m"].values
        if use_station_elev
        else df_stations["grid_elev_2km_m"].values
    )
    hid_mask = ~obs_mask
    n_hid = int(hid_mask.sum())

    pred_grids = np.zeros_like(fields, dtype=np.float32)
    hid_true_list, hid_pred_list, hid_std_list = [], [], []

    for i in range(fields.shape[0]):
        y_obs = obs_matrix[i, obs_mask]
        y_hid = obs_matrix[i, hid_mask]
        tgt_e = np.concatenate([st_e[hid_mask], valid_e])
        tgt_n = np.concatenate([st_n[hid_mask], valid_n])
        tgt_z = np.concatenate([st_z[hid_mask], valid_z])

        if method == "ok":
            mu, sd = predict_ordinary_kriging(st_e[obs_mask], st_n[obs_mask], y_obs, tgt_e, tgt_n)
        else:
            mu, sd = predict_ked(
                st_e[obs_mask], st_n[obs_mask], st_z[obs_mask], y_obs, tgt_e, tgt_n, tgt_z
            )
        hid_true_list.append(y_hid)
        hid_pred_list.append(mu[:n_hid])
        hid_std_list.append(sd[:n_hid])
        pred_grids[i, valid_mask] = mu[n_hid:]

    ht = np.concatenate(hid_true_list)
    hp = np.concatenate(hid_pred_list)
    hs = np.concatenate(hid_std_list)
    ok = np.isfinite(ht) & np.isfinite(hp)

    st_m = point_metrics(ht[ok], hp[ok])
    grid_m = point_metrics(fields[:, valid_mask], pred_grids[:, valid_mask])
    grad_m = spatial_gradient_metrics(fields, pred_grids, valid_mask)
    return {
        "station_rmse": st_m["rmse"],
        "station_crps": float(np.mean(gaussian_crps(ht[ok], hp[ok], hs[ok]))),
        "station_cov90": gaussian_coverage_90(ht[ok], hp[ok], hs[ok]),
        "grid_rmse": grid_m["rmse"],
        "grad_ratio": grad_m["grad_ratio"],
        "psd_log_err": psd_log_error(fields, pred_grids, valid_mask),
    }


def _eval_fm(
    method: str,
    model: torch.nn.Module,
    fields: np.ndarray,
    doy: np.ndarray,
    terrain: np.ndarray,
    valid_mask: np.ndarray,
    temp_mean: float,
    temp_std: float,
    df_stations: pd.DataFrame,
    obs_matrix: np.ndarray,
    obs_mask: np.ndarray,
    device: torch.device,
    ensemble_size: int,
    real_regime: bool,
) -> dict[str, float]:
    terrain_t = torch.from_numpy(terrain.astype(np.float32)[None]).to(device)
    mask_t = torch.from_numpy(valid_mask.astype(np.float32)[None, None]).to(device)
    st_r = df_stations["row_2km"].values
    st_c = df_stations["col_2km"].values
    hid_mask = ~obs_mask

    pred_mean = np.zeros_like(fields, dtype=np.float32)
    pred_s0 = np.zeros_like(fields, dtype=np.float32)
    hid_true_list, hid_samp_list = [], []

    for i in range(fields.shape[0]):
        y_raw = obs_matrix[i, obs_mask]
        ok_obs = np.isfinite(y_raw)
        op = BilinearStationOperator(
            PAD_H_2KM, PAD_W_2KM, st_r[obs_mask][ok_obs], st_c[obs_mask][ok_obs], device=device
        )
        y_norm = torch.tensor(
            (y_raw[ok_obs] - temp_mean) / temp_std, dtype=torch.float32, device=device
        )
        doy_sc = doy_to_sincos(torch.tensor([int(doy[i])], device=device))

        if method == "flow_dps":
            s_norm = sample_flow_dps(
                model=model,
                op=op,
                y_obs=y_norm,
                terrain=terrain_t,
                doy_sincos=doy_sc,
                valid_mask=mask_t,
                ensemble_size=ensemble_size,
                num_steps=40,
                guidance_scale=2.5 if real_regime else 3.0,
                obs_noise_std=0.15 if real_regime else 0.03,
                max_grad_norm=25.0,
                seed=1000 + i,
            )
        else:
            s_norm = sample_pnp_flow(
                model=model,
                op=op,
                y_obs=y_norm,
                terrain=terrain_t,
                doy_sincos=doy_sc,
                valid_mask=mask_t,
                ensemble_size=ensemble_size,
                num_steps=80,
                prox_reg=0.05 if real_regime else 0.01,
                step_power=0.5,
                seed=1000 + i,
            )

        s_c = s_norm.cpu().numpy()[:, 0] * temp_std + temp_mean
        pred_mean[i] = s_c.mean(axis=0)
        pred_s0[i] = s_c[0]

        hs = bilinear_sample_2d(s_c, st_r[hid_mask], st_c[hid_mask])
        yh = obs_matrix[i, hid_mask]
        ok_h = np.isfinite(yh)
        hid_true_list.append(yh[ok_h])
        hid_samp_list.append(hs[:, ok_h])

    ht = np.concatenate(hid_true_list)
    hs_all = np.concatenate(hid_samp_list, axis=1)
    hm = hs_all.mean(axis=0)

    st_m = point_metrics(ht, hm)
    grid_m = point_metrics(fields[:, valid_mask], pred_mean[:, valid_mask])
    grad_m = spatial_gradient_metrics(fields, pred_s0, valid_mask)
    return {
        "station_rmse": st_m["rmse"],
        "station_crps": float(np.mean(ensemble_crps(ht, hs_all))),
        "station_cov90": ensemble_coverage_90(ht, hs_all),
        "grid_rmse": grid_m["rmse"],
        "grad_ratio": grad_m["grad_ratio"],
        "psd_log_err": psd_log_error(fields, pred_s0, valid_mask),
    }


def append_log_row(log_path: Path, row: dict[str, str | int | float]) -> None:
    write_header = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in LOG_COLUMNS})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run unified evaluation loop on sample or full dev cases."
    )
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument(
        "--regime", choices=["grid_consistent", "real_station"], default="grid_consistent"
    )
    parser.add_argument("--split-name", default="random_50_s0")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["ok", "ked", "pnp_flow", "flow_dps"],
        default=["ok", "ked", "pnp_flow", "flow_dps"],
    )
    parser.add_argument("--ensemble-size", type=int, default=8)
    parser.add_argument("--append-log", action="store_true")
    parser.add_argument("--log-path", type=Path, default=Path("log.csv"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    if args.mode == "sample":
        data_npz = np.load(repo_root / "cases" / "dev_sample_2km.npz", allow_pickle=True)
        st_npz = np.load(repo_root / "cases" / "stations_daily_temp.npz", allow_pickle=True)
        df_st = pd.read_csv(repo_root / "cases" / "stations_meta.csv")
        ckpt_path = repo_root / "cases" / "tabsd_2km_ema_fp16.pt"
        fields = data_npz["fields"]
        doy = data_npz["doy"]
        obs_mat = (
            st_npz["real_temp"] if args.regime == "real_station" else st_npz["grid_pseudo_2km"]
        )
    else:
        data_npz = np.load(repo_root / "data" / "processed" / "tabsd_2km.npz", allow_pickle=True)
        st_npz = np.load(
            repo_root / "data" / "processed" / "stations_daily_temp.npz", allow_pickle=True
        )
        df_st = pd.read_csv(repo_root / "data" / "processed" / "stations_meta.csv")
        ckpt_path = repo_root / "checkpoints" / "tabsd_2km_baseline_best.pt"
        val_idx = data_npz["val_idx"]
        dt_val = pd.to_datetime(data_npz["dates"][val_idx])
        sel = val_idx[dt_val.day == 15]
        fields = data_npz["fields"][sel]
        doy = data_npz["doy"][sel]
        raw_mat = (
            st_npz["real_temp"] if args.regime == "real_station" else st_npz["grid_pseudo_2km"]
        )
        obs_mat = raw_mat[sel]

    terrain = data_npz["terrain"]
    dem_m = data_npz["dem_m"]
    valid_mask = data_npz["valid_mask"].astype(bool)
    temp_mean = float(data_npz["temp_mean"])
    temp_std = float(data_npz["temp_std"])

    splits = build_standard_splits(df_st)
    obs_mask = splits[args.split_name]
    n_cases = int(fields.shape[0])
    real_regime = args.regime == "real_station"

    device = get_device()
    model = None
    if any(m in {"flow_dps", "pnp_flow"} for m in args.methods):
        model, _ = _load_ema_model(ckpt_path, device)

    print(
        f"Running eval loop: mode={args.mode} | cases={n_cases} dev days | "
        f"regime={args.regime} | split={args.split_name} | device={device}"
    )
    rows = []
    commit = _git_short_hash(repo_root)
    today = dt.date.today().isoformat()

    for m in args.methods:
        t0 = time.perf_counter()
        if m in {"ok", "ked"}:
            res = _eval_kriging(m, fields, dem_m, valid_mask, df_st, obs_mat, obs_mask, real_regime)
        else:
            assert model is not None
            res = _eval_fm(
                m,
                model,
                fields,
                doy,
                terrain,
                valid_mask,
                temp_mean,
                temp_std,
                df_st,
                obs_mat,
                obs_mask,
                device,
                args.ensemble_size,
                real_regime,
            )
        elapsed = time.perf_counter() - t0
        rows.append({"method": m.upper(), **res, "sec": elapsed})
        if args.append_log:
            append_log_row(
                args.log_path,
                {
                    "date": today,
                    "commit": commit,
                    "label": f"2km_{m}_{args.mode}",
                    "split": "dev",
                    "cases": n_cases,
                    "partial": "yes",
                    "mean_score": f"{res['station_rmse']:.3f}",
                    "correct": "NA",
                    "cost_usd": "0.00",
                    "note": (
                        f"{args.split_name} {args.regime} station RMSE (C); "
                        f"grid_rmse={res['grid_rmse']:.3f}; crps={res['station_crps']:.3f}; "
                        f"psd={res['psd_log_err']:.3f}"
                    ),
                },
            )

    df_out = pd.DataFrame(rows).set_index("method").round(3)
    print("\n=== Evaluation Summary ===")
    print(df_out.to_string())


if __name__ == "__main__":
    main()
