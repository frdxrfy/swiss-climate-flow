"""Select FM-FlowDPS guidance strength and observation noise on the Validation years only (1 km).

Runs scripts/run_guidance.py on the Validation days (2019-2021) for a small grid of settings,
scores each by held-out station RMSE on one station layout, and writes the selection to a JSON
that run_guidance.py and eval_tabsd_expanded.py read via --guidance-config. Test years are
never touched here.

  - Grid-consistent: guidance scale only (pseudo-observations are noise-free, obs noise fixed).
  - Real stations, elevation-adjusted variant (the one reported): scale x observation noise.

The default grid covers the values already used in this project (2 km validation optima 2.5
and 3.0, 1 km setting 3.5; observation noise 0.03 / 0.08 / 0.12). Rule fixed before running:
if the best value lies on the edge of the grid, the grid is extended once by one step in that
direction. Finished runs are reused, so an interrupted sweep can simply be restarted.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

SCALE_STEP = 0.5
MIN_SCALE = 1.0


def run_one(args: argparse.Namespace, regime: str, scale: float, noise: float) -> dict:
    """Run (or reuse) one Validation evaluation and return its held-out station metrics."""
    tag = f"sweep_{regime}_s{scale:g}_n{noise:g}"
    csv = args.outputs_dir / f"fm_guidance_{tag}.csv"
    if not csv.exists():
        cmd = [
            sys.executable,
            "scripts/run_guidance.py",
            "--ckpt", str(args.ckpt),
            "--data-dir", str(args.data_dir),
            "--outputs-dir", str(args.outputs_dir),
            "--eval-split", "val",
            "--methods", "flow_dps",
            "--splits", args.split,
            "--ensemble-size", str(args.ensemble_size),
            "--flow-dps-steps", str(args.num_steps),
            "--flow-dps-scale", f"{scale:g}",
            "--no-save-examples",
            "--tag", tag,
        ]  # fmt: skip
        if regime == "grid_consistent":
            cmd += ["--regimes", "grid_consistent", "--flow-dps-noise", f"{noise:g}"]
        else:
            cmd += [
                "--regimes", "real_station",
                "--include-elev-adj", "--elev-adj-only",
                "--flow-dps-elev-noise", f"{noise:g}",
            ]  # fmt: skip
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        print(f"  {tag}: {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    row = pd.read_csv(csv).iloc[0]
    return {
        "regime": regime,
        "guidance_scale": scale,
        "obs_noise_std": noise,
        "station_rmse": float(row["station_rmse"]),
        "station_crps": float(row["station_crps"]),
        "station_ssr": float(row["station_ssr"]),
        "grid_rmse": float(row["grid_rmse"]),
    }


def best_of(rows: list[dict], regime: str) -> dict:
    return min((r for r in rows if r["regime"] == regime), key=lambda r: r["station_rmse"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Select FlowDPS guidance on Validation (1 km).")
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/tabsd_1km_main_best.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs/guidance_sweep"))
    parser.add_argument("--out-config", type=Path, default=Path("configs/guidance_1km.json"))
    parser.add_argument("--split", type=str, default="random_50_s0")
    parser.add_argument("--ensemble-size", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=40)
    parser.add_argument("--scales", type=float, nargs="+", default=[2.5, 3.0, 3.5])
    parser.add_argument("--grid-noise", type=float, default=0.03)
    parser.add_argument("--real-noises", type=float, nargs="+", default=[0.03, 0.08, 0.12])
    args = parser.parse_args()
    args.outputs_dir.mkdir(parents=True, exist_ok=True)

    scales = sorted(args.scales)
    noises = sorted(args.real_noises)
    rows: list[dict] = []
    t_start = time.perf_counter()

    # Grid-consistent: scale only
    for s in scales:
        rows.append(run_one(args, "grid_consistent", s, args.grid_noise))
    b = best_of(rows, "grid_consistent")
    if b["guidance_scale"] == scales[0] and scales[0] - SCALE_STEP >= MIN_SCALE:
        rows.append(run_one(args, "grid_consistent", scales[0] - SCALE_STEP, args.grid_noise))
    elif b["guidance_scale"] == scales[-1]:
        rows.append(run_one(args, "grid_consistent", scales[-1] + SCALE_STEP, args.grid_noise))

    # Real stations (elevation-adjusted): scale x noise
    for s in scales:
        for n in noises:
            rows.append(run_one(args, "real_station_elev", s, n))
    b = best_of(rows, "real_station_elev")
    if b["guidance_scale"] == scales[0] and scales[0] - SCALE_STEP >= MIN_SCALE:
        rows.append(run_one(args, "real_station_elev", scales[0] - SCALE_STEP, b["obs_noise_std"]))
    elif b["guidance_scale"] == scales[-1]:
        rows.append(run_one(args, "real_station_elev", scales[-1] + SCALE_STEP, b["obs_noise_std"]))
    if b["obs_noise_std"] == noises[0]:
        rows.append(run_one(args, "real_station_elev", b["guidance_scale"], noises[0] / 2.0))
    elif b["obs_noise_std"] == noises[-1]:
        rows.append(run_one(args, "real_station_elev", b["guidance_scale"], noises[-1] * 1.5))

    df = pd.DataFrame(rows)
    df.to_csv(args.outputs_dir / "guidance_sweep_val_1km.csv", index=False)
    best_grid = best_of(rows, "grid_consistent")
    best_real = best_of(rows, "real_station_elev")
    selection = {
        "grid_consistent": {
            "guidance_scale": best_grid["guidance_scale"],
            "obs_noise_std": best_grid["obs_noise_std"],
        },
        "real_station_elev": {
            "guidance_scale": best_real["guidance_scale"],
            "obs_noise_std": best_real["obs_noise_std"],
        },
        "selection": {
            "criterion": "lowest held-out station RMSE on Validation (2019-2021)",
            "split": args.split,
            "val_days_per_month_per_year": 1,
            "ensemble_size": args.ensemble_size,
            "num_steps": args.num_steps,
            "edge_rule": "extend the grid once by one step if the best value lies on its edge",
            "candidates": rows,
        },
    }
    args.out_config.parent.mkdir(parents=True, exist_ok=True)
    args.out_config.write_text(json.dumps(selection, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(f"\n=== Validation sweep ({(time.perf_counter() - t_start) / 60:.0f} min) ===")
    print(df.sort_values(["regime", "station_rmse"]).round(3).to_string(index=False))
    print(f"\nSelected -> {args.out_config}")
    print(json.dumps({k: selection[k] for k in ("grid_consistent", "real_station_elev")}))


if __name__ == "__main__":
    main()
