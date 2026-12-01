"""Export a compact, self-contained 12-day dev sample bundle in cases/ for offline evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact dev cases and fp16 EMA weights.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/tabsd_2km_baseline_best.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("cases"))
    parser.add_argument("--year", type=int, default=2020)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(args.data_dir / "tabsd_2km.npz", allow_pickle=True)
    st = np.load(args.data_dir / "stations_daily_temp.npz", allow_pickle=True)
    df_st = pd.read_csv(args.data_dir / "stations_meta.csv")

    dates = pd.to_datetime(d["dates"])
    sel = np.where((dates.year == args.year) & (dates.day == 15))[0]
    assert len(sel) == 12, f"Expected 12 monthly days in {args.year}, got {len(sel)}"

    np.savez_compressed(
        args.out_dir / "dev_sample_2km.npz",
        fields=d["fields"][sel].astype(np.float32),
        terrain=d["terrain"].astype(np.float32),
        dem_m=d["dem_m"].astype(np.float32),
        valid_mask=d["valid_mask"].astype(bool),
        dates=d["dates"][sel],
        doy=d["doy"][sel],
        temp_mean=d["temp_mean"],
        temp_std=d["temp_std"],
        terrain_names=d["terrain_names"],
    )
    df_st.to_csv(args.out_dir / "stations_meta.csv", index=False)
    np.savez_compressed(
        args.out_dir / "stations_daily_temp.npz",
        real_temp=st["real_temp"][sel].astype(np.float32),
        grid_pseudo_2km=st["grid_pseudo_2km"][sel].astype(np.float32),
        dates=st["dates"][sel],
        station_abbr=st["station_abbr"],
    )

    # Export EMA-only weights in float16 (~7.9 MB) for fast offline inference
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    ema_fp16 = {
        k: v.half() if v.is_floating_point() else v for k, v in ckpt["ema_state_dict"].items()
    }
    torch.save(
        {
            "epoch": ckpt["epoch"],
            "val_loss_ema": ckpt["val_loss_ema"],
            "config": ckpt["config"],
            "temp_mean": ckpt["temp_mean"],
            "temp_std": ckpt["temp_std"],
            "ema_state_dict": ema_fp16,
        },
        args.out_dir / "tabsd_2km_ema_fp16.pt",
    )

    for p in sorted(args.out_dir.iterdir()):
        print(f"  {p.name:28s} {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
