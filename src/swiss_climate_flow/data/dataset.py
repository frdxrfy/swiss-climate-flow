"""Unified 1 km / 2 km dataset loader, terrain ablation selector, and day stratification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from swiss_climate_flow.data.preprocessing import bilinear_sample_2d

NO_TERRAIN_KEEP_NAMES = ("norm_x", "norm_y", "valid_mask")


@dataclass(frozen=True)
class ClimateDataset:
    """Single interface hiding 1 km float16 memmap vs. 2 km float32 archive storage."""

    resolution_km: int
    fields: np.ndarray  # (T, H, W) array or read-only memmap
    terrain: np.ndarray  # (C, H, W) float32
    terrain_names: tuple[str, ...]
    dem_m: np.ndarray  # (H, W) float32
    valid_mask: np.ndarray  # (H, W) bool
    dates: np.ndarray  # (T,) str YYYY-MM-DD
    doy: np.ndarray  # (T,) int16
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    temp_mean: float
    temp_std: float
    stations_meta: pd.DataFrame
    station_real_temp: np.ndarray  # (T, N_st) float32
    target_variable: str = "TabsD"  # "TabsD" (linear) or "RhiresD" (log1p)

    def to_model_space(self, arr: np.ndarray) -> np.ndarray:
        """Transform physical units (°C or mm/day) to standardized model space."""
        vals = np.asarray(arr, dtype=np.float32)
        if self.target_variable.lower() == "rhiresd":
            vals = np.log1p(np.maximum(vals, 0.0))
        return (vals - self.temp_mean) / self.temp_std

    def from_model_space(self, arr: np.ndarray) -> np.ndarray:
        """Invert standardized model space back to physical units (°C or mm/day >= 0)."""
        vals = np.asarray(arr, dtype=np.float32) * self.temp_std + self.temp_mean
        if self.target_variable.lower() == "rhiresd":
            # Clip log1p upper bound safely to avoid expm1 overflow on noisy outliers
            vals = np.expm1(np.clip(vals, 0.0, 6.2))
        return vals

    @property
    def height(self) -> int:
        return int(self.valid_mask.shape[0])

    @property
    def width(self) -> int:
        return int(self.valid_mask.shape[1])

    @property
    def station_rows(self) -> np.ndarray:
        col = "row_1km" if self.resolution_km == 1 else "row_2km"
        return self.stations_meta[col].values.astype(np.float64)

    @property
    def station_cols(self) -> np.ndarray:
        col = "col_1km" if self.resolution_km == 1 else "col_2km"
        return self.stations_meta[col].values.astype(np.float64)

    @property
    def station_grid_elev_m(self) -> np.ndarray:
        col = "grid_elev_1km_m" if self.resolution_km == 1 else "grid_elev_2km_m"
        return self.stations_meta[col].values.astype(np.float64)

    @property
    def station_elev_diff_m(self) -> np.ndarray:
        col = "elev_diff_1km_m" if self.resolution_km == 1 else "elev_diff_2km_m"
        return self.stations_meta[col].values.astype(np.float64)

    def split_indices(self, split: str) -> np.ndarray:
        if split == "train":
            return self.train_idx
        if split == "val":
            return self.val_idx
        if split == "test":
            return self.test_idx
        raise ValueError(f"Unknown split '{split}'; expected train, val, or test.")

    def grid_pseudo_observations(self, day_indices: np.ndarray) -> np.ndarray:
        """Bilinearly sample ground-truth gridded fields at station coords for selected days."""
        day_fields = np.asarray(self.fields[day_indices], dtype=np.float32)
        return bilinear_sample_2d(day_fields, self.station_rows, self.station_cols).astype(
            np.float32
        )

    @classmethod
    def load(
        cls, data_dir: Path, resolution_km: int = 2, target: str = "TabsD"
    ) -> ClimateDataset:
        if resolution_km not in {1, 2}:
            raise ValueError(f"Unsupported resolution_km={resolution_km}; expected 1 or 2.")

        stations_meta = pd.read_csv(data_dir / "stations_meta.csv")
        if target.lower() == "rhiresd":
            if resolution_km != 1:
                raise ValueError("RhiresD dataset is stored at 1 km resolution.")
            meta = np.load(data_dir / "rhiresd_1km_meta.npz", allow_pickle=True)
            fields = np.load(data_dir / "rhiresd_1km_fields.npy", mmap_mode="r")
            st_npz = np.load(data_dir / "stations_daily_precip.npz", allow_pickle=True)
            return cls(
                resolution_km=1,
                fields=fields,
                terrain=meta["terrain"].astype(np.float32),
                terrain_names=tuple(str(x) for x in meta["terrain_names"]),
                dem_m=meta["dem_m"].astype(np.float32),
                valid_mask=meta["valid_mask"].astype(bool),
                dates=meta["dates"],
                doy=meta["doy"],
                train_idx=meta["train_idx"],
                val_idx=meta["val_idx"],
                test_idx=meta["test_idx"],
                temp_mean=float(meta["log1p_mean"]),
                temp_std=float(meta["log1p_std"]),
                stations_meta=stations_meta,
                station_real_temp=st_npz["real_precip"].astype(np.float32),
                target_variable="RhiresD",
            )

        if resolution_km == 2:
            meta = np.load(data_dir / "tabsd_2km.npz", allow_pickle=True)
            fields = meta["fields"]
        else:
            meta = np.load(data_dir / "tabsd_1km_meta.npz", allow_pickle=True)
            fields = np.load(data_dir / "tabsd_1km_fields.npy", mmap_mode="r")

        st_npz = np.load(data_dir / "stations_daily_temp.npz", allow_pickle=True)

        return cls(
            resolution_km=resolution_km,
            fields=fields,
            terrain=meta["terrain"].astype(np.float32),
            terrain_names=tuple(str(x) for x in meta["terrain_names"]),
            dem_m=meta["dem_m"].astype(np.float32),
            valid_mask=meta["valid_mask"].astype(bool),
            dates=meta["dates"],
            doy=meta["doy"],
            train_idx=meta["train_idx"],
            val_idx=meta["val_idx"],
            test_idx=meta["test_idx"],
            temp_mean=float(meta["temp_mean"]),
            temp_std=float(meta["temp_std"]),
            stations_meta=stations_meta,
            station_real_temp=st_npz["real_temp"].astype(np.float32),
            target_variable="TabsD",
        )


def select_terrain_channels(
    terrain: np.ndarray,
    terrain_names: tuple[str, ...],
    ablation: str = "none",
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return full terrain channels or drop elevation/slope/aspect for the no_terrain ablation."""
    if ablation != "no_terrain":
        return terrain, terrain_names
    keep_idx = [i for i, name in enumerate(terrain_names) if name in NO_TERRAIN_KEEP_NAMES]
    if not keep_idx:
        raise ValueError(f"Expected {NO_TERRAIN_KEEP_NAMES} in terrain_names={terrain_names}")
    return terrain[keep_idx], tuple(terrain_names[i] for i in keep_idx)


def select_stratified_days(
    dates: np.ndarray,
    split_idx: np.ndarray,
    per_month_per_year: int = 1,
) -> np.ndarray:
    """Deterministically pick seasonally stratified days (1, 2, or 4 days per month per year)."""
    dt = pd.to_datetime(dates[split_idx])
    if per_month_per_year == 1:
        target_days = [15]
    elif per_month_per_year == 2:
        target_days = [5, 20]
    elif per_month_per_year == 4:
        target_days = [3, 10, 17, 24]
    else:
        step = max(1, 28 // per_month_per_year)
        target_days = list(range(1, 29, step))[:per_month_per_year]
    return split_idx[np.isin(dt.day, target_days)]
