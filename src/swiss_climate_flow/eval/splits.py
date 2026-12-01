"""Deterministic station hold-out split generators (random sparsity, regional, high-altitude)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from swiss_climate_flow.data.preprocessing import VALAIS_BBOX_LV95


def random_holdout_mask(n_stations: int, hide_fraction: float, seed: int) -> np.ndarray:
    """Return boolean obs_mask (True = observed, False = hidden) for random hold-out."""
    rng = np.random.default_rng(seed)
    n_hide = max(1, int(round(n_stations * hide_fraction)))
    perm = rng.permutation(n_stations)
    obs_mask = np.ones(n_stations, dtype=bool)
    obs_mask[perm[:n_hide]] = False
    return obs_mask


def regional_block_holdout_mask(
    df_stations: pd.DataFrame,
    bbox_lv95: tuple[float, float, float, float] = VALAIS_BBOX_LV95,
) -> np.ndarray:
    """Hide all stations inside a geographic LV95 bounding box (default: Valais/Southern Alps)."""
    e_min, e_max, n_min, n_max = bbox_lv95
    in_box = (
        (df_stations["east_lv95"].values >= e_min)
        & (df_stations["east_lv95"].values <= e_max)
        & (df_stations["north_lv95"].values >= n_min)
        & (df_stations["north_lv95"].values <= n_max)
    )
    return ~in_box


def high_altitude_holdout_mask(
    df_stations: pd.DataFrame,
    threshold_m: float = 1500.0,
) -> np.ndarray:
    """Hide all stations strictly above threshold_m (default: 1500 m)."""
    return ~(df_stations["station_elev_m"].values > threshold_m)


def build_standard_splits(
    df_stations: pd.DataFrame,
    holdout_fractions: tuple[float, ...] = (0.2, 0.5, 0.8),
    seeds: tuple[int, ...] = (0, 1, 2),
    high_altitude_m: float = 1500.0,
) -> dict[str, np.ndarray]:
    """Generate the standard suite of boolean obs_mask arrays (True = observed, False = held out)."""
    n_st = len(df_stations)
    splits: dict[str, np.ndarray] = {}
    for frac in holdout_fractions:
        pct = int(round(frac * 100))
        for s in seeds:
            splits[f"random_{pct}_s{s}"] = random_holdout_mask(n_st, frac, seed=100 * pct + s)
    splits["regional_valais"] = regional_block_holdout_mask(df_stations)
    splits[f"high_alt_{int(high_altitude_m)}m"] = high_altitude_holdout_mask(
        df_stations, threshold_m=high_altitude_m
    )
    return splits
