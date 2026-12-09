"""Extra terrain covariates for the KED drift: slope, aspect, and topographic position (TPI).

The plain KED drift only uses elevation and LV95 coordinates, while the neural models see seven
terrain channels. These covariates give the drift comparable terrain information. The
topographic position index TPI_r = z - mean elevation within ~r km lets a daily-fitted drift
represent valley-bottom cold pools (negative TPI) versus ridges and slopes (positive TPI).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter

from swiss_climate_flow.data.preprocessing import bilinear_sample_2d

SLOPE_ASPECT_NAMES = ("slope", "aspect_sin", "aspect_cos")


def smoothed_elevation(
    dem_m: np.ndarray,
    valid_mask: np.ndarray,
    radius_km: float,
    resolution_km: int = 1,
) -> np.ndarray:
    """Mean elevation of valid cells in a (2r + 1) x (2r + 1) cell window around each cell.

    Cells outside valid_mask (no DEM data) are excluded from the mean, so the window shrinks
    near the national border instead of being pulled towards zero.
    """
    half = max(1, round(radius_km / resolution_km))
    size = 2 * half + 1
    mask = valid_mask.astype(np.float64)
    num = uniform_filter(np.where(valid_mask, dem_m, 0.0).astype(np.float64), size, mode="constant")
    den = uniform_filter(mask, size, mode="constant")
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), np.nan)


@dataclass(frozen=True)
class KedCovariateSpec:
    """Which extra covariates enter the KED drift, and the ridge strength of the drift fit."""

    slope_aspect: bool = False
    tpi_radii_km: tuple[float, ...] = ()
    ridge_alpha: float = 1e-3

    @property
    def name(self) -> str:
        parts = []
        if self.slope_aspect:
            parts.append("slope_aspect")
        if self.tpi_radii_km:
            parts.append("tpi_" + "_".join(f"{r:g}km" for r in self.tpi_radii_km))
        base = "+".join(parts) if parts else "elev_only"
        return f"{base}|ridge={self.ridge_alpha:g}"

    def to_dict(self) -> dict:
        return {
            "slope_aspect": self.slope_aspect,
            "tpi_radii_km": list(self.tpi_radii_km),
            "ridge_alpha": self.ridge_alpha,
        }

    @classmethod
    def from_dict(cls, d: dict) -> KedCovariateSpec:
        return cls(
            slope_aspect=bool(d.get("slope_aspect", False)),
            tpi_radii_km=tuple(float(r) for r in d.get("tpi_radii_km", ())),
            ridge_alpha=float(d.get("ridge_alpha", 1e-3)),
        )


@dataclass
class TerrainCovariateBuilder:
    """Evaluate the extra KED covariates at arbitrary (row, col) points with a given elevation.

    TPI is computed from the elevation actually used for each point (station altitude for real
    stations, grid elevation for grid cells), so a valley-floor station below its 1 km cell
    keeps its negative topographic position.
    """

    terrain: np.ndarray
    terrain_names: Sequence[str]
    dem_m: np.ndarray
    valid_mask: np.ndarray
    spec: KedCovariateSpec
    resolution_km: int = 1
    _grids: dict[str, np.ndarray] = field(init=False, repr=False)
    _smooth: dict[float, np.ndarray] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._grids = {}
        if self.spec.slope_aspect:
            names = list(self.terrain_names)
            for n in SLOPE_ASPECT_NAMES:
                self._grids[n] = np.asarray(self.terrain[names.index(n)], dtype=np.float64)
        self._smooth = {
            r: smoothed_elevation(self.dem_m, self.valid_mask, r, self.resolution_km)
            for r in self.spec.tpi_radii_km
        }

    @property
    def names(self) -> list[str]:
        return list(self._grids) + [f"tpi_{r:g}km" for r in self._smooth]

    def __call__(self, rows: np.ndarray, cols: np.ndarray, elev_m: np.ndarray) -> np.ndarray:
        """Return covariates of shape (N, P) at the given points (P may be 0)."""
        rows = np.asarray(rows, dtype=np.float64)
        cols = np.asarray(cols, dtype=np.float64)
        z = np.asarray(elev_m, dtype=np.float64)
        columns = [bilinear_sample_2d(g, rows, cols) for g in self._grids.values()]
        columns += [z - bilinear_sample_2d(s, rows, cols) for s in self._smooth.values()]
        if not columns:
            return np.zeros((len(rows), 0), dtype=np.float64)
        return np.column_stack(columns).astype(np.float64)
