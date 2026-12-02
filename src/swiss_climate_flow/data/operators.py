"""Differentiable sparse bilinear observation operator A(x) and exact adjoint A^T(y)."""

from __future__ import annotations

import numpy as np
import torch


class BilinearStationOperator:
    """Linear operator extracting bilinearly interpolated field values at station coordinates.

    Implemented purely with gather / index_add so forward, backward, adjoint, and exact
    (A A^T + lambda I)^-1 proximal projections run fast and identically on CPU, MPS, and CUDA.
    """

    def __init__(
        self,
        height: int,
        width: int,
        rows: np.ndarray | torch.Tensor,
        cols: np.ndarray | torch.Tensor,
        device: torch.device | str = "cpu",
    ) -> None:
        self.height = int(height)
        self.width = int(width)
        self.device = torch.device(device)

        rows_np = np.asarray(rows, dtype=np.float64)
        cols_np = np.asarray(cols, dtype=np.float64)
        self.n_obs = len(rows_np)

        r0 = np.clip(np.floor(rows_np).astype(np.int64), 0, height - 1)
        c0 = np.clip(np.floor(cols_np).astype(np.int64), 0, width - 1)
        r1 = np.clip(r0 + 1, 0, height - 1)
        c1 = np.clip(c0 + 1, 0, width - 1)

        dr = (rows_np - r0).astype(np.float32)
        dc = (cols_np - c0).astype(np.float32)

        idx00 = r0 * width + c0
        idx01 = r0 * width + c1
        idx10 = r1 * width + c0
        idx11 = r1 * width + c1

        w00 = (1.0 - dr) * (1.0 - dc)
        w01 = (1.0 - dr) * dc
        w10 = dr * (1.0 - dc)
        w11 = dr * dc

        # Shape (N_obs, 4)
        self.indices = torch.tensor(
            np.stack([idx00, idx01, idx10, idx11], axis=1), dtype=torch.long, device=self.device
        )
        self.weights = torch.tensor(
            np.stack([w00, w01, w10, w11], axis=1), dtype=torch.float32, device=self.device
        )

        # Precompute Gram matrix G = A A^T of shape (N_obs, N_obs) for exact proximal projections
        self.gram = self._compute_gram()

    def _compute_gram(self) -> torch.Tensor:
        """Compute exact G = A A^T of shape (N_obs, N_obs)."""
        idx = self.indices  # (N, 4)
        w = self.weights  # (N, 4)
        # Pairwise pixel index match: (N, 4, 1, 1) == (1, 1, N, 4)
        match = (idx[:, :, None, None] == idx[None, None, :, :]).to(w.dtype)
        w_prod = w[:, :, None, None] * w[None, None, :, :]
        return (match * w_prod).sum(dim=(1, 3))

    def to(self, device: torch.device | str) -> BilinearStationOperator:
        dev = torch.device(device)
        if dev == self.device:
            return self
        self.device = dev
        self.indices = self.indices.to(dev)
        self.weights = self.weights.to(dev)
        self.gram = self.gram.to(dev)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply A(x). Input x: (..., H, W) -> output: (..., N_obs)."""
        lead = x.shape[:-2]
        flat = x.reshape(*lead, self.height * self.width)
        # Gather 4 corners for all N_obs stations: (..., N_obs * 4)
        idx_flat = self.indices.reshape(-1)
        gathered = torch.index_select(flat, dim=-1, index=idx_flat)
        gathered = gathered.reshape(*lead, self.n_obs, 4)
        return (gathered * self.weights).sum(dim=-1)

    __call__ = forward

    def adjoint(self, y: torch.Tensor) -> torch.Tensor:
        """Apply exact adjoint A^T(y). Input y: (..., N_obs) -> output: (..., H, W)."""
        lead = y.shape[:-1]
        batch = int(np.prod(lead)) if lead else 1
        y_2d = y.reshape(batch, self.n_obs)  # (B, N)
        weighted = (y_2d.unsqueeze(-1) * self.weights.unsqueeze(0)).reshape(batch, self.n_obs * 4)
        out = torch.zeros((batch, self.height * self.width), dtype=y.dtype, device=y.device)
        idx_exp = self.indices.reshape(1, -1).expand(batch, -1)
        out.scatter_add_(dim=1, index=idx_exp, src=weighted)
        return out.reshape(*lead, self.height, self.width)

    def proximal_step(self, z: torch.Tensor, y: torch.Tensor, reg: float) -> torch.Tensor:
        """Exact closed-form proximal operator:
        argmin_x  0.5 * ||A x - y||_2^2 + 0.5 * reg * ||x - z||_2^2
        = z - A^T (A A^T + reg I)^-1 (A z - y).
        """
        residual = self.forward(z) - y  # (..., N_obs)
        # Solve on CPU if MPS linalg.solve has any issues, then move back (N <= 160 so <0.1ms)
        mat = self.gram + reg * torch.eye(self.n_obs, dtype=z.dtype, device=self.device)
        lead = residual.shape[:-1]
        rhs = residual.reshape(-1, self.n_obs).T  # (N_obs, B)
        sol = torch.linalg.solve(mat.cpu(), rhs.cpu()).to(device=z.device, dtype=z.dtype)
        sol = sol.T.reshape(*lead, self.n_obs)
        return z - self.adjoint(sol)


def estimate_daily_lapse_rate(
    obs_east_m: np.ndarray,
    obs_north_m: np.ndarray,
    obs_elev_m: np.ndarray,
    obs_values: np.ndarray,
    ridge_alpha: float = 1e-2,
    clamp_bounds: tuple[float, float] = (-12.0, 6.0),
) -> float:
    """Estimate vertical temperature lapse rate (degC/km) using ONLY observed stations on a day.

    Fits Ridge-stabilized linear trend T ~ 1 + E_km + N_km + z_km so horizontal synoptic
    gradients do not bias the vertical slope. Returns clamped dT/dz in degC per km.
    """
    ok = np.isfinite(obs_values) & np.isfinite(obs_elev_m)
    if int(ok.sum()) < 5:
        return -6.0

    xe = np.asarray(obs_east_m[ok], dtype=np.float64) / 1000.0
    yn = np.asarray(obs_north_m[ok], dtype=np.float64) / 1000.0
    ze = np.asarray(obs_elev_m[ok], dtype=np.float64) / 1000.0
    yv = np.asarray(obs_values[ok], dtype=np.float64)

    ex_s = max(float(xe.std()), 1.0)
    yn_s = max(float(yn.std()), 1.0)
    ze_s = max(float(ze.std()), 0.1)

    x_mat = np.column_stack(
        [
            np.ones_like(xe),
            (xe - xe.mean()) / ex_s,
            (yn - yn.mean()) / yn_s,
            (ze - ze.mean()) / ze_s,
        ]
    )
    reg = np.diag([0.0, ridge_alpha, ridge_alpha, ridge_alpha])
    beta = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ yv)
    lapse_c_per_km = float(beta[3] / ze_s)
    return float(np.clip(lapse_c_per_km, clamp_bounds[0], clamp_bounds[1]))
