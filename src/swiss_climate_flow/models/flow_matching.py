"""Optimal Transport Conditional Flow Matching (OT-CFM) loss, EMA, and ODE sampling."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


def doy_to_sincos(doy: torch.Tensor) -> torch.Tensor:
    """Convert day-of-year (1..366) tensor of shape (B,) to cyclical (sin, cos) of shape (B, 2)."""
    angle = 2.0 * torch.pi * (doy.float() - 1.0) / 365.25
    return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)


def otcfm_masked_loss(
    model: nn.Module,
    x1: torch.Tensor,
    terrain: torch.Tensor,
    doy_sincos: torch.Tensor | None,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked OT-CFM MSE loss over valid Swiss domain pixels.

    Args:
        model: velocity network v_theta(x_t, t, terrain, doy_sincos)
        x1: standardized clean target fields, shape (B, 1, H, W), zero outside valid_mask
        terrain: static terrain channels, shape (1 or B, C, H, W)
        doy_sincos: cyclical day-of-year, shape (B, 2) or None
        valid_mask: binary mask, shape (1, 1, H, W)
    """
    b = x1.shape[0]
    device = x1.device

    # Stratified uniform t in (0, 1) to reduce minibatch gradient variance
    t = (
        torch.arange(b, device=device, dtype=x1.dtype)
        + torch.rand(b, device=device, dtype=x1.dtype)
    ) / b
    t_view = t[:, None, None, None]

    x0 = torch.randn_like(x1) * valid_mask
    x1_masked = x1 * valid_mask

    x_t = (1.0 - t_view) * x0 + t_view * x1_masked
    target_v = x1_masked - x0

    pred_v = model(x_t, t, terrain, doy_sincos)
    sq_err = (pred_v - target_v).pow(2) * valid_mask
    denom = valid_mask.sum() * b
    return sq_err.sum() / denom.clamp(min=1.0)


@torch.no_grad()
def sample_unconditional(
    model: nn.Module,
    terrain: torch.Tensor,
    doy_sincos: torch.Tensor | None,
    valid_mask: torch.Tensor,
    num_samples: int,
    num_steps: int = 30,
    seed: int | None = None,
) -> torch.Tensor:
    """Integrate dx/dt = v_theta(x_t, t, c) from t=0 to t=1 using midpoint (RK2) solver."""
    device = terrain.device
    _, _, h, w = valid_mask.shape
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    x = torch.randn((num_samples, 1, h, w), generator=gen).to(device) * valid_mask

    if doy_sincos is not None and doy_sincos.shape[0] == 1 and num_samples > 1:
        doy_sincos = doy_sincos.expand(num_samples, -1)

    dt = 1.0 / num_steps
    for i in range(num_steps):
        t0 = torch.full((num_samples,), i * dt, device=device, dtype=x.dtype)
        t_mid = torch.full((num_samples,), (i + 0.5) * dt, device=device, dtype=x.dtype)
        v0 = model(x, t0, terrain, doy_sincos) * valid_mask
        x_mid = x + 0.5 * dt * v0
        v_mid = model(x_mid, t_mid, terrain, doy_sincos) * valid_mask
        x = (x + dt * v_mid) * valid_mask
    return x


class ModelEMA:
    """Exponential Moving Average copy of a PyTorch model with early-step decay warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = decay
        self.step = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for ema_p, p in zip(self.ema.parameters(), model.parameters()):
            ema_p.mul_(d).add_(p.data, alpha=1.0 - d)
        for ema_b, b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(b)
