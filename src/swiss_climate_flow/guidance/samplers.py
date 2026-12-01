"""Training-free inference-time guidance for sparse station conditioning in Flow Matching.

Implements two complementary posterior samplers:
  1. FlowDPS / PiGDM-style gradient guidance (Pokle et al., 2024): backpropagates the
     exact covariance-weighted sparse station residual through the one-step Tweedie
     predictor x1_hat = x_t + (1 - t) v_theta(x_t, t, c), allowing the U-Net's global
     self-attention and terrain features to propagate station observations across Switzerland.
  2. PnP-Flow (Martin et al., ICLR 2025): gradient-free alternating exact proximal data
     projection and Flow Matching denoising with re-noising (fast, low memory).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from swiss_climate_flow.data.operators import BilinearStationOperator


def sample_flow_dps(
    model: nn.Module,
    op: BilinearStationOperator,
    y_obs: torch.Tensor,
    terrain: torch.Tensor,
    doy_sincos: torch.Tensor | None,
    valid_mask: torch.Tensor,
    ensemble_size: int = 16,
    num_steps: int = 30,
    guidance_scale: float = 1.0,
    obs_noise_std: float = 0.05,
    max_grad_norm: float = 5.0,
    seed: int = 0,
) -> torch.Tensor:
    """Pokle et al. / PiGDM-style gradient-guided posterior sampling for OT-CFM.

    All inputs (y_obs, obs_noise_std) are in standardized model units.
    Returns tensor of shape (ensemble_size, 1, H, W) in standardized model units.
    """
    device = terrain.device
    _, _, h, w = valid_mask.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((ensemble_size, 1, h, w), generator=gen).to(device) * valid_mask

    y_batch = y_obs.to(device).reshape(1, -1).expand(ensemble_size, -1)  # (K, N_obs)
    if doy_sincos is not None and doy_sincos.shape[0] == 1:
        doy_batch = doy_sincos.expand(ensemble_size, -1)
    else:
        doy_batch = doy_sincos

    eye = torch.eye(op.n_obs, dtype=torch.float32)
    gram_cpu = op.gram.cpu().float()
    dt = 1.0 / num_steps
    sigma_y2 = float(obs_noise_std) ** 2

    model.eval()
    for i in range(num_steps):
        t_val = (i + 0.5) * dt
        t = torch.full((ensemble_size,), t_val, device=device, dtype=x.dtype)

        # Enable grad w.r.t. x_t for Tweedie likelihood gradient
        x_in = x.detach().requires_grad_(True)
        v_uncond = model(x_in, t, terrain, doy_batch) * valid_mask
        x1_hat = (x_in + (1.0 - t_val) * v_uncond) * valid_mask  # (K, 1, H, W)

        # PiGDM / Pokle approximate clean variance r_t^2 = (1-t)^2 / ((1-t)^2 + t^2)
        r_t2 = ((1.0 - t_val) ** 2) / (((1.0 - t_val) ** 2) + (t_val**2) + 1e-8)

        # Exact inverse covariance weighting: W_t = (r_t^2 A A^T + sigma_y^2 I)^-1
        pred_y = op.forward(x1_hat.squeeze(1))  # (K, N_obs)
        resid = pred_y - y_batch  # (K, N_obs)

        cov_mat = r_t2 * gram_cpu + sigma_y2 * eye
        weighted_resid = torch.linalg.solve(cov_mat, resid.detach().cpu().T).T.to(device=device)

        # Compute gradient of 0.5 * resid^T W_t resid via dot product with stop-grad W_t resid
        # Note: exact gradient of 0.5 * (Ax1 - y)^T W (Ax1 - y) w.r.t. x_in is (d(Ax1)/dx_in)^T (W resid)
        loss_proxy = (pred_y * weighted_resid).sum()
        (grad_x,) = torch.autograd.grad(loss_proxy, x_in)
        grad_x = grad_x * valid_mask

        # Trust-region per-sample L2 norm clip (prevents early-step blowup on sparse stations)
        flat_norm = grad_x.flatten(1).norm(dim=1).clamp(min=1e-8)
        clip_coef = (max_grad_norm / flat_norm).clamp(max=1.0).view(-1, 1, 1, 1)
        grad_x = grad_x * clip_coef

        # Score-to-velocity factor for OT path: (1 - t) / max(t, 0.1) smoothly ramps in guidance
        # Note: grad_x is +grad(0.5 ||...||^2) = -grad log p(y|x_t), so we SUBTRACT it.
        vel_scale = guidance_scale * ((1.0 - t_val) / max(t_val, 0.10))
        v_guided = v_uncond.detach() - vel_scale * grad_x.detach()

        x = (x.detach() + dt * v_guided) * valid_mask

    return x.detach()


@torch.no_grad()
def sample_pnp_flow(
    model: nn.Module,
    op: BilinearStationOperator,
    y_obs: torch.Tensor,
    terrain: torch.Tensor,
    doy_sincos: torch.Tensor | None,
    valid_mask: torch.Tensor,
    ensemble_size: int = 16,
    num_steps: int = 50,
    prox_reg: float = 0.05,
    step_power: float = 0.5,
    seed: int = 0,
) -> torch.Tensor:
    """Plug-and-Play Flow Matching (Martin et al., ICLR 2025) with exact sparse proximal projection.

    Gradient-free: alternates exact closed-form proximal projection onto observed stations,
    OT re-noising to time t_k, and one-step Flow Matching denoising x1_hat = x_t + (1-t) v_theta.
    """
    device = terrain.device
    _, _, h, w = valid_mask.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Initialize clean estimate x from zero (or light Gaussian)
    x = torch.zeros((ensemble_size, 1, h, w), device=device)
    y_batch = y_obs.to(device).reshape(1, -1).expand(ensemble_size, -1)
    if doy_sincos is not None and doy_sincos.shape[0] == 1:
        doy_batch = doy_sincos.expand(ensemble_size, -1)
    else:
        doy_batch = doy_sincos

    model.eval()
    # Schedule t_k from ~0.02 to ~0.98
    ts = torch.linspace(0.02, 0.98, num_steps, device=device)
    for k in range(num_steps):
        t_val = float(ts[k].item())
        # Step-dependent proximal regularization: stronger data fidelity as t -> 1
        reg_k = prox_reg * ((1.0 - t_val) ** step_power + 1e-3)
        z = op.proximal_step(x.squeeze(1), y_batch, reg=reg_k).unsqueeze(1) * valid_mask

        # Re-noise along OT path to t_val and apply one-step Flow Matching denoiser
        eps = torch.randn((ensemble_size, 1, h, w), generator=gen).to(device) * valid_mask
        x_t = (1.0 - t_val) * eps + t_val * z
        t_vec = torch.full((ensemble_size,), t_val, device=device, dtype=x.dtype)
        v = model(x_t, t_vec, terrain, doy_batch) * valid_mask
        x = (x_t + (1.0 - t_val) * v) * valid_mask

    # Final gentle proximal polish consistent with observation noise
    x = op.proximal_step(x.squeeze(1), y_batch, reg=prox_reg * 0.25).unsqueeze(1) * valid_mask
    return x
