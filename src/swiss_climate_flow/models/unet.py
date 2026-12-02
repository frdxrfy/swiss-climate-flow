"""Terrain- and calendar-conditioned 2D U-Net for Flow Matching velocity prediction."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalEmbedding(nn.Module):
    """Standard sinusoidal positional embedding for continuous flow time t in [0, 1]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=t.dtype)
            / max(half - 1, 1)
        )
        # Scale t in [0, 1] by 1000 for rich frequency separation
        args = (t[:, None] * 1000.0) * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


def _num_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    """Residual block with GroupNorm, SiLU, and FiLM (scale-shift) time/calendar conditioning."""

    def __init__(self, in_ch: int, out_ch: int, emb_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(_num_groups(in_ch), in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, out_ch * 2)
        self.norm2 = nn.GroupNorm(_num_groups(out_ch), out_ch)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb_proj(F.silu(emb)).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """Multi-head 2D self-attention for global spatial coupling across Switzerland."""

    def __init__(self, ch: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(_num_groups(ch), ch)
        self.qkv = nn.Conv2d(ch, ch * 3, kernel_size=1)
        self.proj = nn.Conv2d(ch, ch, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))
        q, k, v = qkv.chunk(3, dim=1)
        head_dim = c // self.num_heads
        q = q.reshape(b, self.num_heads, head_dim, h * w).transpose(-1, -2)  # (B, H, HW, D)
        k = k.reshape(b, self.num_heads, head_dim, h * w).transpose(-1, -2)
        v = v.reshape(b, self.num_heads, head_dim, h * w).transpose(-1, -2)
        attn = F.scaled_dot_product_attention(q, k, v)
        out = attn.transpose(-1, -2).reshape(b, c, h, w)
        return x + self.proj(out)


class Downsample(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class TerrainConditionedUNet(nn.Module):
    """Compact 2D U-Net predicting Flow Matching velocity v_theta(x_t, t, terrain, doy).

    When patch_size > 1, applies lossless PixelUnshuffle -> multi-scale U-Net -> PixelShuffle
    plus a lightweight full-resolution refinement conv to eliminate patch seams while giving
    a ~4x speedup on MPS/GPU hardware.
    """

    def __init__(
        self,
        in_channels: int = 1,
        terrain_channels: int = 7,
        out_channels: int = 1,
        base_channels: int = 32,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        patch_size: int = 1,
        use_calendar_conditioning: bool = True,
        time_conditioned_refine: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.terrain_channels = terrain_channels
        self.out_channels = out_channels
        self.patch_size = int(patch_size)
        self.use_calendar_conditioning = use_calendar_conditioning
        self.time_conditioned_refine = bool(time_conditioned_refine)

        p2 = self.patch_size * self.patch_size
        eff_in_ch = (in_channels + terrain_channels) * p2
        eff_out_ch = out_channels * p2

        emb_dim = base_channels * 4
        self.time_mlp = nn.Sequential(
            SinusoidalEmbedding(base_channels),
            nn.Linear(base_channels, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        if use_calendar_conditioning:
            self.cal_mlp = nn.Sequential(
                nn.Linear(2, emb_dim),
                nn.SiLU(),
                nn.Linear(emb_dim, emb_dim),
            )
        else:
            self.cal_mlp = None

        self.stem = nn.Conv2d(eff_in_ch, base_channels, kernel_size=3, padding=1)

        # Encoder
        self.down_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        ch = base_channels
        skip_channels = [ch]
        n_levels = len(channel_mults)

        for lvl, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(ResBlock(ch, out_ch, emb_dim, dropout=dropout))
                ch = out_ch
                skip_channels.append(ch)
            # Apply self-attention at the coarsest encoder level (e.g. 16x24 at 2 km)
            attn = SelfAttention2d(ch, num_heads=4) if lvl == n_levels - 1 else nn.Identity()
            self.down_blocks.append(nn.ModuleDict({"blocks": blocks, "attn": attn}))
            if lvl < n_levels - 1:
                self.downsamplers.append(Downsample(ch))
                skip_channels.append(ch)

        # Bottleneck
        self.mid_block1 = ResBlock(ch, ch, emb_dim, dropout=dropout)
        self.mid_attn = SelfAttention2d(ch, num_heads=4)
        self.mid_block2 = ResBlock(ch, ch, emb_dim, dropout=dropout)

        # Decoder
        self.up_blocks = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        for lvl, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                blocks.append(ResBlock(ch + skip_ch, out_ch, emb_dim, dropout=dropout))
                ch = out_ch
            attn = SelfAttention2d(ch, num_heads=4) if lvl == n_levels - 1 else nn.Identity()
            self.up_blocks.append(nn.ModuleDict({"blocks": blocks, "attn": attn}))
            if lvl > 0:
                self.upsamplers.append(Upsample(ch))

        self.out_norm = nn.GroupNorm(_num_groups(ch), ch)
        self.out_conv = nn.Conv2d(ch, eff_out_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        if self.patch_size > 1:
            ref_in = out_channels + in_channels + terrain_channels
            if self.time_conditioned_refine:
                # Full-resolution time-conditioned refinement preserves per-pixel x_t noise and 1 km terrain detail
                self.refine_block = ResBlock(ref_in, 24, emb_dim, dropout=0.0)
                self.refine_out = nn.Conv2d(24, out_channels, kernel_size=1)
                nn.init.zeros_(self.refine_out.weight)
                nn.init.zeros_(self.refine_out.bias)
                self.x_skip_scale = nn.Linear(emb_dim, out_channels)
                nn.init.zeros_(self.x_skip_scale.weight)
                nn.init.zeros_(self.x_skip_scale.bias)
                self.refine = None
            else:
                self.refine = nn.Sequential(
                    nn.Conv2d(ref_in, 16, kernel_size=3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(16, out_channels, kernel_size=3, padding=1),
                )
                nn.init.zeros_(self.refine[-1].weight)
                nn.init.zeros_(self.refine[-1].bias)
                self.refine_block = None
        else:
            self.refine = None
            self.refine_block = None

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        terrain: torch.Tensor,
        doy_sincos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = x_t.shape[0]
        if terrain.shape[0] == 1 and b > 1:
            terrain = terrain.expand(b, -1, -1, -1)

        emb = self.time_mlp(t)
        if self.use_calendar_conditioning and doy_sincos is not None:
            emb = emb + self.cal_mlp(doy_sincos)

        inp = torch.cat([x_t, terrain], dim=1)
        if self.patch_size > 1:
            inp = F.pixel_unshuffle(inp, self.patch_size)

        h = self.stem(inp)
        skips = [h]

        for lvl, down in enumerate(self.down_blocks):
            for blk in down["blocks"]:
                h = blk(h, emb)
                skips.append(h)
            h = down["attn"](h)
            if lvl < len(self.downsamplers):
                h = self.downsamplers[lvl](h)
                skips.append(h)

        h = self.mid_block1(h, emb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, emb)

        for idx, up in enumerate(self.up_blocks):
            for blk in up["blocks"]:
                h = torch.cat([h, skips.pop()], dim=1)
                h = blk(h, emb)
            h = up["attn"](h)
            if idx < len(self.upsamplers):
                h = self.upsamplers[idx](h)

        out = self.out_conv(F.silu(self.out_norm(h)))
        if self.patch_size > 1:
            out = F.pixel_shuffle(out, self.patch_size)
            if self.time_conditioned_refine and self.refine_block is not None:
                skip_w = self.x_skip_scale(F.silu(emb))[:, :, None, None]
                ref_h = self.refine_block(torch.cat([out, x_t, terrain], dim=1), emb)
                out = out + skip_w * x_t + self.refine_out(F.silu(ref_h))
            elif self.refine is not None:
                out = out + self.refine(torch.cat([out, x_t, terrain], dim=1))
        return out
