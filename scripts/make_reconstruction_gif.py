"""Generate a minimal Swiss-style GIF and MP4 of 1 km FlowDPS reconstruction (t = 0 -> 1)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from swiss_climate_flow.data.dataset import ClimateDataset
from swiss_climate_flow.data.operators import BilinearStationOperator
from swiss_climate_flow.data.preprocessing import bilinear_sample_2d
from swiss_climate_flow.eval.plotting import FigureStyle, apply_publication_style, clean_map_axis
from swiss_climate_flow.eval.splits import build_standard_splits
from swiss_climate_flow.models.flow_matching import doy_to_sincos
from swiss_climate_flow.models.unet import TerrainConditionedUNet
from swiss_climate_flow.utils import get_device

USI = {
    "black": "#111111",
    "muted": "#666662",
    "gold": "#FFCC52",
    "gold_deep": "#C78D00",
    "crimson": "#A63A3A",
    "gray": "#94948F",
    "track": "#EAEAE5",
}


def _mask_bbox(mask: np.ndarray, pad: int = 4) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    return (
        max(0, int(ys.min()) - pad),
        min(mask.shape[0], int(ys.max()) + pad + 1),
        max(0, int(xs.min()) - pad),
        min(mask.shape[1], int(xs.max()) + pad + 1),
    )


def _load_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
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
        time_conditioned_refine=bool(mcfg.get("time_conditioned_refine", False)),
        dropout=0.0,
    ).to(device)
    model.load_state_dict(ckpt["ema_state_dict"])
    model.eval()
    return model, ckpt


def record_flow_dps_trajectory(
    model: torch.nn.Module,
    op: BilinearStationOperator,
    y_obs: torch.Tensor,
    terrain: torch.Tensor,
    doy_sincos: torch.Tensor,
    valid_mask: torch.Tensor,
    temp_mean: float,
    temp_std: float,
    ensemble_size: int = 8,
    num_steps: int = 40,
    guidance_scale: float = 3.5,
    obs_noise_std: float = 0.03,
    max_grad_norm: float = 25.0,
    seed: int = 42,
) -> list[dict[str, np.ndarray | float]]:
    """Run FlowDPS and capture x_t (sample 0) and clean Tweedie mean x1_hat at every step."""
    device = terrain.device
    _, _, h, w = valid_mask.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((ensemble_size, 1, h, w), generator=gen).to(device) * valid_mask

    y_batch = y_obs.to(device).reshape(1, -1).expand(ensemble_size, -1)
    doy_batch = doy_sincos.expand(ensemble_size, -1)
    eye = torch.eye(op.n_obs, dtype=torch.float32)
    gram_cpu = op.gram.cpu().float()
    dt = 1.0 / num_steps
    sigma_y2 = obs_noise_std**2

    frames: list[dict[str, np.ndarray | float]] = []
    # Initial noise frame (t = 0)
    x0_c = x[0, 0].detach().cpu().numpy() * temp_std + temp_mean
    frames.append({"t": 0.0, "x_t": x0_c, "x1_mean": None})

    for i in range(num_steps):
        t_val = (i + 0.5) * dt
        t = torch.full((ensemble_size,), t_val, device=device, dtype=x.dtype)

        x_in = x.detach().requires_grad_(True)
        v_uncond = model(x_in, t, terrain, doy_batch) * valid_mask
        x1_hat = (x_in + (1.0 - t_val) * v_uncond) * valid_mask

        r_t2 = ((1.0 - t_val) ** 2) / (((1.0 - t_val) ** 2) + (t_val**2) + 1e-8)
        pred_y = op.forward(x1_hat.squeeze(1))
        resid = pred_y - y_batch

        cov_mat = r_t2 * gram_cpu + sigma_y2 * eye
        weighted_resid = torch.linalg.solve(cov_mat, resid.detach().cpu().T).T.to(device=device)
        (grad_x,) = torch.autograd.grad((pred_y * weighted_resid).sum(), x_in)
        grad_x = grad_x * valid_mask

        flat_norm = grad_x.flatten(1).norm(dim=1).clamp(min=1e-8)
        grad_x = grad_x * (max_grad_norm / flat_norm).clamp(max=1.0).view(-1, 1, 1, 1)

        vel_scale = guidance_scale * ((1.0 - t_val) / max(t_val, 0.10))
        v_guided = v_uncond.detach() - vel_scale * grad_x.detach()
        x = (x.detach() + dt * v_guided) * valid_mask

        t_end = (i + 1) * dt
        xt_c = x[0, 0].detach().cpu().numpy() * temp_std + temp_mean
        x1_mean_c = x1_hat[:, 0].detach().mean(dim=0).cpu().numpy() * temp_std + temp_mean
        if i == num_steps - 1:
            # Final state is the clean posterior mean
            final_mean = x[:, 0].detach().mean(dim=0).cpu().numpy() * temp_std + temp_mean
            xt_c = final_mean
            x1_mean_c = final_mean
        frames.append({"t": t_end, "x_t": xt_c, "x1_mean": x1_mean_c})

    return frames


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    device = get_device()
    ds = ClimateDataset.load(root / "data/processed", resolution_km=1)
    model, _ = _load_model(root / "checkpoints/tabsd_1km_main_best.pt", device)

    target_date = "2022-12-15"
    d_idx = int(np.where(ds.dates == target_date)[0][0])
    vm = ds.valid_mask
    r0, r1, c0, c1 = _mask_bbox(vm)
    gt = np.where(vm, np.asarray(ds.fields[d_idx], dtype=np.float32), np.nan)
    vmin, vmax = float(np.nanpercentile(gt, 2)), float(np.nanpercentile(gt, 98))

    # Load exact KED & OK grid RMSE on this day for reference lines
    krig = np.load(root / "outputs/kriging_test_1km_examples.npz", allow_pickle=True)
    kpos = int(np.where(krig["dates"] == target_date)[0][0])
    ked_rmse = float(np.sqrt(np.nanmean((np.where(vm, krig["ked_mean"][kpos], np.nan) - gt) ** 2)))
    ok_rmse = float(np.sqrt(np.nanmean((np.where(vm, krig["ok_mean"][kpos], np.nan) - gt) ** 2)))

    obs_mask = build_standard_splits(ds.stations_meta)["random_50_s0"]
    st_r, st_c = ds.station_rows[obs_mask], ds.station_cols[obs_mask]
    y_obs_c = bilinear_sample_2d(np.asarray(ds.fields[d_idx], dtype=np.float32), st_r, st_c)
    y_obs_norm = torch.tensor((y_obs_c - ds.temp_mean) / ds.temp_std, dtype=torch.float32, device=device)

    terrain_t = torch.from_numpy(ds.terrain).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(vm.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    doy_sc = doy_to_sincos(torch.tensor([int(ds.doy[d_idx])], device=device))
    op = BilinearStationOperator(ds.height, ds.width, st_r, st_c, device=device)

    print(f"Running 40-step 1 km FlowDPS trajectory on {target_date} ({device})...")
    frames = record_flow_dps_trajectory(
        model=model,
        op=op,
        y_obs=y_obs_norm,
        terrain=terrain_t,
        doy_sincos=doy_sc,
        valid_mask=mask_t,
        temp_mean=ds.temp_mean,
        temp_std=ds.temp_std,
        ensemble_size=8,
        num_steps=40,
        guidance_scale=3.5,
        obs_noise_std=0.03,
        max_grad_norm=25.0,
        seed=1000,
    )

    # Compute live Tweedie clean-estimate RMSE across all steps
    ts: list[float] = []
    rmses: list[float] = []
    for f in frames:
        if f["x1_mean"] is None:
            continue
        ts.append(float(f["t"]))
        pred = np.where(vm, f["x1_mean"], np.nan)
        rmses.append(float(np.sqrt(np.nanmean((pred - gt) ** 2))))

    final_rmse = rmses[-1]
    print(f"Done: OK={ok_rmse:.2f} °C | KED={ked_rmse:.2f} °C | FM-FlowDPS={final_rmse:.2f} °C")

    # Render crisp minimal USI-palette PNG frames to temp dir, then encode palette-optimized GIF & MP4
    apply_publication_style(FigureStyle(font_size=12.5, axes_linewidth=1.7))
    sc = st_c - c0
    sr = st_r - r0
    y_max = max(ok_rmse + 0.5, rmses[0] + 0.3, 3.0)

    out_dir = root / "docs/figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_path = out_dir / "flowdps_reconstruction.gif"
    mp4_path = out_dir / "flowdps_reconstruction.mp4"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        frame_idx = 0

        # Sequence: pause 5 frames on t=0 noise, play 40 ODE steps, hold 20 frames on final t=1.00
        schedule = [0] * 5 + list(range(1, len(frames))) + [len(frames) - 1] * 20

        fig = plt.figure(figsize=(10.6, 4.7), dpi=115, facecolor="white")
        gs = fig.add_gridspec(
            2, 2, height_ratios=[0.07, 1.0], width_ratios=[1.52, 1.0],
            left=0.025, right=0.975, top=0.89, bottom=0.11, wspace=0.16, hspace=0.12,
        )
        ax_bar = fig.add_subplot(gs[0, :])
        ax_map = fig.add_subplot(gs[1, 0])
        ax_err = fig.add_subplot(gs[1, 1])

        fig.text(
            0.025, 0.945,
            f"1 km Swiss Temperature Reconstruction via Flow Matching  ·  Untouched Test ({target_date}, 50% Stations)",
            fontsize=12.5, fontweight="bold", color=USI["black"],
        )

        # Initialize static map elements (centered zero-mean winter noise at t=0)
        rng = np.random.default_rng(0)
        mid_c = 0.5 * (vmin + vmax)
        half_span = 0.5 * (vmax - vmin)
        init_noise = np.where(vm, mid_c + rng.standard_normal(vm.shape) * (half_span * 0.75), np.nan)
        init_arr = init_noise[r0:r1, c0:c1]
        im = ax_map.imshow(init_arr, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax_map.scatter(
            sc, sr, c=USI["gold"], s=20, edgecolors=USI["black"], linewidths=0.65,
            label="Observed stations (50%)", zorder=5,
        )
        ax_map.legend(
            loc="lower right", fontsize=9.5, frameon=True,
            facecolor="white", framealpha=0.92, edgecolor="#DFDFDA",
        )
        clean_map_axis(ax_map)
        cb = fig.colorbar(im, ax=ax_map, shrink=0.84, pad=0.02)
        cb.set_label("°C", fontsize=11)
        map_title = ax_map.set_title("", fontsize=12, fontweight="bold", color=USI["black"])

        # Initialize progress bar
        ax_bar.set_xlim(0, 1)
        ax_bar.set_ylim(0, 1)
        ax_bar.axis("off")
        ax_bar.barh(0.5, 1.0, height=0.38, color=USI["track"], edgecolor="none")
        bar_fill = ax_bar.barh(0.5, 0.0, height=0.38, color=USI["gold"], edgecolor="none")[0]
        bar_dot = ax_bar.scatter([0.0], [0.5], s=55, color=USI["black"], zorder=5)

        # Initialize RMSE axis (right-aligned labels so early RMSE drop never overlaps text)
        ax_err.axhline(ok_rmse, color=USI["gray"], linestyle="--", linewidth=1.6)
        ax_err.text(
            0.98, ok_rmse + 0.06, f"Ordinary Kriging ({ok_rmse:.2f} °C)",
            ha="right", fontsize=9.5, color=USI["muted"],
        )
        ax_err.axhline(ked_rmse, color=USI["crimson"], linestyle="--", linewidth=1.8)
        ax_err.text(
            0.98, ked_rmse + 0.06, f"KED w/ Elevation ({ked_rmse:.2f} °C)",
            ha="right", fontsize=9.5, color=USI["crimson"], fontweight="bold",
        )

        (rmse_line,) = ax_err.plot([], [], color=USI["black"], linewidth=2.8, zorder=4)
        rmse_dot = ax_err.scatter([], [], s=75, color=USI["gold"], edgecolors=USI["black"], linewidths=1.4, zorder=6)
        rmse_badge = ax_err.text(
            0.97, 0.94, "", transform=ax_err.transAxes, ha="right", va="top",
            fontsize=11.5, fontweight="bold", color=USI["black"],
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF9E6", edgecolor=USI["gold"], linewidth=1.5),
        )
        ax_err.set_xlim(0.0, 1.04)
        ax_err.set_ylim(0.5, y_max)
        ax_err.set_xlabel("Flow Time  t  (Noise → 1 km Field)", fontsize=11.5)
        ax_err.set_ylabel("Whole-Switzerland RMSE (°C)", fontsize=11.5)
        ax_err.set_title("Live Reconstruction Error", fontsize=12, fontweight="bold", color=USI["black"])
        ax_err.grid(axis="y", alpha=0.22)

        for idx in schedule:
            f = frames[idx]
            t_cur = float(f["t"])
            if idx == 0:
                arr = init_arr
                map_title.set_text("FlowDPS Prior  x(t = 0.00)  —  Gaussian Noise")
            else:
                # Blend decaying noise veil into the live Tweedie clean estimate x1_hat(t)
                clean_c = np.where(vm, f["x1_mean"], np.nan)[r0:r1, c0:c1]
                noise_w = max(0.0, (1.0 - t_cur) ** 2.4) * 0.45
                arr = (1.0 - noise_w) * clean_c + noise_w * init_arr
                if idx == len(frames) - 1:
                    map_title.set_text(r"FlowDPS Posterior Mean  $\hat{x}_1(t = 1.00)$  —  1 km Reconstruction")
                else:
                    map_title.set_text(rf"FlowDPS Prediction  $\hat{{x}}_1(t = {t_cur:.2f})$")
            im.set_data(arr)

            bar_fill.set_width(t_cur)
            bar_dot.set_offsets([[t_cur, 0.5]])

            if idx > 0:
                k = idx  # ts has length len(frames)-1
                rmse_line.set_data(ts[:k], rmses[:k])
                rmse_dot.set_offsets([[ts[k - 1], rmses[k - 1]]])
                cur_r = rmses[k - 1]
                gain = (1.0 - cur_r / ked_rmse) * 100.0
                if cur_r < ked_rmse:
                    rmse_badge.set_text(f"FlowDPS: {cur_r:.2f} °C  (−{gain:.0f}% vs KED)")
                else:
                    rmse_badge.set_text(f"FlowDPS: {cur_r:.2f} °C")
            else:
                rmse_line.set_data([], [])
                rmse_dot.set_offsets(np.empty((0, 2)))
                rmse_badge.set_text("t = 0.00  (Initializing)")

            fig.savefig(tmp_dir / f"frame_{frame_idx:03d}.png", dpi=115, facecolor="white")
            frame_idx += 1

        plt.close(fig)

        # Encode razor-sharp palette-optimized GIF and crisp MP4 with ffmpeg (or PIL fallback)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            palette = tmp_dir / "palette.png"
            subprocess.run(
                [ffmpeg, "-y", "-framerate", "10", "-i", str(tmp_dir / "frame_%03d.png"),
                 "-vf", "palettegen=max_colors=192:stats_mode=diff", str(palette)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [ffmpeg, "-y", "-framerate", "10", "-i", str(tmp_dir / "frame_%03d.png"),
                 "-i", str(palette), "-lavfi", "paletteuse=dither=bayer:bayer_scale=3",
                 "-loop", "0", str(gif_path)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            subprocess.run(
                [ffmpeg, "-y", "-framerate", "10", "-i", str(tmp_dir / "frame_%03d.png"),
                 "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                 str(mp4_path)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            print(f"Saved GIF ({gif_path.stat().st_size / 1e6:.2f} MB) and MP4 ({mp4_path.stat().st_size / 1e6:.2f} MB)")
        else:
            from PIL import Image

            imgs = [Image.open(tmp_dir / f"frame_{i:03d}.png") for i in range(frame_idx)]
            imgs[0].save(gif_path, save_all=True, append_images=imgs[1:], duration=90, loop=0, optimize=True)
            print(f"Saved GIF via PIL ({gif_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
