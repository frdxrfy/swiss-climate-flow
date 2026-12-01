"""Phase 0 environment check: verify imports and benchmark PyTorch MPS/CUDA/CPU."""

from __future__ import annotations

import importlib
import time

import torch
import torch.nn as nn

from swiss_climate_flow.utils import get_device

REQUIRED_PACKAGES = [
    "numpy",
    "scipy",
    "pandas",
    "xarray",
    "netCDF4",
    "pystac_client",
    "rasterio",
    "pyproj",
    "pykrige",
    "sklearn",
    "matplotlib",
    "yaml",
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    print(f"PyTorch: {torch.__version__}")
    device = get_device()
    print(f"Selected device: {device}")

    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except Exception as exc:  # noqa: BLE001
            missing.append((pkg, str(exc)))

    if missing:
        print("Missing/broken packages:")
        for pkg, err in missing:
            print(f"  - {pkg}: {err}")
    else:
        print(f"All {len(REQUIRED_PACKAGES)} core geo/ML packages imported cleanly.")

    # Quick forward+backward conv timing at 2 km (128x192) and 1 km (256x384)
    net = nn.Sequential(
        nn.Conv2d(8, 32, kernel_size=3, padding=1),
        nn.SiLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.SiLU(),
        nn.Conv2d(32, 1, kernel_size=3, padding=1),
    ).to(device)

    for label, shape in [
        ("2 km (128x192, B=16)", (16, 8, 128, 192)),
        ("1 km (256x384, B=8)", (8, 8, 256, 384)),
    ]:
        x = torch.randn(*shape, device=device)
        # Warmup
        loss = net(x).pow(2).mean()
        loss.backward()
        net.zero_grad()
        _sync(device)

        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            loss = net(x).pow(2).mean()
            loss.backward()
            net.zero_grad()
        _sync(device)
        ms = (time.perf_counter() - t0) * 1000 / iters
        print(f"Conv fwd+bwd benchmark [{label}]: {ms:.1f} ms/iter")


if __name__ == "__main__":
    main()
