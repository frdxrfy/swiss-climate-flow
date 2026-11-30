"""Smoke tests for package setup and runtime utilities."""

from pathlib import Path

from swiss_climate_flow import __version__
from swiss_climate_flow.utils import get_device, load_config, seed_everything


def test_version_and_device() -> None:
    assert __version__ == "0.1.0"
    seed_everything(42)
    dev = get_device()
    assert dev.type in {"cuda", "mps", "cpu"}


def test_configs_load() -> None:
    root = Path(__file__).resolve().parents[1]
    for cfg_name in ("tabsd_2km.yaml", "tabsd_1km.yaml"):
        cfg = load_config(root / "configs" / cfg_name)
        assert cfg["experiment"]["target_variable"] == "TabsD"
        assert len(cfg["data"]["padded_shape"]) == 2
