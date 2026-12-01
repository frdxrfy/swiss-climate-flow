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


def test_log_csv_and_sample_cases() -> None:
    import csv

    import numpy as np

    root = Path(__file__).resolve().parents[1]
    with (root / "log.csv").open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "date",
            "commit",
            "label",
            "split",
            "cases",
            "partial",
            "mean_score",
            "correct",
            "cost_usd",
            "note",
        ]
        rows = list(reader)
        assert len(rows) >= 4
        assert all(r["split"] in {"dev", "test"} for r in rows)

    sample = np.load(root / "cases" / "dev_sample_2km.npz", allow_pickle=True)
    assert sample["fields"].shape == (12, 128, 192)
    assert (root / "cases" / "tabsd_2km_ema_fp16.pt").exists()
