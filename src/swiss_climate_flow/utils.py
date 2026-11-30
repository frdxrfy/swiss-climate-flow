"""Shared runtime utilities: device selection, seeding, and YAML config loading."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def get_device(prefer: str | None = None) -> torch.device:
    """Select best available compute device (cuda -> mps -> cpu)."""
    if prefer is not None:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load an experiment configuration YAML file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
