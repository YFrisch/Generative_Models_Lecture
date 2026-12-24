"""Opt-in setup helpers for notebook kernels; no configuration is applied at import."""

from pathlib import Path
import random

import numpy as np
import torch


def seed_libraries(seed: int, *, seed_python: bool = True) -> None:
    """Seed NumPy and PyTorch (including CUDA), and optionally Python's random module."""
    if seed_python:
        random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_device() -> torch.device:
    """Choose CUDA when available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_notebook_dir() -> Path:
    """Locate the notebook directory when launched from the repo root or notebooks/."""
    notebooks = Path("notebooks")
    return notebooks if notebooks.is_dir() else Path(".")
