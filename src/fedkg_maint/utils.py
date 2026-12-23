"""Small shared helpers: seeding, logging, paths and JSON I/O."""

from __future__ import annotations

import json
import logging
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

LOG_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def get_logger(name: str) -> logging.Logger:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=os.environ.get("FEDKG_LOG_LEVEL", "INFO"), format=LOG_FORMAT)
    return logging.getLogger(name)


def set_seed(seed: int) -> None:
    """Seed global RNGs. NumPy randomness is always drawn from explicit
    ``np.random.Generator`` objects derived from the same seed."""
    random.seed(seed)
    torch.manual_seed(seed)


def device() -> torch.device:
    """Compute device: FEDKG_DEVICE if set, else Apple-GPU (MPS) / CUDA when present."""
    requested = os.environ.get("FEDKG_DEVICE")
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def data_root() -> Path:
    """Directory holding the raw datasets (override with FEDKG_DATA_DIR)."""
    return Path(os.environ.get("FEDKG_DATA_DIR", "data"))


def results_root() -> Path:
    """Directory receiving run artefacts, tables and figures (override with FEDKG_RESULTS_DIR)."""
    return Path(os.environ.get("FEDKG_RESULTS_DIR", "results"))


def _to_jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(payload), indent=2, sort_keys=False) + "\n")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())
