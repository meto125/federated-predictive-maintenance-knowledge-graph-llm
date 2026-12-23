"""Typed experiment configuration, optionally overridden from a TOML file.

Defaults here are the values used for the reported results; ``configs/*.toml``
only records deviations (e.g. ``quick.toml`` for smoke tests).
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainConfig:
    """Federated / local optimisation settings shared by both datasets."""

    rounds: int = 30
    local_epochs: int = 1
    batch_size: int = 256
    lr: float = 1e-3
    strategy: str = "fedavg"  # fedavg | fedprox
    mu: float = 0.0  # FedProx proximal coefficient (0 = FedAvg)
    finetune_epochs: int = 0  # >0 enables FedAvg+FT personalisation
    client_fraction: float = 1.0
    # Privacy (Section 5 of the brief)
    dp_noise_multiplier: float = 0.0  # sigma; noise std on the update sum = sigma * clip
    dp_clip: float = 0.0  # L2 clip per client update; 0 disables clipping and DP
    dp_delta: float = 1e-5
    secure_aggregation: bool = False


@dataclass(frozen=True)
class CMAPSSConfig:
    train_sources: tuple[str, ...] = ("FD001", "FD002", "FD003")
    held_out: str = "FD004"
    window: int = 30
    max_rul: float = 125.0
    val_fraction: float = 0.2
    condition_norm: bool = True
    partition: str = "natural"  # natural | split | dirichlet
    n_clients: int = 3
    alpha: float = 1.0  # Dirichlet concentration (partition="dirichlet")
    max_engines: int = 0  # >0 truncates each source (smoke tests only)
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.2


@dataclass(frozen=True)
class AzureConfig:
    train_models: tuple[str, ...] = ("model1", "model3", "model4")
    held_out: str = "model2"
    horizon_hours: int = 24
    sample_every_hours: int = 3
    train_end: str = "2015-09-01"
    val_end: str = "2015-11-01"
    max_machines: int = 0  # >0 truncates each client (smoke tests only)
    hidden: int = 64
    dropout: float = 0.2


@dataclass(frozen=True)
class ExperimentConfig:
    train: TrainConfig = field(default_factory=TrainConfig)
    cmapss: CMAPSSConfig = field(default_factory=CMAPSSConfig)
    azure: AzureConfig = field(default_factory=AzureConfig)


def _apply(section: Any, overrides: dict[str, Any]) -> Any:
    known = {f.name: f for f in fields(section)}
    unknown = set(overrides) - set(known)
    if unknown:
        raise KeyError(f"Unknown {type(section).__name__} keys: {sorted(unknown)}")
    coerced = {
        key: tuple(value) if isinstance(value, list) else value for key, value in overrides.items()
    }
    return replace(section, **coerced)


def load_config(path: str | Path | None = None) -> ExperimentConfig:
    config = ExperimentConfig()
    if path is None:
        return config
    raw = tomllib.loads(Path(path).read_text())
    unknown_sections = set(raw) - {"train", "cmapss", "azure"}
    if unknown_sections:
        raise KeyError(f"Unknown config sections: {sorted(unknown_sections)}")
    return ExperimentConfig(
        train=_apply(config.train, raw.get("train", {})),
        cmapss=_apply(config.cmapss, raw.get("cmapss", {})),
        azure=_apply(config.azure, raw.get("azure", {})),
    )
