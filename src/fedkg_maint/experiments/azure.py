"""Azure experiment setup: one factory per machine model, one model held out."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import AzureConfig
from ..data.azure import COMPONENTS, FEATURES, build_client, build_features, load_tables
from ..tasks import FailureTask
from ..utils import data_root, get_logger, results_root
from .common import Setup

log = get_logger(__name__)


def feature_frame(cfg: AzureConfig, data_dir: Path | None = None) -> pd.DataFrame:
    """Engineered features for all machines, cached on disk (pure function of the CSVs).

    Caching the *joint* frame is a simulation convenience only: every feature is
    computed per machine from that machine's own history.
    """
    cache = results_root() / "cache" / f"azure_h{cfg.horizon_hours}_s{cfg.sample_every_hours}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    log.info("Building Azure features (one-off, cached at %s)", cache)
    frame = build_features(
        load_tables(data_dir or data_root()), cfg.horizon_hours, cfg.sample_every_hours
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(cache)
    return frame


def prepare(cfg: AzureConfig, seed: int, data_dir: Path | None = None) -> Setup:
    del seed  # the Azure split is chronological and deterministic
    frame = feature_frame(cfg, data_dir)

    def factory(models: tuple[str, ...], name: str):
        rows = frame[frame["model"].isin(models)]
        if cfg.max_machines > 0:
            keep = sorted(rows["machineID"].unique())[: cfg.max_machines * len(models)]
            rows = rows[rows["machineID"].isin(keep)]
        return build_client(rows, name, cfg.train_end, cfg.val_end, cfg.horizon_hours)

    clients = [factory((m,), m) for m in cfg.train_models]
    held_out = factory((cfg.held_out,), cfg.held_out)
    pooled = factory(tuple(cfg.train_models), "centralized")
    info = {
        "dataset": "azure",
        "n_clients": len(clients),
        "held_out": cfg.held_out,
        "features": FEATURES,
        "components": COMPONENTS,
        "horizon_hours": cfg.horizon_hours,
        "clients": {
            c.name: {k: v for k, v in c.meta.items() if not k.startswith("feature_")}
            for c in [*clients, held_out]
        },
    }
    task = FailureTask(n_outputs=len(COMPONENTS), hidden=cfg.hidden, dropout=cfg.dropout)
    return Setup(task, clients, held_out, pooled, info)
