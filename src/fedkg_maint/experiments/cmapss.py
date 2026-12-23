"""C-MAPSS experiment setup: factories, held-out site and pooled reference."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import CMAPSSConfig
from ..data.cmapss import SENSOR_INFO, RawFleet, build_client, load_fleet, pool_fleets
from ..data.features import aggregate_votes, local_sensor_vote
from ..data.partition import dirichlet_fleets, heterogeneity_index, split_fleets
from ..tasks import RULTask
from ..utils import data_root
from .common import Setup


def client_fleets(
    fleets: list[RawFleet], cfg: CMAPSSConfig, rng: np.random.Generator
) -> list[RawFleet]:
    if cfg.partition == "natural":
        return list(fleets)
    if cfg.partition == "split":
        if cfg.n_clients % len(fleets):
            raise ValueError("partition='split' needs n_clients to be a multiple of the sources")
        return split_fleets(fleets, cfg.n_clients // len(fleets), rng)
    if cfg.partition == "dirichlet":
        return dirichlet_fleets(fleets, cfg.n_clients, cfg.alpha, rng)
    raise ValueError(f"Unknown partition {cfg.partition!r}")


def prepare(cfg: CMAPSSConfig, seed: int, data_dir: Path | None = None) -> Setup:
    root = (data_dir or data_root()) / "CMAPSSData"
    rng = np.random.default_rng(seed)
    sources = [load_fleet(root, s, cfg.max_engines) for s in cfg.train_sources]
    fleets = client_fleets(sources, cfg, rng)

    # Brief step 2: drop uninformative sensors via a privacy-preserving vote.
    votes = [local_sensor_vote(f.train, cfg.max_rul) for f in fleets]
    sensors = aggregate_votes(votes)

    def build(fleet: RawFleet, val_fraction: float, val_units=None):
        return build_client(
            fleet,
            sensors,
            cfg.window,
            cfg.max_rul,
            val_fraction,
            cfg.condition_norm,
            rng,
            val_units,
        )

    clients = [build(f, cfg.val_fraction) for f in fleets]
    # The new site calibrates its scaler on its own unlabelled history, nothing else.
    held_out = build(load_fleet(root, cfg.held_out, cfg.max_engines), 0.0)
    val_units = np.concatenate([np.asarray(c.meta["val_units"], dtype=np.int64) for c in clients])
    pooled = build(pool_fleets(fleets), cfg.val_fraction, val_units)

    info = {
        "dataset": "cmapss",
        "partition": cfg.partition,
        "n_clients": len(clients),
        "alpha": cfg.alpha if cfg.partition == "dirichlet" else None,
        "heterogeneity_js": heterogeneity_index(fleets, list(cfg.train_sources)),
        "sensors": [f"{s}:{SENSOR_INFO[s][0]}" for s in sensors],
        "sensor_votes": {
            f.name: [s for s, v in vote.items() if v] for f, vote in zip(fleets, votes, strict=True)
        },
        "condition_norm": cfg.condition_norm,
        "held_out": cfg.held_out,
        "clients": {
            c.name: {k: v for k, v in c.meta.items() if k != "val_units"}
            | {"train_windows": len(c.train), "val_windows": len(c.val)}
            for c in clients
        },
    }
    task = RULTask(max_rul=cfg.max_rul, hidden=cfg.hidden, layers=cfg.layers, dropout=cfg.dropout)
    return Setup(task, clients, held_out, pooled, info)
