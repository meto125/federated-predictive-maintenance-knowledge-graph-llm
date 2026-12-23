"""Federated sensor selection by majority vote.

Brief step 2 asks to remove constant / uninformative sensors, but feature
selection must yield one common input layout for aggregation. Each factory
evaluates every sensor on its own data and shares a single bit per sensor
("informative or not"). The server keeps sensors a quorum of factories voted
for. Only these bits leave a site, never the data or its statistics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cmapss import SENSOR_COLUMNS, assign_conditions, train_rul


def local_sensor_vote(
    frame: pd.DataFrame,
    max_rul: float,
    min_unique: int = 10,
    min_abs_corr: float = 0.2,
) -> dict[str, bool]:
    """Runs inside one factory. A sensor is informative when it is not
    quantised to a handful of values within an operating condition and its
    condition-normalised reading correlates with the (local) RUL label.
    """
    conditions = assign_conditions(frame)
    target = train_rul(frame, max_rul)
    votes: dict[str, bool] = {}
    for sensor in SENSOR_COLUMNS:
        values = frame[sensor].to_numpy(dtype=np.float64)
        normalised = np.zeros_like(values)
        min_distinct = np.inf
        for condition in np.unique(conditions):
            mask = conditions == condition
            chunk = values[mask]
            min_distinct = min(min_distinct, len(np.unique(chunk)))
            std = chunk.std()
            normalised[mask] = (chunk - chunk.mean()) / std if std > 1e-12 else 0.0
        corr = 0.0
        if normalised.std() > 1e-12:
            corr = float(np.corrcoef(normalised, target)[0, 1])
        votes[sensor] = bool(min_distinct >= min_unique and abs(corr) >= min_abs_corr)
    return votes


def aggregate_votes(votes: list[dict[str, bool]], quorum: float = 0.5) -> list[str]:
    """Server side: keep sensors voted informative by more than ``quorum`` of clients."""
    if not votes:
        raise ValueError("No votes to aggregate")
    selected = [
        sensor
        for sensor in SENSOR_COLUMNS
        if sum(vote[sensor] for vote in votes) > quorum * len(votes)
    ]
    if not selected:
        raise ValueError("Vote selected no sensors")
    return selected
