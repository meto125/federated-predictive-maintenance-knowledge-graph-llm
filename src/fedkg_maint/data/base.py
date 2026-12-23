"""Dataset containers shared by the C-MAPSS and Azure pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Split:
    """Model-ready arrays for one split of one factory.

    ``groups`` identifies the physical asset (engine / machine) each sample
    belongs to; it is used for per-asset metrics and membership inference.
    """

    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray

    def __len__(self) -> int:
        return len(self.x)

    @staticmethod
    def concat(splits: list[Split]) -> Split:
        return Split(
            np.concatenate([s.x for s in splits]),
            np.concatenate([s.y for s in splits]),
            np.concatenate([s.groups for s in splits]),
        )


@dataclass
class ClientData:
    """Everything one simulated factory holds locally. Never leaves the client."""

    name: str
    train: Split
    val: Split
    test: Split
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        return int(self.train.x.shape[-1])
