from __future__ import annotations

import os

# Unit tests run on CPU so results are bit-reproducible (MPS kernels are not).
os.environ.setdefault("FEDKG_DEVICE", "cpu")

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fedkg_maint.data.base import ClientData, Split
from fedkg_maint.data.cmapss import COLUMNS, SENSOR_COLUMNS, RawFleet

DATA_DIR = Path(__file__).parents[1] / "data"


def synthetic_fleet(
    name: str, n_units: int, offset: float, seed: int, setting1: float = 0.0
) -> RawFleet:
    """Run-to-failure engines where s2 drifts up with age and s1 is constant."""
    rng = np.random.default_rng(seed)
    rows = []
    for unit in range(1, n_units + 1):
        life = int(rng.integers(40, 80))
        for cycle in range(1, life + 1):
            sensors = rng.normal(0, 1, len(SENSOR_COLUMNS)) + offset
            sensors[0] = 518.67  # s1: constant
            sensors[1] = offset + cycle / life * 5 + rng.normal(0, 0.1)  # s2: degradation signal
            rows.append([unit, cycle, setting1, 0.0, 100.0, *sensors])
    train = pd.DataFrame(rows, columns=COLUMNS).astype({"unit": np.int64, "cycle": np.int64})
    test = train[train["cycle"] <= 30].copy()
    test_rul = pd.Series(np.full(n_units, 25.0), index=np.arange(1, n_units + 1))
    return RawFleet(
        name, train.assign(source="FD001"), test.assign(source="FD001"), test_rul, ("FD001",)
    )


def regression_client(
    name: str, n: int, seed: int, window: int = 5, features: int = 3
) -> ClientData:
    rng = np.random.default_rng(seed)

    def split(size: int) -> Split:
        x = rng.normal(size=(size, window, features)).astype(np.float32)
        y = (60 + 30 * x[:, -1, 0]).clip(0, 125).astype(np.float32)
        return Split(x, y, np.arange(size) // 4 + 10_000)

    return ClientData(name, split(n), split(n // 4), split(n // 4))


@pytest.fixture
def clients() -> list[ClientData]:
    return [
        regression_client("a", 64, 0),
        regression_client("b", 96, 1),
        regression_client("c", 32, 2),
    ]


def requires_data(path: str):
    return pytest.mark.skipif(
        not (DATA_DIR / path).exists(), reason=f"dataset {path} not downloaded"
    )
