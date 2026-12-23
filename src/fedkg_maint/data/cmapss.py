"""NASA C-MAPSS loading and strictly factory-local preprocessing.

Privacy contract: every statistic computed here (normalisation means/stds,
validation splits, sensor votes) is computed from one factory's own rows and
stays inside that factory. Only the *shared schema* below (column layout,
operating-condition registry, sensor names) is common knowledge.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .base import ClientData, Split

SETTING_COLUMNS = ["setting1", "setting2", "setting3"]
SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS]

# Sensor semantics from Saxena et al. (2008), Table 2. Part of the shared ontology.
SENSOR_INFO: dict[str, tuple[str, str]] = {
    "s1": ("T2", "total temperature at fan inlet"),
    "s2": ("T24", "total temperature at LPC outlet"),
    "s3": ("T30", "total temperature at HPC outlet"),
    "s4": ("T50", "total temperature at LPT outlet"),
    "s5": ("P2", "pressure at fan inlet"),
    "s6": ("P15", "total pressure in bypass duct"),
    "s7": ("P30", "total pressure at HPC outlet"),
    "s8": ("Nf", "physical fan speed"),
    "s9": ("Nc", "physical core speed"),
    "s10": ("epr", "engine pressure ratio"),
    "s11": ("Ps30", "static pressure at HPC outlet"),
    "s12": ("phi", "ratio of fuel flow to Ps30"),
    "s13": ("NRf", "corrected fan speed"),
    "s14": ("NRc", "corrected core speed"),
    "s15": ("BPR", "bypass ratio"),
    "s16": ("farB", "burner fuel-air ratio"),
    "s17": ("htBleed", "bleed enthalpy"),
    "s18": ("Nf_dmd", "demanded fan speed"),
    "s19": ("PCNfR_dmd", "demanded corrected fan speed"),
    "s20": ("W31", "HPT coolant bleed"),
    "s21": ("W32", "LPT coolant bleed"),
}

# The six flight regimes of C-MAPSS (altitude [kft], Mach, throttle resolver angle).
# These are public properties of the simulator, so every factory can identify its
# operating condition without sharing data. FD001/FD003 run only at condition 0.
OPERATING_CONDITIONS = np.array(
    [
        [0.0, 0.00, 100.0],
        [10.0, 0.25, 100.0],
        [20.0, 0.70, 100.0],
        [25.0, 0.62, 60.0],
        [35.0, 0.84, 100.0],
        [42.0, 0.84, 100.0],
    ]
)
_SETTING_SCALE = OPERATING_CONDITIONS.max(axis=0)

FAULT_MODES: dict[str, tuple[str, ...]] = {
    "FD001": ("HPC degradation",),
    "FD002": ("HPC degradation",),
    "FD003": ("HPC degradation", "Fan degradation"),
    "FD004": ("HPC degradation", "Fan degradation"),
}


@dataclass
class RawFleet:
    """Un-normalised data owned by one factory (one or more C-MAPSS sources).

    ``test_rul`` maps a test unit to its true RUL at the last observed cycle.
    Unit ids are globally unique (source index * 10_000 + unit) so fleets can be
    re-partitioned without collisions.
    """

    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    test_rul: pd.Series
    sources: tuple[str, ...]

    @property
    def fault_modes(self) -> tuple[str, ...]:
        modes = {mode for source in self.sources for mode in FAULT_MODES[source]}
        return tuple(sorted(modes))


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, engine="c")
    return frame.astype({"unit": np.int64, "cycle": np.int64})


def load_fleet(data_dir: str | Path, source: str, max_engines: int = 0) -> RawFleet:
    """Read train/test/RUL files of one C-MAPSS sub-dataset (e.g. ``FD001``)."""
    root = Path(data_dir)
    train = _read(root / f"train_{source}.txt")
    test = _read(root / f"test_{source}.txt")
    rul = np.loadtxt(root / f"RUL_{source}.txt", dtype=np.float64, ndmin=1)
    test_rul = pd.Series(rul, index=np.arange(1, len(rul) + 1), name="rul")
    if max_engines > 0:
        train = train[train["unit"] <= max_engines]
        test = test[test["unit"] <= max_engines]
        test_rul = test_rul.loc[:max_engines]
    offset = int(source[-3:]) * 10_000
    train = train.assign(unit=train["unit"] + offset, source=source)
    test = test.assign(unit=test["unit"] + offset, source=source)
    test_rul.index = test_rul.index + offset
    return RawFleet(source, train, test, test_rul, (source,))


def assign_conditions(frame: pd.DataFrame) -> np.ndarray:
    """Map each row to the nearest of the six public operating regimes."""
    settings = frame[SETTING_COLUMNS].to_numpy() / _SETTING_SCALE
    centres = OPERATING_CONDITIONS / _SETTING_SCALE
    distances = ((settings[:, None, :] - centres[None, :, :]) ** 2).sum(axis=-1)
    return distances.argmin(axis=1)


def train_rul(frame: pd.DataFrame, max_rul: float) -> np.ndarray:
    """Piecewise-linear RUL target: cycles to failure, capped at ``max_rul``."""
    last = frame.groupby("unit")["cycle"].transform("max")
    return np.minimum(last - frame["cycle"], max_rul).to_numpy(dtype=np.float64)


@dataclass
class ConditionScaler:
    """Per-operating-condition z-normalisation fitted inside one factory.

    With ``per_condition=False`` a single mean/std is used (ablation). A
    condition never seen while fitting falls back to the pooled statistics.
    """

    sensors: list[str]
    per_condition: bool
    pooled: tuple[np.ndarray, np.ndarray]
    by_condition: dict[int, tuple[np.ndarray, np.ndarray]]

    @staticmethod
    def _stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        std = values.std(axis=0)
        return values.mean(axis=0), np.where(std < 1e-8, 1.0, std)

    @classmethod
    def fit(cls, frame: pd.DataFrame, sensors: list[str], per_condition: bool) -> ConditionScaler:
        values = frame[sensors].to_numpy(dtype=np.float64)
        by_condition: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        if per_condition:
            conditions = assign_conditions(frame)
            for condition in np.unique(conditions):
                by_condition[int(condition)] = cls._stats(values[conditions == condition])
        return cls(sensors, per_condition, cls._stats(values), by_condition)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = frame[self.sensors].to_numpy(dtype=np.float64)
        out = np.empty_like(values)
        if not self.per_condition:
            mean, std = self.pooled
            return ((values - mean) / std).astype(np.float32)
        conditions = assign_conditions(frame)
        for condition in np.unique(conditions):
            mask = conditions == condition
            mean, std = self.by_condition.get(int(condition), self.pooled)
            out[mask] = (values[mask] - mean) / std
        return out.astype(np.float32)


def make_windows(
    features: np.ndarray,
    units: np.ndarray,
    targets: np.ndarray,
    window: int,
    last_only: bool,
) -> Split:
    """Slide a ``window``-cycle window over each engine (rows sorted by unit, cycle).

    Engines shorter than the window are front-padded by repeating their first
    cycle, so every test engine gets a prediction. Each window is labelled with
    the target at its last cycle.
    """
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    gs: list[np.ndarray] = []
    boundaries = np.flatnonzero(np.diff(units)) + 1
    for rows in np.split(np.arange(len(units)), boundaries):
        engine = features[rows]
        target = targets[rows]
        if len(engine) < window:
            pad = window - len(engine)
            engine = np.concatenate([np.repeat(engine[:1], pad, axis=0), engine])
            target = np.concatenate([np.repeat(target[:1], pad), target])
        if last_only:
            xs.append(engine[None, -window:])
            ys.append(target[-1:])
        else:
            view = np.lib.stride_tricks.sliding_window_view(engine, window, axis=0)
            xs.append(view.transpose(0, 2, 1))
            ys.append(target[window - 1 :])
        gs.append(np.full(len(ys[-1]), units[rows[0]]))
    return Split(
        np.concatenate(xs).astype(np.float32),
        np.concatenate(ys).astype(np.float32),
        np.concatenate(gs),
    )


def build_client(
    fleet: RawFleet,
    sensors: list[str],
    window: int,
    max_rul: float,
    val_fraction: float,
    condition_norm: bool,
    rng: np.random.Generator,
    val_units: np.ndarray | None = None,
) -> ClientData:
    """Turn one factory's raw fleet into train/val/test windows, all locally.

    * validation = a random ``val_fraction`` of the factory's training engines
      (or exactly ``val_units`` when given, so a pooled baseline can reuse the
      clients' validation engines);
    * the scaler is fitted on the remaining training engines only (no labels used);
    * test = the official test trajectories, last window per engine, labelled with
      the official RUL (capped at ``max_rul``, like the training target).
    """
    train = fleet.train.sort_values(["unit", "cycle"], kind="stable")
    test = fleet.test.sort_values(["unit", "cycle"], kind="stable")
    units = train["unit"].unique()
    if val_units is None:
        n_val = round(len(units) * val_fraction)
        val_units = rng.choice(units, size=n_val, replace=False) if n_val else np.array([], int)
    is_val = train["unit"].isin(val_units).to_numpy()
    n_val = int(train.loc[is_val, "unit"].nunique())

    scaler = ConditionScaler.fit(train[~is_val], sensors, condition_norm)
    train_targets = train_rul(train, max_rul)
    train_features = scaler.transform(train)
    unit_ids = train["unit"].to_numpy()

    def windows(mask: np.ndarray) -> Split:
        return make_windows(
            train_features[mask], unit_ids[mask], train_targets[mask], window, last_only=False
        )

    test_last = test.groupby("unit")["cycle"].transform("max")
    test_targets = (test["unit"].map(fleet.test_rul) + test_last - test["cycle"]).to_numpy()
    test_split = make_windows(
        scaler.transform(test),
        test["unit"].to_numpy(),
        np.minimum(test_targets, max_rul),
        window,
        last_only=True,
    )
    empty = Split(
        np.empty((0, window, len(sensors)), np.float32), np.empty(0, np.float32), np.empty(0, int)
    )
    conditions = sorted({int(c) for c in np.unique(assign_conditions(train))})
    return ClientData(
        name=fleet.name,
        train=windows(~is_val),
        val=windows(is_val) if n_val else empty,
        test=test_split,
        meta={
            "sources": list(fleet.sources),
            "fault_modes": list(fleet.fault_modes),
            "operating_conditions": conditions,
            "train_engines": int(len(units) - n_val),
            "val_engines": int(n_val),
            "test_engines": int(test["unit"].nunique()),
            "val_units": np.asarray(val_units).tolist(),
        },
    )


def pool_fleets(fleets: list[RawFleet], name: str = "centralized") -> RawFleet:
    """Concatenate factories' raw data, as a central server would hold it."""
    return RawFleet(
        name=name,
        train=pd.concat([f.train for f in fleets]),
        test=pd.concat([f.test for f in fleets]),
        test_rul=pd.concat([f.test_rul for f in fleets]),
        sources=tuple(sorted({s for f in fleets for s in f.sources})),
    )
