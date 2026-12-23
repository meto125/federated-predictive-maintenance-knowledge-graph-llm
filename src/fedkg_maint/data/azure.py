"""Microsoft Azure Predictive Maintenance: feature engineering and factory split.

Each machine *model* (model1..model4) is treated as a separate factory. The
task is multi-label: will component k (comp1..comp4) fail within the next
``horizon_hours``? Features are computed per machine from its own history:

* telemetry (volt, rotate, pressure, vibration): rolling mean/std over 3 h and 24 h;
* error counts per error code over the last 24 h;
* days since the last replacement of each component (maintenance log);
* machine age.

Splits are chronological (train < val < test) with a ``horizon`` gap so no
label looks across a split boundary. Normalisation is fitted per factory on
its own training period only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import ClientData, Split

TELEMETRY = ["volt", "rotate", "pressure", "vibration"]
ERRORS = [f"error{i}" for i in range(1, 6)]
COMPONENTS = [f"comp{i}" for i in range(1, 5)]
WINDOWS = (3, 24)

FEATURES: list[str] = (
    [f"{s}_{stat}_{w}h" for w in WINDOWS for s in TELEMETRY for stat in ("mean", "std")]
    + [f"{e}_count_24h" for e in ERRORS]
    + [f"{c}_days_since_replacement" for c in COMPONENTS]
    + ["age"]
)

_DIR = "Microsoft Azure Predictive Maintenance"


def load_tables(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(data_dir) / _DIR
    tables = {
        name: pd.read_csv(root / f"PdM_{name}.csv")
        for name in ("telemetry", "errors", "maint", "failures", "machines")
    }
    for name, table in tables.items():
        if "datetime" in table:
            tables[name] = table.assign(datetime=pd.to_datetime(table["datetime"]))
    return tables


def _event_asof(rows: pd.DataFrame, events: pd.DataFrame, direction: str) -> pd.Series:
    """For each row, the time of the previous (``backward``, inclusive) or next
    (``forward``, strictly later) event of the same machine; aligned to ``rows``."""
    left = rows[["datetime", "machineID"]].sort_values("datetime").reset_index()
    right = events[["datetime", "machineID"]].sort_values("datetime")
    merged = pd.merge_asof(
        left,
        right.assign(event=right["datetime"]),
        on="datetime",
        by="machineID",
        direction=direction,
        allow_exact_matches=direction == "backward",
    )
    return merged.set_index("index")["event"]


def build_features(
    tables: dict[str, pd.DataFrame], horizon_hours: int, sample_every_hours: int
) -> pd.DataFrame:
    """One row per (machine, sampled hour) with ``FEATURES`` and one label per component."""
    tel = tables["telemetry"].sort_values(["machineID", "datetime"]).reset_index(drop=True)
    grouped = tel.groupby("machineID", sort=False)
    out = tel[["datetime", "machineID"]].copy()
    for window in WINDOWS:
        rolling = grouped[TELEMETRY].rolling(window, min_periods=window)
        means = rolling.mean().reset_index(level=0, drop=True)
        stds = rolling.std().reset_index(level=0, drop=True)
        for sensor in TELEMETRY:
            out[f"{sensor}_mean_{window}h"] = means[sensor]
            out[f"{sensor}_std_{window}h"] = stds[sensor]

    errors = tables["errors"]
    counts = (
        pd.crosstab([errors["machineID"], errors["datetime"]], errors["errorID"])
        .reindex(columns=ERRORS, fill_value=0)
        .reset_index()
    )
    hourly = tel[["machineID", "datetime"]].merge(counts, on=["machineID", "datetime"], how="left")
    hourly[ERRORS] = hourly[ERRORS].fillna(0)
    rolled = hourly.groupby("machineID", sort=False)[ERRORS].rolling(24, min_periods=1).sum()
    rolled = rolled.reset_index(level=0, drop=True)
    for error in ERRORS:
        out[f"{error}_count_24h"] = rolled[error].to_numpy()

    maint, failures = tables["maint"], tables["failures"]
    origin = maint["datetime"].min()
    for comp in COMPONENTS:
        last = _event_asof(out, maint[maint["comp"] == comp], "backward").fillna(origin)
        out[f"{comp}_days_since_replacement"] = (out["datetime"] - last).dt.total_seconds() / 86400
        upcoming = _event_asof(out, failures[failures["failure"] == comp], "forward")
        hours = (upcoming - out["datetime"]).dt.total_seconds() / 3600
        out[f"label_{comp}"] = (hours <= horizon_hours).astype(np.float32)

    machines = tables["machines"].set_index("machineID")
    out["age"] = out["machineID"].map(machines["age"]).astype(np.float64)
    out["model"] = out["machineID"].map(machines["model"])

    position = out.groupby("machineID", sort=False).cumcount()
    keep = (position >= 24) & (position % sample_every_hours == 0)
    return out[keep].reset_index(drop=True)


def _split_masks(frame: pd.DataFrame, train_end: str, val_end: str, horizon_hours: int):
    gap = pd.Timedelta(hours=horizon_hours)
    t = frame["datetime"]
    train_end_ts, val_end_ts = pd.Timestamp(train_end), pd.Timestamp(val_end)
    last = t.max() - gap  # labels of the final horizon are unknown
    return (
        (t < train_end_ts - gap).to_numpy(),
        ((t >= train_end_ts) & (t < val_end_ts - gap)).to_numpy(),
        ((t >= val_end_ts) & (t <= last)).to_numpy(),
    )


def build_client(
    frame: pd.DataFrame, name: str, train_end: str, val_end: str, horizon_hours: int
) -> ClientData:
    """Normalise with statistics of this factory's own training period."""
    train_mask, val_mask, test_mask = _split_masks(frame, train_end, val_end, horizon_hours)
    values = frame[FEATURES].to_numpy(dtype=np.float64)
    mean = values[train_mask].mean(axis=0)
    std = values[train_mask].std(axis=0)
    std[std < 1e-8] = 1.0
    x = ((values - mean) / std).astype(np.float32)
    y = frame[[f"label_{c}" for c in COMPONENTS]].to_numpy(dtype=np.float32)
    groups = frame["machineID"].to_numpy()

    def split(mask: np.ndarray) -> Split:
        return Split(x[mask], y[mask], groups[mask])

    return ClientData(
        name=name,
        train=split(train_mask),
        val=split(val_mask),
        test=split(test_mask),
        meta={
            "machines": int(frame["machineID"].nunique()),
            "samples": {
                "train": int(train_mask.sum()),
                "val": int(val_mask.sum()),
                "test": int(test_mask.sum()),
            },
            "positive_rate_train": float(y[train_mask].max(axis=1).mean()),
            "failure_windows_by_component": {
                c: int(y[train_mask, k].sum()) for k, c in enumerate(COMPONENTS)
            },
            # Local scaler, kept so this factory's explainer can quote raw values.
            "feature_mean": mean.tolist(),
            "feature_std": std.tolist(),
        },
    )
