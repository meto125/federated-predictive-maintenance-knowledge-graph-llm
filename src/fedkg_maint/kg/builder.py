"""Per-factory knowledge graphs mined from each factory's own records.

Each builder only sees one factory's data (and, for Azure, only the training
period, so no test information leaks into explanations). Mined statistics
stay in the local graph; only the schema (``schema.py``) and the general
domain facts (``domain.py``) are common to all factories.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.azure import COMPONENTS, ERRORS, TELEMETRY
from ..data.cmapss import SENSOR_INFO, RawFleet, assign_conditions, train_rul
from .domain import TURBOFAN
from .schema import KnowledgeGraph, entity_id


def _direction(value: float) -> str:
    return "rising" if value > 0 else "falling"


def cmapss_local_graph(
    fleet: RawFleet, sensors: list[str], max_rul: float = 125.0, min_strength: float = 0.3
) -> KnowledgeGraph:
    """Symptoms mined from a factory's run-to-failure history: sensors whose
    condition-normalised reading correlates with remaining life."""
    kg = KnowledgeGraph(f"cmapss-local-{fleet.name}")
    frame = fleet.train
    conditions = assign_conditions(frame)
    target = train_rul(frame, max_rul)
    n_engines = frame["unit"].nunique()
    mixed = len(fleet.fault_modes) > 1
    model = kg.add_entity("MachineModel", TURBOFAN)
    for mode in fleet.fault_modes:
        mode_node = kg.add_entity("FailureMode", mode)
        kg.add_fact(
            model,
            "EXPERIENCED",
            mode_node,
            f"run-to-failure records, factory {fleet.name}",
            count=int(n_engines),
            period="in the factory's run-to-failure history"
            + (" (fleet mixes fault modes)" if mixed else ""),
        )
    for sensor in sensors:
        values = frame[sensor].to_numpy(dtype=np.float64)
        normalised = np.zeros_like(values)
        for condition in np.unique(conditions):
            mask = conditions == condition
            std = values[mask].std()
            normalised[mask] = (values[mask] - values[mask].mean()) / std if std > 1e-12 else 0.0
        corr = float(np.corrcoef(normalised, target)[0, 1]) if normalised.std() > 0 else 0.0
        if abs(corr) < min_strength:
            continue
        name, description = SENSOR_INFO[sensor]
        node = kg.add_entity("Sensor", name, name, description=description, column=sensor)
        for mode in fleet.fault_modes:
            kg.add_fact(
                entity_id("FailureMode", mode),
                "HAS_SYMPTOM",
                node,
                f"local data mining, factory {fleet.name}",
                # RUL falls as failure approaches, so a negative correlation = rising sensor.
                direction=_direction(-corr),
                strength=round(abs(corr), 3),
                evidence=f"corr {corr:+.2f} with RUL over {n_engines} engines in {fleet.name}",
            )
    return kg


def azure_local_graph(
    factory: str,
    tables: dict[str, pd.DataFrame],
    features: pd.DataFrame,
    train_end: str,
    min_lift: float = 2.0,
    min_support: int = 3,
    min_strength: float = 0.25,
) -> KnowledgeGraph:
    """Facts mined from one machine model's training-period records."""
    kg = KnowledgeGraph(f"azure-local-{factory}")
    cutoff = pd.Timestamp(train_end)
    machines_table = tables["machines"]
    machines = machines_table.loc[machines_table["model"] == factory, "machineID"].tolist()

    def local(table: pd.DataFrame) -> pd.DataFrame:
        return table[table["machineID"].isin(machines) & (table["datetime"] < cutoff)]

    failures, errors, maint = (
        local(tables["failures"]),
        local(tables["errors"]),
        local(tables["maint"]),
    )
    source = f"{factory} records before {train_end}"
    model = kg.add_entity("MachineModel", factory)
    for comp in COMPONENTS:
        kg.add_fact(model, "HAS_COMPONENT", kg.add_entity("Component", comp), "dataset schema")
    for sensor in TELEMETRY:
        kg.add_fact(
            model,
            "HAS_SENSOR",
            kg.add_entity("Sensor", sensor, description=f"hourly {sensor} telemetry"),
            "dataset schema",
        )

    for machine in machines:
        node = kg.add_entity("Machine", f"machine{machine}", f"machine {machine}")
        kg.add_fact(node, "INSTANCE_OF", model, "PdM_machines")
        for comp, count in (
            failures[failures["machineID"] == machine]["failure"].value_counts().items()
        ):
            mode = kg.add_entity("FailureMode", f"{comp} failure")
            kg.add_fact(
                node,
                "EXPERIENCED",
                mode,
                f"PdM_failures, {source}",
                count=int(count),
                period=f"before {train_end}",
            )

    # MITIGATED_BY: replacement of the failed component, as logged by technicians.
    for comp in COMPONENTS:
        comp_failures = failures[failures["failure"] == comp]
        if comp_failures.empty:
            continue
        replaced = comp_failures.merge(maint[maint["comp"] == comp], on=["machineID", "datetime"])
        mode = kg.add_entity("FailureMode", f"{comp} failure")
        action = kg.add_entity("MaintenanceAction", f"Replace {comp}")
        kg.add_fact(mode, "AFFECTS", entity_id("Component", comp), "dataset schema")
        kg.add_fact(action, "TARGETS", entity_id("Component", comp), "dataset schema")
        kg.add_fact(
            mode,
            "MITIGATED_BY",
            action,
            f"PdM_maint, {source}",
            share=round(len(replaced) / len(comp_failures), 3),
            n_failures=len(comp_failures),
        )

    # PRECEDES: error codes over-represented in the 24 h before a failure.
    if not errors.empty and not failures.empty:
        days = pd.date_range(errors["datetime"].min().floor("D"), cutoff, freq="D")
        machine_days = len(machines) * len(days)
        for error in ERRORS:
            err = errors[errors["errorID"] == error]
            base_rate = (
                err.assign(day=err["datetime"].dt.floor("D"))
                .drop_duplicates(["machineID", "day"])
                .shape[0]
                / machine_days
            )
            for comp in COMPONENTS:
                comp_failures = failures[failures["failure"] == comp]
                if comp_failures.empty or base_rate == 0:
                    continue
                joined = comp_failures.merge(err, on="machineID", suffixes=("", "_err"))
                lag = joined["datetime"] - joined["datetime_err"]
                hit = joined[(lag >= pd.Timedelta(0)) & (lag <= pd.Timedelta(hours=24))]
                support = hit.drop_duplicates(["machineID", "datetime"]).shape[0]
                confidence = support / len(comp_failures)
                lift = confidence / base_rate
                if support >= min_support and lift >= min_lift:
                    kg.add_fact(
                        kg.add_entity("ErrorCode", error),
                        "PRECEDES",
                        entity_id("FailureMode", f"{comp} failure"),
                        f"PdM_errors x PdM_failures, {source}",
                        support=int(support),
                        confidence=round(confidence, 3),
                        lift=round(lift, 2),
                    )

    # HAS_SYMPTOM: telemetry shifted in the 24 h before failures vs. normal operation.
    rows = features[features["machineID"].isin(machines) & (features["datetime"] < cutoff)]
    for comp in COMPONENTS:
        positive = rows[f"label_{comp}"] == 1
        if positive.sum() < 5:
            continue
        for sensor in TELEMETRY:
            column = rows[f"{sensor}_mean_24h"]
            effect = float((column[positive].mean() - column.mean()) / column.std())
            if abs(effect) >= min_strength:
                kg.add_fact(
                    entity_id("FailureMode", f"{comp} failure"),
                    "HAS_SYMPTOM",
                    entity_id("Sensor", sensor),
                    f"telemetry mining, {source}",
                    direction=_direction(effect),
                    strength=round(abs(effect), 3),
                    evidence=f"24 h mean {effect:+.2f} std vs normal, {int(positive.sum())} pre-failure samples",
                )
    return kg
