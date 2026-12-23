"""General domain knowledge shared by all factories (brief step 3, "optionally enrich").

Only facts with a stated source are included:

* C-MAPSS sensor semantics and fault modes: Saxena et al., "Damage Propagation
  Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008 (Table 2)
  and the dataset readme. Sensor-to-module links follow directly from where
  each quantity is measured (e.g. T30 = HPC outlet temperature).
* Turbofan maintenance actions: generic MRO practice for compressor / fan
  deterioration (inspection, washing, module overhaul). These are deliberately
  high level; the KG does not claim engine-type-specific procedures.
* Azure: the only actions in the data are component replacements (PdM_maint).
"""

from __future__ import annotations

from ..data.azure import COMPONENTS, TELEMETRY
from ..data.cmapss import OPERATING_CONDITIONS, SENSOR_INFO
from .schema import KnowledgeGraph, entity_id

SAXENA = "Saxena et al. (2008), C-MAPSS Table 2 / readme"
MRO = "domain knowledge: generic turbofan MRO practice"

TURBOFAN = "Turbofan (C-MAPSS)"
TURBOFAN_MODULES = {
    "Fan": "fan",
    "LPC": "low-pressure compressor",
    "HPC": "high-pressure compressor",
    "Combustor": "combustor / burner",
    "HPT": "high-pressure turbine",
    "LPT": "low-pressure turbine",
}
# Sensor -> monitored module(s), from the measurement location in Saxena Table 2.
SENSOR_MODULES: dict[str, tuple[str, ...]] = {
    "s2": ("LPC",),
    "s3": ("HPC",),
    "s4": ("LPT",),
    "s7": ("HPC",),
    "s8": ("Fan",),
    "s9": ("HPC", "HPT"),
    "s11": ("HPC",),
    "s12": ("Combustor",),
    "s13": ("Fan",),
    "s14": ("HPC", "HPT"),
    "s15": ("Fan",),
    "s17": ("HPC",),
    "s20": ("HPT",),
    "s21": ("LPT",),
}
TURBOFAN_FAILURES = {
    "HPC degradation": (
        "HPC",
        [
            "HPC borescope inspection",
            "On-wing compressor water wash",
            "HPC module overhaul at shop visit",
        ],
    ),
    "Fan degradation": ("Fan", ["Fan blade inspection", "Fan blade repair or replacement"]),
}


def cmapss_domain_graph() -> KnowledgeGraph:
    kg = KnowledgeGraph("cmapss-domain")
    model = kg.add_entity("MachineModel", TURBOFAN)
    for key, description in TURBOFAN_MODULES.items():
        kg.add_fact(
            model, "HAS_COMPONENT", kg.add_entity("Component", key, description=description), SAXENA
        )
    for index, (alt, mach, tra) in enumerate(OPERATING_CONDITIONS):
        condition = kg.add_entity(
            "OperatingCondition",
            f"condition{index}",
            f"condition {index} (alt {alt:g} kft, Mach {mach:g}, TRA {tra:g})",
        )
        kg.add_fact(model, "OPERATES_IN", condition, SAXENA)
    for sensor, modules in SENSOR_MODULES.items():
        name, description = SENSOR_INFO[sensor]
        node = kg.add_entity("Sensor", name, name, description=description, column=sensor)
        kg.add_fact(model, "HAS_SENSOR", node, SAXENA)
        for module in modules:
            kg.add_fact(node, "MONITORS", entity_id("Component", module), SAXENA)
    for failure, (module, actions) in TURBOFAN_FAILURES.items():
        mode = kg.add_entity("FailureMode", failure)
        kg.add_fact(mode, "AFFECTS", entity_id("Component", module), SAXENA)
        for action in actions:
            node = kg.add_entity("MaintenanceAction", action)
            kg.add_fact(mode, "MITIGATED_BY", node, MRO)
            kg.add_fact(node, "TARGETS", entity_id("Component", module), MRO)
    return kg


def azure_domain_graph() -> KnowledgeGraph:
    """Schema-level facts common to every Azure factory (no statistics)."""
    kg = KnowledgeGraph("azure-domain")
    for comp in COMPONENTS:
        component = kg.add_entity("Component", comp)
        mode = kg.add_entity("FailureMode", f"{comp} failure")
        action = kg.add_entity("MaintenanceAction", f"Replace {comp}")
        kg.add_fact(mode, "AFFECTS", component, "dataset schema (PdM_failures)")
        kg.add_fact(action, "TARGETS", component, "dataset schema (PdM_maint)")
    for sensor in TELEMETRY:
        kg.add_entity("Sensor", sensor, description=f"hourly {sensor} telemetry")
    return kg
