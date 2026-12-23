"""Shared maintenance ontology and a validated, provenance-carrying graph store.

All factories agree on this schema (entity types, relation signatures). Each
factory instantiates it with facts mined from its *own* records; every fact
carries a ``source`` so an explanation can cite where a claim comes from.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

ENTITY_TYPES = frozenset(
    {
        "Machine",
        "MachineModel",
        "Component",
        "Sensor",
        "ErrorCode",
        "FailureMode",
        "MaintenanceAction",
        "OperatingCondition",
    }
)

# relation -> (allowed subject types, allowed object types)
RELATIONS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "INSTANCE_OF": (frozenset({"Machine"}), frozenset({"MachineModel"})),
    "HAS_COMPONENT": (frozenset({"MachineModel"}), frozenset({"Component"})),
    "HAS_SENSOR": (frozenset({"MachineModel"}), frozenset({"Sensor"})),
    "OPERATES_IN": (frozenset({"MachineModel"}), frozenset({"OperatingCondition"})),
    "MONITORS": (frozenset({"Sensor"}), frozenset({"Component"})),
    "AFFECTS": (frozenset({"FailureMode"}), frozenset({"Component"})),
    "HAS_SYMPTOM": (frozenset({"FailureMode"}), frozenset({"Sensor"})),
    "PRECEDES": (frozenset({"ErrorCode"}), frozenset({"FailureMode"})),
    "MITIGATED_BY": (frozenset({"FailureMode"}), frozenset({"MaintenanceAction"})),
    "TARGETS": (frozenset({"MaintenanceAction"}), frozenset({"Component"})),
    "EXPERIENCED": (frozenset({"Machine", "MachineModel"}), frozenset({"FailureMode"})),
}


class SchemaError(ValueError):
    pass


def entity_id(entity_type: str, key: str) -> str:
    return f"{entity_type}:{key}"


@dataclass(frozen=True)
class Fact:
    subject: str
    relation: str
    object: str
    source: str
    attributes: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subject, self.relation, self.object)


class KnowledgeGraph:
    """A typed multigraph over the shared ontology (networkx underneath)."""

    def __init__(self, name: str):
        self.name = name
        self.graph = nx.MultiDiGraph(name=name)

    # ------------------------------------------------------------------ writes
    def add_entity(self, entity_type: str, key: str, label: str | None = None, **attrs: Any) -> str:
        if entity_type not in ENTITY_TYPES:
            raise SchemaError(f"Unknown entity type {entity_type!r}")
        node = entity_id(entity_type, key)
        if node not in self.graph:
            self.graph.add_node(node, type=entity_type, label=label or key, **attrs)
        return node

    def add_fact(
        self, subject: str, relation: str, obj: str, source: str, **attributes: Any
    ) -> Fact:
        if relation not in RELATIONS:
            raise SchemaError(f"Unknown relation {relation!r}")
        for node in (subject, obj):
            if node not in self.graph:
                raise SchemaError(f"Entity {node!r} must be added before it is used in a fact")
        domain, range_ = RELATIONS[relation]
        if self.type_of(subject) not in domain or self.type_of(obj) not in range_:
            raise SchemaError(
                f"{relation} expects {sorted(domain)} -> {sorted(range_)}, "
                f"got {self.type_of(subject)} -> {self.type_of(obj)}"
            )
        self.graph.add_edge(
            subject, obj, key=relation, relation=relation, source=source, **attributes
        )
        return Fact(subject, relation, obj, source, attributes)

    def merge(self, other: KnowledgeGraph) -> KnowledgeGraph:
        merged = KnowledgeGraph(f"{self.name}+{other.name}")
        merged.graph = nx.compose(self.graph, other.graph)
        return merged

    # ------------------------------------------------------------------- reads
    def type_of(self, node: str) -> str:
        return self.graph.nodes[node]["type"]

    def label(self, node: str) -> str:
        return self.graph.nodes[node]["label"]

    def facts(
        self, subject: str | None = None, relation: str | None = None, obj: str | None = None
    ) -> list[Fact]:
        if subject is not None and subject not in self.graph:
            return []
        if obj is not None and obj not in self.graph:
            return []
        if subject is not None:
            edges = self.graph.out_edges(subject, data=True)
        elif obj is not None:
            edges = self.graph.in_edges(obj, data=True)
        else:
            edges = self.graph.edges(data=True)
        out = []
        for s, o, data in edges:
            if (relation is None or data["relation"] == relation) and (obj is None or o == obj):
                attrs = {k: v for k, v in data.items() if k not in ("relation", "source")}
                out.append(Fact(s, data["relation"], o, data["source"], attrs))
        return out

    def entities(self, entity_type: str | None = None) -> list[str]:
        return [
            n
            for n, d in self.graph.nodes(data=True)
            if entity_type is None or d["type"] == entity_type
        ]

    def stats(self) -> dict[str, Any]:
        relations: dict[str, int] = {}
        for _, _, data in self.graph.edges(data=True):
            relations[data["relation"]] = relations.get(data["relation"], 0) + 1
        types: dict[str, int] = {}
        for _, data in self.graph.nodes(data=True):
            types[data["type"]] = types.get(data["type"], 0) + 1
        return {
            "entities": types,
            "facts": relations,
            "n_entities": len(self.graph),
            "n_facts": self.graph.number_of_edges(),
        }

    # ---------------------------------------------------------------- export
    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "entities": [{"id": n, **d} for n, d in self.graph.nodes(data=True)],
            "facts": [{"subject": s, "object": o, **d} for s, o, d in self.graph.edges(data=True)],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1, default=float) + "\n")


# --------------------------------------------------------------------------- text


def render_fact(kg: KnowledgeGraph, fact: Fact) -> str:
    """One-sentence natural-language rendering used in prompts and reports."""
    s, o, a = kg.label(fact.subject), kg.label(fact.object), fact.attributes
    match fact.relation:
        case "MONITORS":
            return f"Sensor {s} ({kg.graph.nodes[fact.subject].get('description', '')}) monitors the {o}."
        case "AFFECTS":
            return f"{s} affects the {o}."
        case "HAS_SYMPTOM":
            return (
                f"{s} shows as {o} {a['direction']} before failure "
                f"(strength {a['strength']:.2f}, {a['evidence']})."
            )
        case "PRECEDES":
            return (
                f"{s} appeared in the 24 h before {a['confidence']:.0%} of {o} events "
                f"({a['support']} cases, lift {a['lift']:.1f})."
            )
        case "MITIGATED_BY":
            return f"{s} is addressed by: {o}."
        case "TARGETS":
            return f"Action '{s}' acts on the {o}."
        case "EXPERIENCED":
            return f"{s} experienced {o} {a['count']} time(s) {a.get('period', '')}".rstrip() + "."
        case "INSTANCE_OF":
            return f"{s} is a {o}."
        case "HAS_COMPONENT":
            return f"{s} has component {o}."
        case "HAS_SENSOR":
            return f"{s} is instrumented with sensor {o}."
        case "OPERATES_IN":
            return f"{s} operates in {o}."
    return f"{s} {fact.relation} {o}."
