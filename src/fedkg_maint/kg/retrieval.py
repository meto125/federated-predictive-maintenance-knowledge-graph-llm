"""Retrieve the KG facts relevant to one prediction and give them stable IDs.

Seeds are the predicted failure mode(s) and the entities behind the model's
most influential inputs. Retrieval expands one hop along the relations an
engineer needs: what fails, how it shows, what precedes it and what fixes it.
Facts are grouped by relation priority; inside a group they keep retrieval
order, which is relevance order (e.g. symptoms matching the model's evidence
first). Output order is deterministic so fact IDs (F1, F2, ...) are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass

from .schema import Fact, KnowledgeGraph, render_fact

# Lower = kept first when the fact budget is exceeded (actions must never be cut).
_PRIORITY = {
    "AFFECTS": 0,
    "MITIGATED_BY": 1,
    "HAS_SYMPTOM": 2,
    "PRECEDES": 3,
    "MONITORS": 4,
    "EXPERIENCED": 5,
    "TARGETS": 6,
    "INSTANCE_OF": 7,
}


@dataclass(frozen=True)
class RetrievedFact:
    fact_id: str
    fact: Fact
    text: str


def _rank(entity: str, evidence_entities: list[str]) -> int:
    return (
        evidence_entities.index(entity) if entity in evidence_entities else len(evidence_entities)
    )


def retrieve(
    kg: KnowledgeGraph,
    failure_modes: list[str],
    evidence_entities: list[str],
    machine: str | None = None,
    max_facts: int = 16,
) -> list[RetrievedFact]:
    found: dict[tuple[str, str, str], Fact] = {}

    def add(facts: list[Fact]) -> None:
        for fact in facts:
            found.setdefault(fact.key, fact)

    for mode in failure_modes:
        add(kg.facts(subject=mode, relation="AFFECTS"))
        add(kg.facts(subject=mode, relation="MITIGATED_BY"))
        for action in kg.facts(subject=mode, relation="MITIGATED_BY"):
            add(kg.facts(subject=action.object, relation="TARGETS"))
        symptoms = kg.facts(subject=mode, relation="HAS_SYMPTOM")
        # Symptoms in the order of the model's evidence, then the strongest others.
        symptoms.sort(
            key=lambda f: (_rank(f.object, evidence_entities), -f.attributes.get("strength", 0))
        )
        add(symptoms[:4])
        add(kg.facts(relation="PRECEDES", obj=mode))
    for entity in evidence_entities:
        add(kg.facts(subject=entity, relation="MONITORS"))
        add([f for f in kg.facts(subject=entity, relation="PRECEDES") if f.object in failure_modes])
    if machine is not None:
        add(kg.facts(subject=machine, relation="EXPERIENCED"))

    # Stable sort: insertion (relevance) order is kept within a relation.
    ordered = sorted(found.values(), key=lambda f: _PRIORITY.get(f.relation, 9))
    return [
        RetrievedFact(f"F{i}", fact, render_fact(kg, fact))
        for i, fact in enumerate(ordered[:max_facts], start=1)
    ]
