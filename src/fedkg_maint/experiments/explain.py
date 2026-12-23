"""End-to-end explainability study (brief step 6).

For a sample of actionable predictions of the federated model it builds the
model evidence (Integrated Gradients), retrieves facts from the factory's KG,
generates explanations under three conditions (KG-grounded LLM, LLM without
KG, template without LLM), caches the raw answers and scores them.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import ExperimentConfig
from ..data.azure import COMPONENTS, FEATURES, load_tables
from ..data.cmapss import SENSOR_INFO, load_fleet
from ..explain.attribution import integrated_gradients
from ..explain.evaluate import Lexicon, evaluate_explanation, paired_tests, summarise
from ..explain.llm import (
    CONDITIONS,
    Backend,
    ExplanationRequest,
    OllamaBackend,
    TemplateBackend,
    parse_response,
)
from ..federated.client import FederatedClient, State
from ..federated.server import run_federated
from ..kg.builder import azure_local_graph, cmapss_local_graph
from ..kg.domain import TURBOFAN_FAILURES, TURBOFAN_MODULES, azure_domain_graph, cmapss_domain_graph
from ..kg.retrieval import retrieve
from ..kg.schema import KnowledgeGraph, entity_id
from ..utils import data_root, get_logger, results_root, save_json
from . import azure, cmapss
from .common import Setup, federated_threshold
from .runner import FEDPROX_MU

log = get_logger(__name__)
RUL_ACTION_THRESHOLD = 60.0
# The explained model is each dataset's best federated model in the main study
# (on Azure FedAvg collapses under label skew, FedProx does not).
EXPLAINED_STRATEGY = {"cmapss": "fedavg", "azure": "fedprox"}


# ----------------------------------------------------------------------------- model


def global_model(setup: Setup, cfg: ExperimentConfig, dataset: str, seed: int) -> torch.nn.Module:
    """The dataset's federated model from the main study (trained here if missing)."""
    strategy = EXPLAINED_STRATEGY[dataset]
    path = results_root() / "runs" / f"{dataset}_main" / "default" / f"{strategy}_seed{seed}.pt"
    if path.exists():
        state: State = torch.load(path, weights_only=True)
    else:
        log.info("No saved %s model at %s; training one", strategy, path)
        clients = [FederatedClient(c, setup.task) for c in setup.clients]
        mu = FEDPROX_MU if strategy == "fedprox" else 0.0
        state = run_federated(
            clients, replace(cfg.train, strategy=strategy, mu=mu), seed
        ).best_state
    model = setup.task.build_model(setup.clients[0].n_features)
    model.load_state_dict(state)
    model.eval()
    return model


# ------------------------------------------------------------------------- knowledge


def build_graphs(dataset: str, setup: Setup, cfg: ExperimentConfig) -> dict[str, KnowledgeGraph]:
    """Domain graph + each factory's locally mined graph, exported to results/kg/."""
    graphs: dict[str, KnowledgeGraph] = {}
    if dataset == "cmapss":
        domain = cmapss_domain_graph()
        sensors = [s.split(":")[0] for s in setup.info["sensors"]]
        root = data_root() / "CMAPSSData"
        for source in [*cfg.cmapss.train_sources, cfg.cmapss.held_out]:
            local = cmapss_local_graph(load_fleet(root, source), sensors, cfg.cmapss.max_rul)
            graphs[source] = domain.merge(local)
            local.save(results_root() / "kg" / f"cmapss_{source}_local.json")
    else:
        domain = azure_domain_graph()
        tables = load_tables(data_root())
        frame = azure.feature_frame(cfg.azure)
        for factory in [*cfg.azure.train_models, cfg.azure.held_out]:
            local = azure_local_graph(factory, tables, frame, cfg.azure.train_end)
            graphs[factory] = domain.merge(local)
            local.save(results_root() / "kg" / f"azure_{factory}_local.json")
    domain.save(results_root() / "kg" / f"{dataset}_domain.json")
    save_json(
        results_root() / "kg" / f"{dataset}_stats.json", {k: g.stats() for k, g in graphs.items()}
    )
    return graphs


def lexicon_for(dataset: str) -> Lexicon:
    if dataset == "cmapss":
        synonyms: dict[str, list[str]] = {
            f"Component:{k}": [k, v] for k, v in TURBOFAN_MODULES.items()
        }
        synonyms["Component:Fan"] = ["fan"]
        for name, _ in SENSOR_INFO.values():
            synonyms[f"Sensor:{name}"] = [name]
        for mode, (_, actions) in TURBOFAN_FAILURES.items():
            synonyms[f"FailureMode:{mode}"] = [mode]
            for action in actions:
                synonyms[f"MaintenanceAction:{action}"] = [action]
        return Lexicon.build(synonyms)
    synonyms = {f"Component:{c}": [c] for c in COMPONENTS}
    synonyms |= {f"ErrorCode:error{i}": [f"error{i}", f"error {i}"] for i in range(1, 6)}
    synonyms |= {
        "Sensor:volt": ["volt", "voltage"],
        "Sensor:rotate": ["rotate", "rotation", "rotational speed"],
        "Sensor:pressure": ["pressure"],
        "Sensor:vibration": ["vibration"],
    }
    return Lexicon.build(synonyms)


# -------------------------------------------------------------------------- samples


def _direction(value: float, up: str, down: str) -> str:
    return up if value > 0 else down


def cmapss_requests(setup: Setup, model, graphs, n: int, rng) -> list[ExplanationRequest]:
    sensors = [s.split(":")[0] for s in setup.info["sensors"]]
    holders = [*setup.clients, setup.held_out]
    candidates = []
    for holder in holders:
        predictions = setup.task.predict(model, holder.test.x)
        for index in np.flatnonzero(predictions <= RUL_ACTION_THRESHOLD):
            candidates.append((holder, int(index), float(predictions[index])))
    chosen = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)
    requests = []
    for pick in sorted(chosen):
        holder, index, rul = candidates[pick]
        x = torch.from_numpy(holder.test.x[index])
        attribution = integrated_gradients(model, x, lambda out: out).sum(dim=0).numpy()
        order = np.argsort(-np.abs(attribution))[:3]
        evidence = [("E1", f"The model predicts a remaining useful life of {rul:.0f} cycles.")]
        entities = []
        for rank, j in enumerate(order, start=2):
            name, description = SENSOR_INFO[sensors[j]]
            level = float(holder.test.x[index, -1, j])
            trend = float(holder.test.x[index, -5:, j].mean() - holder.test.x[index, :5, j].mean())
            evidence.append(
                (
                    f"E{rank}",
                    f"Sensor {name} ({description}) is {level:+.1f} std from this factory's normal level "
                    f"for its operating condition, {_direction(trend, 'rising', 'falling')} over the last 30 cycles; "
                    f"it {_direction(attribution[j], 'raises', 'lowers')} the predicted RUL "
                    f"(attribution {attribution[j] * setup.task.max_rul:+.1f} cycles).",
                )
            )
            entities.append(entity_id("Sensor", name))
        factory = holder.name
        modes = [entity_id("FailureMode", m) for m in holder.meta["fault_modes"]]
        kg = graphs[factory]
        facts = retrieve(kg, modes, entities)
        actions = sorted(
            {kg.label(f.fact.object) for f in facts if f.fact.relation == "MITIGATED_BY"}
        )
        unit = int(holder.test.groups[index])
        requests.append(
            ExplanationRequest(
                sample_id=f"cmapss-{factory}-engine{unit % 10_000}",
                dataset="cmapss",
                factory=factory,
                asset=f"engine {unit % 10_000}",
                prediction={"rul": round(rul)},
                evidence=evidence,
                facts=[(f.fact_id, f.text) for f in facts],
                actions=actions,
            )
        )
    return requests


def _feature_evidence(name: str, z: float, raw: float, attribution: float) -> tuple[str, str]:
    effect = _direction(attribution, "raises", "lowers")
    if name.startswith("error"):
        error = name.split("_")[0]
        return (
            f"ErrorCode:{error}",
            f"{error} occurred {raw:.0f} time(s) in the last 24 h; this {effect} the risk.",
        )
    if "_days_since_replacement" in name:
        comp = name.split("_")[0]
        return (
            f"Component:{comp}",
            f"{comp} was last replaced {raw:.0f} days ago; this {effect} the risk.",
        )
    if name == "age":
        return "", f"The machine is {raw:.0f} years old; this {effect} the risk."
    sensor, stat, window = name.split("_")
    return (
        f"Sensor:{sensor}",
        f"{sensor} {stat} over the last {window} is {z:+.1f} std from this factory's normal; this {effect} the risk.",
    )


def azure_requests(setup: Setup, model, graphs, n: int, rng) -> list[ExplanationRequest]:
    threshold = federated_threshold(setup.task, setup.clients, model.state_dict())
    holders = [*setup.clients, setup.held_out]
    candidates = []
    for holder in holders:
        probabilities = setup.task.predict(model, holder.test.x)
        for index in np.flatnonzero(probabilities.max(axis=1) >= threshold):
            candidates.append((holder, int(index), probabilities[index]))
    chosen = rng.choice(len(candidates), size=min(n, len(candidates)), replace=False)
    requests = []
    for pick in sorted(chosen):
        holder, index, probs = candidates[pick]
        k = int(np.argmax(probs))
        comp = COMPONENTS[k]
        x = torch.from_numpy(holder.test.x[index])
        attribution = integrated_gradients(model, x, lambda out, k=k: out[..., k]).numpy()
        mean, std = np.asarray(holder.meta["feature_mean"]), np.asarray(holder.meta["feature_std"])
        raw = holder.test.x[index] * std + mean
        evidence = [
            (
                "E1",
                f"The model predicts a {probs[k]:.0%} probability that {comp} fails within 24 h "
                f"(alarm threshold {threshold:.0%}).",
            )
        ]
        entities = []
        for rank, j in enumerate(np.argsort(-attribution)[:3], start=2):
            entity, text = _feature_evidence(
                FEATURES[j], float(holder.test.x[index, j]), float(raw[j]), float(attribution[j])
            )
            evidence.append((f"E{rank}", text))
            if entity:
                entities.append(entity)
        machine = int(holder.test.groups[index])
        kg = graphs[holder.name]
        facts = retrieve(
            kg,
            [entity_id("FailureMode", f"{comp} failure")],
            entities,
            entity_id("Machine", f"machine{machine}"),
        )
        actions = sorted(
            {kg.label(f.fact.object) for f in facts if f.fact.relation == "MITIGATED_BY"}
        )
        requests.append(
            ExplanationRequest(
                sample_id=f"azure-{holder.name}-machine{machine}-{index}",
                dataset="azure",
                factory=holder.name,
                asset=f"machine {machine}",
                prediction={"component": comp, "probability": round(float(probs[k]), 2)},
                evidence=evidence,
                facts=[(f.fact_id, f.text) for f in facts],
                actions=actions,
            )
        )
    return requests


# --------------------------------------------------------------------------- driver


def _cached_generate(
    cache: Path, backend: Backend, request: ExplanationRequest, condition: str
) -> str:
    """Append-only JSONL cache keyed by (sample, condition, backend, request hash):
    any change to the evidence or facts invalidates the cached answer."""
    digest = hashlib.sha256(json.dumps(asdict(request), sort_keys=True).encode()).hexdigest()
    key = f"{request.sample_id}|{condition}|{backend.name}|{digest[:16]}"
    if cache.exists():
        for line in cache.read_text().splitlines():
            entry = json.loads(line)
            if entry["key"] == key:
                return entry["raw"]
    raw = backend.generate(request, condition)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("a") as handle:
        handle.write(json.dumps({"key": key, "raw": raw}) + "\n")
    return raw


def run(
    dataset: str, cfg: ExperimentConfig, n_samples: int = 30, seed: int = 0, backend: str = "ollama"
) -> dict[str, Any]:
    setup = (
        cmapss.prepare(cfg.cmapss, seed) if dataset == "cmapss" else azure.prepare(cfg.azure, seed)
    )
    model = global_model(setup, cfg, dataset, seed)
    graphs = build_graphs(dataset, setup, cfg)
    rng = np.random.default_rng(seed)
    builder = cmapss_requests if dataset == "cmapss" else azure_requests
    requests = builder(setup, model, graphs, n_samples, rng)
    log.info("%s: %d explanation requests", dataset, len(requests))

    llm = OllamaBackend()
    if backend == "ollama" and not llm.available():
        raise RuntimeError(
            "Ollama is not reachable or the model is missing: run `ollama serve` and `ollama pull qwen2.5:3b`"
        )
    backends: dict[str, Backend] = {"template": TemplateBackend(), "kg": llm, "no_kg": llm}
    out_dir = results_root() / "explanations"
    cache = out_dir / f"{dataset}_raw_cache.jsonl"
    lexicon = lexicon_for(dataset)
    rows: dict[str, list[dict[str, Any]]] = {c: [] for c in CONDITIONS}
    records = []
    for request in requests:
        entry: dict[str, Any] = {"request": asdict(request), "outputs": {}}
        for condition in CONDITIONS:
            raw = _cached_generate(cache, backends[condition], request, condition)
            parsed = parse_response(raw)
            scores = evaluate_explanation(request, parsed, lexicon)
            rows[condition].append(scores)
            entry["outputs"][condition] = {"raw": raw, "parsed": parsed, "scores": scores}
        records.append(entry)

    summary = {
        "dataset": dataset,
        "backend": llm.name,
        "n_samples": len(requests),
        "conditions": {c: summarise(r) for c, r in rows.items()},
        "tests": {
            "kg_vs_no_kg": paired_tests(rows["kg"], rows["no_kg"]),
            "kg_vs_template": paired_tests(rows["kg"], rows["template"]),
        },
    }
    with (out_dir / f"{dataset}_explanations.jsonl").open("w") as handle:
        for entry in records:
            handle.write(json.dumps(entry, default=float) + "\n")
    save_json(out_dir / f"{dataset}_summary.json", summary)
    _human_eval_sheet(out_dir, dataset, records, rng)
    return summary


def _human_eval_sheet(
    out_dir: Path, dataset: str, records: list[dict[str, Any]], rng, n: int = 20
) -> None:
    """Blinded rating sheet for a small human evaluation (+ a separate answer key)."""
    items = [(r, c) for r in records for c in CONDITIONS]
    picks = rng.choice(len(items), size=min(n, len(items)), replace=False)
    sheet = out_dir / f"{dataset}_human_eval_sheet.csv"
    key = out_dir / f"{dataset}_human_eval_key.csv"
    with sheet.open("w", newline="") as s_handle, key.open("w", newline="") as k_handle:
        s_writer, k_writer = csv.writer(s_handle), csv.writer(k_handle)
        s_writer.writerow(
            [
                "item",
                "evidence_and_facts",
                "explanation",
                "correctness_1to5",
                "usefulness_1to5",
                "clarity_1to5",
                "notes",
            ]
        )
        k_writer.writerow(["item", "sample_id", "condition"])
        for item, pick in enumerate(picks, start=1):
            record, condition = items[pick]
            request = record["request"]
            context = "\n".join(f"[{i}] {t}" for i, t in request["evidence"] + request["facts"])
            parsed = record["outputs"][condition]["parsed"] or record["outputs"][condition]["raw"]
            s_writer.writerow([item, context, json.dumps(parsed, indent=1), "", "", "", ""])
            k_writer.writerow([item, request["sample_id"], condition])
