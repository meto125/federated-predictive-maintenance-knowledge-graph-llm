"""Dataset-agnostic experiment logic: run one method, evaluate it, return a record."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import torch

from ..config import TrainConfig
from ..data.base import ClientData, Split
from ..federated.baselines import finetune, train_standalone
from ..federated.client import FederatedClient, State
from ..federated.privacy import membership_inference_auc
from ..federated.server import run_federated
from ..models import count_parameters
from ..tasks import RULTask, Task

METHODS = ("local", "centralized", "fedavg", "fedprox")


@dataclass
class Setup:
    """Everything one experiment needs: factories, held-out site, pooled reference."""

    task: Task
    clients: list[ClientData]
    held_out: ClientData
    pooled: ClientData
    info: dict[str, Any] = field(default_factory=dict)


def _model(task: Task, data: ClientData, state: State) -> torch.nn.Module:
    model = task.build_model(data.n_features)
    model.load_state_dict(state)
    return model


def _source_of(groups: np.ndarray) -> np.ndarray:
    """C-MAPSS unit ids encode their sub-dataset (FD00x * 10_000 + unit)."""
    return np.array([f"FD{g // 10_000:03d}" for g in groups])


def evaluate_holders(task: Task, pairs: list[tuple[ClientData, State]]) -> dict[str, Any]:
    """Each data holder evaluates *its* model on *its* test set; metrics are then
    pooled over every test asset so all methods are scored on identical engines."""
    preds, thresholds, splits, by_client = [], [], [], {}
    for data, state in pairs:
        model = _model(task, data, state)
        prediction = task.predict(model, data.test.x)
        threshold = (
            task.threshold(data.val, task.predict(model, data.val.x)) if len(data.val) else 0.5
        )
        by_client[data.name] = task.metrics(data.test, prediction, threshold=threshold)
        preds.append(prediction)
        thresholds.append(np.full(len(prediction), threshold))
        splits.append(data.test)
    pooled = Split.concat(splits)
    prediction = np.concatenate(preds)
    out: dict[str, Any] = {
        "overall": task.metrics(pooled, prediction, threshold=np.concatenate(thresholds)),
        "by_client": by_client,
    }
    if isinstance(task, RULTask):
        sources = _source_of(pooled.groups)
        out["by_source"] = {
            s: task.metrics(
                Split(pooled.x[sources == s], pooled.y[sources == s], pooled.groups[sources == s]),
                prediction[sources == s],
            )
            for s in sorted(set(sources))
        }
    return out


def reference_baselines(setup: Setup) -> dict[str, Any]:
    """Model-free references every method must beat, on the same test assets.

    RUL: predict the mean (capped) training RUL for every engine. Failure
    prediction: the no-skill PR-AUC, which equals the positive rate.
    """
    test = Split.concat([c.test for c in setup.clients])
    held_out = setup.held_out.test
    if isinstance(setup.task, RULTask):
        constant = float(np.mean(setup.pooled.train.y))
        return {
            "constant_rul": constant,
            "test": setup.task.metrics(test, np.full(len(test), constant)),
            "held_out": setup.task.metrics(held_out, np.full(len(held_out), constant)),
        }
    return {
        "test": {"pr_auc": float(test.y.max(axis=1).mean())},
        "held_out": {"pr_auc": float(held_out.y.max(axis=1).mean())},
    }


def evaluate_held_out(
    task: Task, held_out: ClientData, states: list[State], thresholds: list[float]
) -> dict[str, Any]:
    """Zero-shot transfer to the never-trained factory (no labels, no tuning there)."""
    per_model = [
        task.metrics(
            held_out.test, task.predict(_model(task, held_out, s), held_out.test.x), threshold=t
        )
        for s, t in zip(states, thresholds, strict=True)
    ]
    keys = [k for k, v in per_model[0].items() if isinstance(v, int | float)]
    mean = {k: float(np.nanmean([m[k] for m in per_model])) for k in keys}
    return {"mean": mean, "per_model": per_model}


def _val_threshold(task: Task, data: ClientData, state: State) -> float:
    if not len(data.val):
        return 0.5
    return task.threshold(data.val, task.predict(_model(task, data, state), data.val.x))


def federated_threshold(task: Task, clients: list[ClientData], state: State) -> float:
    """Each factory tunes a threshold on its own validation data and shares that one
    number; the server averages them (weighted by validation size)."""
    sizes = np.array([len(c.val) for c in clients], dtype=np.float64)
    values = np.array([_val_threshold(task, c, state) for c in clients])
    return float(np.dot(values, sizes) / sizes.sum())


def per_asset_losses(task: Task, model: torch.nn.Module, split: Split) -> np.ndarray:
    """Mean squared error (scaled units) per engine: the membership-inference signal."""
    prediction = task.predict(model, split.x) / task.max_rul
    errors = (prediction - split.y / task.max_rul) ** 2
    return np.array([errors[split.groups == g].mean() for g in np.unique(split.groups)])


def mia_auc(task: Task, pairs: list[tuple[ClientData, State]]) -> float:
    """Loss-threshold attack: training engines (members) vs validation engines
    (non-members, same factories) under the released model(s)."""
    members, non_members = [], []
    for data, state in pairs:
        if not len(data.val):
            continue
        model = _model(task, data, state)
        members.append(per_asset_losses(task, model, data.train))
        non_members.append(per_asset_losses(task, model, data.val))
    return membership_inference_auc(np.concatenate(members), np.concatenate(non_members))


def run_method(
    setup: Setup, method: str, cfg: TrainConfig, seed: int
) -> tuple[dict[str, Any], State | None]:
    """Train ``method``; return a JSON-serialisable record and the shared model
    (global FL model or centralised model; ``None`` for local-only)."""
    task, clients = setup.task, setup.clients
    epochs = cfg.rounds * cfg.local_epochs  # equal local-compute budget for every method
    started = time.perf_counter()
    record: dict[str, Any] = {"method": method, "seed": seed, "train_config": asdict(cfg)}
    is_rul = isinstance(task, RULTask)
    shared_state: State | None = None

    if method == "local":
        states = [
            train_standalone(c, task, epochs, cfg.batch_size, cfg.lr, seed)[0] for c in clients
        ]
        record["test"] = evaluate_holders(task, list(zip(clients, states, strict=True)))
        thresholds = [_val_threshold(task, c, s) for c, s in zip(clients, states, strict=True)]
        record["held_out"] = evaluate_held_out(task, setup.held_out, states, thresholds)
        record["held_out"]["models"] = [c.name for c in clients]
        if is_rul:
            record["mia_auc"] = mia_auc(task, list(zip(clients, states, strict=True)))
    elif method == "centralized":
        state, best_epoch = train_standalone(
            setup.pooled, task, epochs, cfg.batch_size, cfg.lr, seed
        )
        shared_state = state
        record["best_epoch"] = best_epoch
        record["test"] = evaluate_holders(task, [(setup.pooled, state)])
        threshold = _val_threshold(task, setup.pooled, state)
        record["held_out"] = evaluate_held_out(task, setup.held_out, [state], [threshold])
        if is_rul:
            record["mia_auc"] = mia_auc(task, [(setup.pooled, state)])
    elif method in ("fedavg", "fedprox"):
        cfg = replace(cfg, strategy=method)
        record["train_config"] = asdict(cfg)  # the effective config (strategy included)
        fl_clients = [FederatedClient(c, task) for c in clients]
        result = run_federated(fl_clients, cfg, seed)
        state = shared_state = result.best_state
        record.update(
            best_round=result.best_round,
            epsilon=result.epsilon,
            n_params=result.n_params,
            total_mb=result.total_mb,
            history=[asdict(h) for h in result.history],
        )
        record["test"] = evaluate_holders(task, [(c, state) for c in clients])
        threshold = federated_threshold(task, clients, state)
        record["held_out"] = evaluate_held_out(task, setup.held_out, [state], [threshold])
        if is_rul:
            record["mia_auc"] = mia_auc(task, [(c, state) for c in clients])
        if cfg.finetune_epochs > 0:
            personal = [
                finetune(c, task, state, cfg.finetune_epochs, cfg.batch_size, cfg.lr, seed)
                for c in clients
            ]
            record["test_personalized"] = evaluate_holders(
                task, list(zip(clients, personal, strict=True))
            )
    else:
        raise ValueError(f"Unknown method {method!r}; expected one of {METHODS}")

    record["n_params"] = record.get("n_params") or count_parameters(
        task.build_model(clients[0].n_features)
    )
    record["seconds"] = round(time.perf_counter() - started, 1)
    record["setup"] = setup.info
    return record, shared_state
