"""Reference setups required by brief step 4: local-only and centralised
training, plus local fine-tuning used for FedAvg+FT personalisation."""

from __future__ import annotations

import math

import torch

from ..data.base import ClientData
from ..tasks import Task
from .client import State, cpu_state, train_epochs


def train_standalone(
    data: ClientData,
    task: Task,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    initial_state: State | None = None,
) -> tuple[State, int]:
    """Train on one data holder only; keep the epoch with the best validation loss.

    Used for *local-only* (one factory's data) and *centralised* (all data
    pooled on one server — the privacy-violating upper reference).
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = task.build_model(data.n_features)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    loss_fn = task.loss_fn(data)
    dev = next(model.parameters()).device
    x = torch.from_numpy(data.train.x).to(dev)
    y = task.targets(data.train.y).to(dev)
    best_state, best_epoch, best_val = cpu_state(model), 0, math.inf
    if initial_state is not None and len(data.val):
        best_val = task.loss(model, data.val, loss_fn)  # fine-tuning must beat the start
    for epoch in range(1, epochs + 1):
        train_epochs(model, x, y, loss_fn, 1, batch_size, lr, generator)
        val = task.loss(model, data.val, loss_fn)
        if not len(data.val) or val < best_val:
            best_val, best_epoch = val, epoch
            best_state = cpu_state(model)
    return best_state, best_epoch


def finetune(
    data: ClientData,
    task: Task,
    global_state: State,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> State:
    """FedAvg+FT: adapt the global model to one factory with its own data."""
    state, _ = train_standalone(
        data, task, epochs, batch_size, lr, seed, initial_state=global_state
    )
    return state
