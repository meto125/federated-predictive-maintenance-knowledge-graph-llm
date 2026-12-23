"""Factory-side logic: local optimisation on private data.

A client receives the global parameters, trains on its own windows and
returns only a parameter *delta* plus its sample count. Raw data, labels,
normalisation statistics and loss weights never leave this object.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
from torch import nn

from ..data.base import ClientData
from ..tasks import LossFn, Task

State = OrderedDict[str, torch.Tensor]


def flatten(state: State) -> torch.Tensor:
    """Parameters as one float64 CPU vector: the only thing that crosses the network."""
    return torch.cat([t.detach().reshape(-1).cpu().to(torch.float64) for t in state.values()])


def cpu_state(model: nn.Module) -> State:
    """Device-independent copy of a model's parameters."""
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())


def unflatten(vector: torch.Tensor, template: State) -> State:
    out: State = OrderedDict()
    offset = 0
    for key, tensor in template.items():
        size = tensor.numel()
        out[key] = vector[offset : offset + size].reshape(tensor.shape).to(tensor.dtype)
        offset += size
    return out


def train_epochs(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn: LossFn,
    epochs: int,
    batch_size: int,
    lr: float,
    generator: torch.Generator,
    mu: float = 0.0,
) -> float:
    """Mini-batch Adam. ``mu > 0`` adds the FedProx proximal term
    ``mu/2 * ||w - w_global||^2`` anchored at the parameters on entry."""
    model.train()
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else []
    total, seen = 0.0, 0
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator).to(x.device)
        for start in range(0, len(x), batch_size):
            index = order[start : start + batch_size]
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[index]), y[index])
            objective = loss
            if mu > 0:
                proximal = sum(
                    ((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor, strict=True)
                )
                objective = loss + 0.5 * mu * proximal
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimiser.step()
            total += float(loss.detach()) * len(index)
            seen += len(index)
    return total / max(seen, 1)


@dataclass
class ClientUpdate:
    delta: torch.Tensor  # flattened float64 parameter change
    n_samples: int
    train_loss: float


class FederatedClient:
    def __init__(self, data: ClientData, task: Task):
        self.data = data
        self.task = task
        self.name = data.name
        self.loss_fn = task.loss_fn(data)
        dev = next(task.build_model(data.n_features).parameters()).device
        self._x = torch.from_numpy(data.train.x).to(dev)
        self._y = task.targets(data.train.y).to(dev)

    @property
    def n_samples(self) -> int:
        return len(self._x)

    def model_from(self, state: State) -> nn.Module:
        model = self.task.build_model(self.data.n_features)
        model.load_state_dict(state)
        return model

    def fit(
        self,
        global_state: State,
        epochs: int,
        batch_size: int,
        lr: float,
        mu: float,
        generator: torch.Generator,
    ) -> ClientUpdate:
        model = self.model_from(global_state)
        loss = train_epochs(
            model, self._x, self._y, self.loss_fn, epochs, batch_size, lr, generator, mu
        )
        delta = flatten(model.state_dict()) - flatten(global_state)
        return ClientUpdate(delta, self.n_samples, loss)

    def validation_loss(self, state: State) -> float:
        """The only evaluation signal a client reports to the server: one number."""
        return self.task.loss(self.model_from(state), self.data.val, self.loss_fn)
