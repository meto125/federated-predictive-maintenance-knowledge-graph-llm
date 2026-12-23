"""Task definitions: what model to build, how to train it, how to score it.

The federated machinery is task-agnostic. A ``Task`` supplies the model
factory, the (client-specific) loss and the metrics for RUL regression
(C-MAPSS) or multi-label failure prediction (Azure).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .data.base import ClientData, Split
from .eval.metrics import best_f1_threshold, classification_metrics, rul_metrics
from .models import LSTMRegressor, MLPClassifier
from .utils import device

LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class Task(ABC):
    name: str

    @abstractmethod
    def build_model(self, n_features: int) -> nn.Module: ...

    @abstractmethod
    def targets(self, y: np.ndarray) -> torch.Tensor:
        """Convert stored labels to the training target tensor."""

    @abstractmethod
    def loss_fn(self, client: ClientData) -> LossFn:
        """Loss used by ``client``; may depend on its private label statistics."""

    @abstractmethod
    def postprocess(self, raw: torch.Tensor) -> np.ndarray:
        """Map network outputs to predictions in task units."""

    @abstractmethod
    def metrics(self, split: Split, predictions: np.ndarray, **kwargs) -> dict[str, float]: ...

    def threshold(self, split: Split, predictions: np.ndarray) -> float:
        """Decision threshold tuned on validation data (classification only)."""
        return 0.0

    @torch.no_grad()
    def predict(self, model: nn.Module, x: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        model.eval()
        dev = next(model.parameters()).device
        outputs = [
            model(torch.from_numpy(x[i : i + batch_size]).to(dev)).cpu()
            for i in range(0, len(x), batch_size)
        ]
        return self.postprocess(torch.cat(outputs)) if outputs else np.empty(0)

    @torch.no_grad()
    def loss(self, model: nn.Module, split: Split, loss_fn: LossFn) -> float:
        if len(split) == 0:
            return float("nan")
        model.eval()
        dev = next(model.parameters()).device
        x = torch.from_numpy(split.x).to(dev)
        return float(loss_fn(model(x), self.targets(split.y).to(dev)))


@dataclass
class RULTask(Task):
    """C-MAPSS: regress RUL scaled to [0, 1] by ``max_rul``; report in cycles."""

    max_rul: float = 125.0
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.2
    name: str = "cmapss"

    def build_model(self, n_features: int) -> nn.Module:
        return LSTMRegressor(n_features, self.hidden, self.layers, self.dropout).to(device())

    def targets(self, y: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(y, dtype=np.float32) / self.max_rul)

    def loss_fn(self, client: ClientData) -> LossFn:
        return nn.functional.mse_loss

    def postprocess(self, raw: torch.Tensor) -> np.ndarray:
        return np.clip(raw.numpy() * self.max_rul, 0.0, self.max_rul)

    def metrics(self, split: Split, predictions: np.ndarray, **kwargs) -> dict[str, float]:
        return rul_metrics(split.y, predictions)


@dataclass
class FailureTask(Task):
    """Azure: P(component k fails within the horizon), one sigmoid per component."""

    n_outputs: int = 4
    hidden: int = 64
    dropout: float = 0.2
    max_pos_weight: float = 50.0
    name: str = "azure"

    def build_model(self, n_features: int) -> nn.Module:
        return MLPClassifier(n_features, self.n_outputs, self.hidden, self.dropout).to(device())

    def targets(self, y: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(y, dtype=np.float32))

    def loss_fn(self, client: ClientData) -> LossFn:
        # Class imbalance is handled with weights computed from the client's own
        # labels; the weights are part of the local objective and never shared.
        positives = client.train.y.sum(axis=0)
        negatives = len(client.train.y) - positives
        weight = np.clip(negatives / np.maximum(positives, 1.0), 1.0, self.max_pos_weight)
        pos_weight = torch.tensor(weight, dtype=torch.float32, device=device())
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        return criterion

    def postprocess(self, raw: torch.Tensor) -> np.ndarray:
        return torch.sigmoid(raw).numpy()

    def threshold(self, split: Split, predictions: np.ndarray) -> float:
        return best_f1_threshold(split.y.max(axis=1), predictions.max(axis=1))

    def metrics(self, split: Split, predictions: np.ndarray, **kwargs) -> dict[str, float]:
        return classification_metrics(split.y, predictions, kwargs.get("threshold", 0.5))
