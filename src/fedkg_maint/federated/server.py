"""Server-side orchestration of federated training.

Strategies
----------
* **FedAvg** (McMahan et al. 2017): sample-weighted mean of client deltas.
* **FedProx** (Li et al. 2020): FedAvg aggregation; clients add a proximal
  term ``mu/2 ||w - w_global||^2`` that limits drift on non-IID data.
* **FedAvg+FT** (personalisation): FedAvg, then each factory fine-tunes the
  global model on its own data (see ``baselines.finetune``).

With DP enabled, client updates are clipped and averaged with *uniform*
weights so the sensitivity of the aggregate to one factory is exactly C.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from ..config import TrainConfig
from ..utils import get_logger
from .client import FederatedClient, State, cpu_state, flatten, unflatten
from .privacy import client_noise, clip_update, gaussian_rdp_epsilon, secure_sum

log = get_logger(__name__)
BYTES_PER_PARAM = 4  # float32 on the wire


@dataclass
class RoundLog:
    round: int
    train_loss: float
    val_loss: float
    update_norm_median: float
    clipped_fraction: float
    cumulative_mb: float


@dataclass
class FederatedResult:
    best_state: State
    best_round: int
    history: list[RoundLog] = field(default_factory=list)
    n_params: int = 0
    total_mb: float = 0.0
    epsilon: float = math.inf


def _aggregate(
    updates: list[torch.Tensor],
    weights: np.ndarray,
    secure: bool,
    seed: int,
) -> torch.Tensor:
    """Weighted sum of client vectors, optionally through secure aggregation."""
    if not secure:
        return sum(w * u for w, u in zip(weights, updates, strict=True))
    # Each client pre-multiplies by its own public weight before masking.
    weighted = [(w * u).numpy() for w, u in zip(weights, updates, strict=True)]
    return torch.from_numpy(secure_sum(weighted, seed))


def run_federated(
    clients: list[FederatedClient],
    cfg: TrainConfig,
    seed: int,
    initial_state: State | None = None,
) -> FederatedResult:
    if not clients:
        raise ValueError("At least one client is required")
    dp = cfg.dp_clip > 0
    if dp and cfg.client_fraction < 1.0:
        raise ValueError("The RDP accountant here assumes full participation")
    mu = cfg.mu if cfg.strategy == "fedprox" else 0.0

    generator = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    task = clients[0].task
    if initial_state is None:
        torch.manual_seed(seed)
        initial_state = cpu_state(task.build_model(clients[0].data.n_features))
    template = copy.deepcopy(initial_state)
    global_vector = flatten(initial_state)
    n_params = global_vector.numel()

    result = FederatedResult(copy.deepcopy(initial_state), 0, n_params=n_params)
    best_val = math.inf
    cumulative_bytes = 0
    for round_index in range(1, cfg.rounds + 1):
        m = max(1, round(cfg.client_fraction * len(clients)))
        chosen = sorted(rng.choice(len(clients), size=m, replace=False))
        participants = [clients[i] for i in chosen]
        state = unflatten(global_vector, template)

        deltas, losses, norms, sizes, clipped = [], [], [], [], 0
        for client in participants:
            update = client.fit(state, cfg.local_epochs, cfg.batch_size, cfg.lr, mu, generator)
            delta = update.delta
            norms.append(float(delta.norm()))
            if dp:
                delta, was_clipped = clip_update(delta, cfg.dp_clip)
                clipped += was_clipped
                if cfg.dp_noise_multiplier > 0:
                    delta = delta + client_noise(
                        delta.shape, cfg.dp_noise_multiplier, cfg.dp_clip, m, generator
                    )
            deltas.append(delta)
            losses.append(update.train_loss)
            sizes.append(update.n_samples)

        sizes_arr = np.asarray(sizes, dtype=np.float64)
        weights = np.full(m, 1.0 / m) if dp else sizes_arr / sizes_arr.sum()
        aggregate = _aggregate(
            deltas, weights, cfg.secure_aggregation, seed * 100_003 + round_index
        )
        global_vector = global_vector + aggregate
        cumulative_bytes += 2 * m * n_params * BYTES_PER_PARAM  # download + upload

        new_state = unflatten(global_vector, template)
        val_losses = np.array([c.validation_loss(new_state) for c in clients])
        val_sizes = np.array([len(c.data.val) for c in clients], dtype=np.float64)
        val_loss = float(np.nansum(val_losses * val_sizes) / val_sizes.sum())
        train_loss = float(np.dot(losses, sizes_arr) / sizes_arr.sum())
        result.history.append(
            RoundLog(
                round_index,
                train_loss,
                val_loss,
                float(np.median(norms)),
                clipped / m,
                cumulative_bytes / 1e6,
            )
        )
        # Under DP the released model is the last one: picking the best round
        # from client-reported validation losses would spend unaccounted budget.
        if dp or val_loss < best_val:
            best_val = val_loss
            result.best_state = copy.deepcopy(new_state)
            result.best_round = round_index
        log.debug("round %d train=%.5f val=%.5f", round_index, train_loss, val_loss)

    result.total_mb = cumulative_bytes / 1e6
    if dp and cfg.dp_noise_multiplier > 0:
        result.epsilon = gaussian_rdp_epsilon(cfg.dp_noise_multiplier, cfg.rounds, cfg.dp_delta)
    return result
