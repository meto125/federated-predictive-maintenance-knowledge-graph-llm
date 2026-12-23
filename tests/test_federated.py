from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest
import torch

from fedkg_maint.config import TrainConfig
from fedkg_maint.federated.client import FederatedClient, flatten, train_epochs, unflatten
from fedkg_maint.federated.privacy import (
    clip_update,
    gaussian_rdp_epsilon,
    mask_updates,
    membership_inference_auc,
    secure_sum,
    unmask_sum,
)
from fedkg_maint.federated.server import _aggregate, run_federated
from fedkg_maint.tasks import RULTask

TASK = RULTask(hidden=8, layers=1, dropout=0.0)


def _fl_clients(clients):
    return [FederatedClient(c, TASK) for c in clients]


def test_flatten_roundtrip():
    state = TASK.build_model(3).state_dict()
    restored = unflatten(flatten(state), state)
    for key in state:
        torch.testing.assert_close(state[key], restored[key])


def test_fedavg_aggregate_is_sample_weighted_mean():
    updates = [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 3.0])]
    weights = np.array([0.25, 0.75])
    torch.testing.assert_close(
        _aggregate(updates, weights, secure=False, seed=0),
        torch.tensor([0.25, 2.25]),
        check_dtype=False,
    )


def test_secure_aggregation_equals_plain_sum_and_hides_inputs():
    rng = np.random.default_rng(0)
    vectors = [rng.normal(size=1000) for _ in range(4)]
    np.testing.assert_allclose(secure_sum(vectors, seed=7), np.sum(vectors, axis=0), atol=1e-6)
    masked = mask_updates(vectors, seed=7)
    # An individual upload looks uniform: no linear relation to the true update.
    as_float = masked[0].astype(np.float64)
    assert abs(np.corrcoef(as_float, vectors[0])[0, 1]) < 0.1
    np.testing.assert_allclose(unmask_sum(masked), np.sum(vectors, axis=0), atol=1e-6)


def test_secure_fedavg_matches_plain_fedavg(clients):
    plain = run_federated(_fl_clients(clients), TrainConfig(rounds=2, batch_size=32), seed=0)
    secure = run_federated(
        _fl_clients(clients), TrainConfig(rounds=2, batch_size=32, secure_aggregation=True), seed=0
    )
    torch.testing.assert_close(
        flatten(plain.best_state), flatten(secure.best_state), atol=1e-5, rtol=0
    )


def test_fedprox_with_zero_mu_is_fedavg(clients):
    fedavg = run_federated(_fl_clients(clients), TrainConfig(rounds=2, batch_size=32), seed=1)
    prox0 = run_federated(
        _fl_clients(clients),
        TrainConfig(rounds=2, batch_size=32, strategy="fedprox", mu=0.0),
        seed=1,
    )
    torch.testing.assert_close(flatten(fedavg.best_state), flatten(prox0.best_state))


def test_proximal_term_limits_client_drift(clients):
    data = clients[0]
    x, y = torch.from_numpy(data.train.x), TASK.targets(data.train.y)
    drift = {}
    for mu in (0.0, 10.0):
        torch.manual_seed(0)
        model = TASK.build_model(3)
        start = flatten(model.state_dict())
        train_epochs(
            model,
            x,
            y,
            torch.nn.functional.mse_loss,
            5,
            16,
            0.05,
            torch.Generator().manual_seed(0),
            mu,
        )
        drift[mu] = float((flatten(model.state_dict()) - start).norm())
    assert drift[10.0] < drift[0.0]


def test_federated_training_reduces_validation_loss(clients):
    result = run_federated(
        _fl_clients(clients), TrainConfig(rounds=8, batch_size=16, lr=0.01), seed=0
    )
    losses = [h.val_loss for h in result.history]
    assert min(losses) < losses[0]
    assert result.total_mb == pytest.approx(8 * 2 * 3 * result.n_params * 4 / 1e6)


def test_dp_run_reports_epsilon_and_releases_last_round(clients):
    cfg = TrainConfig(
        rounds=3, batch_size=32, dp_clip=0.1, dp_noise_multiplier=1.0, secure_aggregation=True
    )
    result = run_federated(_fl_clients(clients), cfg, seed=0)
    assert math.isfinite(result.epsilon)
    assert result.best_round == 3
    assert all(h.clipped_fraction <= 1.0 for h in result.history)


def test_clip_update_bounds_norm():
    delta = torch.full((100,), 1.0, dtype=torch.float64)
    clipped, was_clipped = clip_update(delta, 1.0)
    assert was_clipped and float(clipped.norm()) == pytest.approx(1.0)
    same, was_clipped = clip_update(delta * 1e-3, 1.0)
    assert not was_clipped and torch.equal(same, delta * 1e-3)


def test_rdp_epsilon_matches_closed_form_and_decreases_with_noise():
    sigma, rounds, delta = 2.0, 30, 1e-5
    # Optimum of T*a/(2 s^2) + log(1/d)/(a-1) over continuous a.
    closed = rounds / (2 * sigma**2) + math.sqrt(2 * rounds * math.log(1 / delta)) / sigma
    assert gaussian_rdp_epsilon(sigma, rounds, delta) == pytest.approx(closed, rel=0.01)
    eps = [gaussian_rdp_epsilon(s, rounds, delta) for s in (0.5, 1, 2, 4, 8)]
    assert all(a > b for a, b in pairwise(eps))
    assert gaussian_rdp_epsilon(0.0, rounds, delta) == math.inf


def test_membership_inference_auc_bounds():
    rng = np.random.default_rng(0)
    same = membership_inference_auc(rng.normal(1, 0.1, 500), rng.normal(1, 0.1, 500))
    leaky = membership_inference_auc(rng.normal(0.1, 0.01, 500), rng.normal(1, 0.01, 500))
    assert abs(same - 0.5) < 0.06
    assert leaky == pytest.approx(1.0)
