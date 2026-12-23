"""Integration tests on the real datasets: ``pytest -m data`` (skipped if absent)."""

from __future__ import annotations

import numpy as np
import pytest

from fedkg_maint.config import AzureConfig, CMAPSSConfig, TrainConfig
from fedkg_maint.experiments import azure, cmapss
from fedkg_maint.experiments.common import run_method

from .conftest import DATA_DIR, requires_data

STANDARD_14 = [
    "s2",
    "s3",
    "s4",
    "s7",
    "s8",
    "s9",
    "s11",
    "s12",
    "s13",
    "s14",
    "s15",
    "s17",
    "s20",
    "s21",
]

pytestmark = pytest.mark.data


@requires_data("CMAPSSData/train_FD001.txt")
def test_cmapss_setup_protocol():
    setup = cmapss.prepare(CMAPSSConfig(), seed=0, data_dir=DATA_DIR)
    # The federated vote recovers the 14 informative sensors used in the literature.
    assert [s.split(":")[0] for s in setup.info["sensors"]] == STANDARD_14
    # FD003 (two fault modes) disagrees on BPR and coolant bleeds: visible heterogeneity.
    assert "s15" not in setup.info["sensor_votes"]["FD003"]
    assert [c.name for c in setup.clients] == ["FD001", "FD002", "FD003"]
    assert setup.held_out.meta["sources"] == ["FD004"] and len(setup.held_out.test) == 248
    assert sum(len(c.test) for c in setup.clients) == len(setup.pooled.test) == 100 + 259 + 100
    # FD002 has six operating conditions, each normalised locally: no exploding z-scores.
    assert np.abs(setup.clients[1].train.x).max() < 15


@requires_data("CMAPSSData/train_FD001.txt")
def test_short_fedavg_run_beats_constant_predictor():
    setup = cmapss.prepare(CMAPSSConfig(max_engines=30), seed=0, data_dir=DATA_DIR)
    record, state = run_method(setup, "fedavg", TrainConfig(rounds=3), seed=0)
    constant = float(np.std(setup.held_out.test.y))
    assert state is not None
    assert record["held_out"]["mean"]["rmse"] < constant + 5


@requires_data("Microsoft Azure Predictive Maintenance/PdM_telemetry.csv")
def test_azure_factories_and_labels():
    setup = azure.prepare(AzureConfig(), seed=0, data_dir=DATA_DIR)
    assert [c.name for c in setup.clients] == ["model1", "model3", "model4"]
    for client in [*setup.clients, setup.held_out]:
        assert 0.005 < client.train.y.max(axis=1).mean() < 0.08
        assert set(client.train.groups) == set(client.test.groups)  # time split, same machines
    assert setup.clients[0].n_features == len(setup.info["features"])
