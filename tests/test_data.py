from __future__ import annotations

import numpy as np

from fedkg_maint.data.cmapss import (
    OPERATING_CONDITIONS,
    SETTING_COLUMNS,
    ConditionScaler,
    assign_conditions,
    build_client,
    make_windows,
)
from fedkg_maint.data.features import aggregate_votes, local_sensor_vote
from fedkg_maint.data.partition import dirichlet_fleets, heterogeneity_index, split_fleets

from .conftest import synthetic_fleet


def test_windows_slide_per_engine_and_label_last_cycle():
    features = np.arange(14, dtype=np.float32).reshape(7, 2)
    units = np.array([1, 1, 1, 1, 2, 2, 2])
    targets = np.array([3, 2, 1, 0, 2, 1, 0], dtype=np.float32)
    split = make_windows(features, units, targets, window=3, last_only=False)
    assert split.x.shape == (3, 3, 2)  # engine 1 -> 2 windows, engine 2 -> 1
    np.testing.assert_array_equal(split.y, [1, 0, 0])
    np.testing.assert_array_equal(split.groups, [1, 1, 2])
    np.testing.assert_array_equal(split.x[0], features[0:3])


def test_short_engine_is_front_padded():
    features = np.array([[1.0], [2.0]], dtype=np.float32)
    split = make_windows(features, np.array([5, 5]), np.array([9.0, 8.0]), window=4, last_only=True)
    np.testing.assert_array_equal(split.x[0, :, 0], [1, 1, 1, 2])
    assert split.y[0] == 8.0


def test_condition_centres_map_to_their_index():
    import pandas as pd

    frame = pd.DataFrame(OPERATING_CONDITIONS, columns=SETTING_COLUMNS)
    np.testing.assert_array_equal(assign_conditions(frame), np.arange(6))


def test_scaler_is_fitted_per_factory_and_condition():
    a = synthetic_fleet("a", 6, offset=0.0, seed=0)
    b = synthetic_fleet("b", 6, offset=50.0, seed=1)
    sensors = ["s2", "s3"]
    za = ConditionScaler.fit(a.train, sensors, per_condition=True).transform(a.train)
    zb = ConditionScaler.fit(b.train, sensors, per_condition=True).transform(b.train)
    # Each factory is centred on its own statistics despite a 50-unit offset.
    np.testing.assert_allclose(za.mean(axis=0), 0, atol=1e-5)
    np.testing.assert_allclose(zb.mean(axis=0), 0, atol=1e-5)


def test_unseen_condition_falls_back_to_pooled_stats():
    fleet = synthetic_fleet("a", 3, offset=0.0, seed=0)
    scaler = ConditionScaler.fit(fleet.train, ["s2"], per_condition=True)
    shifted = fleet.train.assign(setting1=42.0, setting2=0.84)  # condition 5, never seen
    assert np.isfinite(scaler.transform(shifted)).all()


def test_build_client_keeps_validation_engines_out_of_training():
    fleet = synthetic_fleet("a", 10, offset=0.0, seed=0)
    client = build_client(
        fleet,
        ["s2", "s3"],
        window=10,
        max_rul=125,
        val_fraction=0.2,
        condition_norm=True,
        rng=np.random.default_rng(0),
    )
    assert set(client.train.groups).isdisjoint(client.val.groups)
    assert client.meta["val_engines"] == 2
    assert client.test.x.shape == (10, 10, 2)  # one last window per test engine
    np.testing.assert_array_equal(client.test.y, 25.0)


def test_sensor_vote_drops_constant_and_keeps_degradation_signal():
    votes = [
        local_sensor_vote(synthetic_fleet(n, 8, 0.0, i).train, 125) for i, n in enumerate("abc")
    ]
    assert all(v["s2"] for v in votes)
    assert not any(v["s1"] for v in votes)
    assert "s2" in aggregate_votes(votes) and "s1" not in aggregate_votes(votes)


def test_split_partition_is_disjoint_and_complete():
    fleets = [synthetic_fleet("a", 8, 0.0, 0)]
    parts = split_fleets(fleets, 4, np.random.default_rng(0))
    units = [set(p.train["unit"].unique()) for p in parts]
    assert sum(len(u) for u in units) == 8
    assert set().union(*units) == set(fleets[0].train["unit"].unique())


def test_dirichlet_heterogeneity_orders_with_alpha():
    a = synthetic_fleet("a", 30, 0.0, 0)
    b = synthetic_fleet("b", 30, 0.0, 1)
    b.train["source"], b.test["source"], b.sources = "FD002", "FD002", ("FD002",)
    b.train["unit"] += 10_000
    b.test["unit"] += 10_000
    b.test_rul.index += 10_000
    rng = np.random.default_rng(0)
    skewed = heterogeneity_index(
        dirichlet_fleets([a, b], 3, 0.05, rng, min_engines=1), ["FD001", "FD002"]
    )
    iid = heterogeneity_index(
        dirichlet_fleets([a, b], 3, 1000.0, rng, min_engines=1), ["FD001", "FD002"]
    )
    assert skewed > iid
    assert heterogeneity_index([a, b], ["FD001", "FD002"]) == 1.0
