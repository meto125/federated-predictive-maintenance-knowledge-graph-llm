"""Ways of turning C-MAPSS sources into simulated factories.

* ``natural``   one factory per sub-dataset (FD001, FD002, FD003): maximal skew in
                operating conditions and fault modes.
* ``split``     each source is cut into ``k`` factories by engine: more, smaller,
                still source-homogeneous sites (varies the number of factories).
* ``dirichlet`` engines of every source are spread over ``n`` factories with
                proportions ~ Dir(alpha): alpha -> 0 is one-source-per-site
                (non-IID), alpha -> inf is uniform mixing (IID).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .cmapss import RawFleet


def _subset(fleet: RawFleet, name: str, train_units, test_units) -> RawFleet:
    return RawFleet(
        name=name,
        train=fleet.train[fleet.train["unit"].isin(train_units)],
        test=fleet.test[fleet.test["unit"].isin(test_units)],
        test_rul=fleet.test_rul.loc[sorted(test_units)],
        sources=fleet.sources,
    )


def split_fleets(
    fleets: Sequence[RawFleet], parts: int, rng: np.random.Generator
) -> list[RawFleet]:
    """Cut every source into ``parts`` factories with disjoint engines."""
    out: list[RawFleet] = []
    for fleet in fleets:
        train_chunks = np.array_split(rng.permutation(fleet.train["unit"].unique()), parts)
        test_chunks = np.array_split(rng.permutation(fleet.test["unit"].unique()), parts)
        for index, (train_units, test_units) in enumerate(
            zip(train_chunks, test_chunks, strict=True)
        ):
            out.append(_subset(fleet, f"{fleet.name}-{index + 1}", train_units, test_units))
    return out


def dirichlet_fleets(
    fleets: Sequence[RawFleet],
    n_clients: int,
    alpha: float,
    rng: np.random.Generator,
    min_engines: int = 5,
) -> list[RawFleet]:
    """Spread each source's engines over ``n_clients`` with Dir(alpha) proportions."""
    for _ in range(100):
        assignment_train: list[list[int]] = [[] for _ in range(n_clients)]
        assignment_test: list[list[int]] = [[] for _ in range(n_clients)]
        for fleet in fleets:
            proportions = rng.dirichlet(np.full(n_clients, alpha))
            for units, target in (
                (fleet.train["unit"].unique(), assignment_train),
                (fleet.test["unit"].unique(), assignment_test),
            ):
                owners = rng.choice(n_clients, size=len(units), p=proportions)
                for unit, owner in zip(units, owners, strict=True):
                    target[owner].append(int(unit))
        if all(len(a) >= min_engines for a in assignment_train + assignment_test):
            break
    else:
        raise RuntimeError("Could not draw a Dirichlet partition with enough engines per client")

    train = pd.concat([f.train for f in fleets])
    test = pd.concat([f.test for f in fleets])
    test_rul = pd.concat([f.test_rul for f in fleets])
    out = []
    for index in range(n_clients):
        sources = tuple(
            sorted(train[train["unit"].isin(assignment_train[index])]["source"].unique())
        )
        pooled = RawFleet(f"client{index + 1}", train, test, test_rul, sources)
        out.append(_subset(pooled, pooled.name, assignment_train[index], assignment_test[index]))
    return out


def source_mixture(fleet: RawFleet, sources: Sequence[str]) -> np.ndarray:
    """Fraction of a factory's training engines coming from each source."""
    per_unit = fleet.train.drop_duplicates("unit")["source"].value_counts()
    counts = np.array([per_unit.get(s, 0) for s in sources], dtype=np.float64)
    return counts / counts.sum()


def heterogeneity_index(fleets: Sequence[RawFleet], sources: Sequence[str]) -> float:
    """Mean pairwise Jensen-Shannon divergence (base 2, in [0, 1]) between the
    factories' source mixtures: 0 = identical (IID) sites, 1 = disjoint sources."""
    mixtures = [source_mixture(f, sources) for f in fleets]

    def js(p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)

        def kl(a: np.ndarray, b: np.ndarray) -> float:
            mask = a > 0
            return float((a[mask] * np.log2(a[mask] / b[mask])).sum())

        return 0.5 * kl(p, m) + 0.5 * kl(q, m)

    pairs = [js(a, b) for i, a in enumerate(mixtures) for b in mixtures[i + 1 :]]
    return float(np.mean(pairs)) if pairs else 0.0
