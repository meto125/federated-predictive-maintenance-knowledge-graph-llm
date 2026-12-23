from __future__ import annotations

import math

import numpy as np
import pytest

from fedkg_maint.eval.metrics import best_f1_threshold, classification_metrics, nasa_score, rmse
from fedkg_maint.eval.stats import holm, mean_ci, paired_t


def test_nasa_score_is_asymmetric():
    assert nasa_score([50], [50]) == 0.0
    assert nasa_score([50], [60]) == pytest.approx(math.e - 1)  # late by 10 -> exp(10/10)-1
    assert nasa_score([50], [37]) == pytest.approx(math.e - 1)  # early by 13 -> exp(13/13)-1
    assert nasa_score([50], [70]) > nasa_score([50], [30])  # late is worse than early


def test_rmse():
    assert rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))


def test_best_threshold_separates_classes():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert 0.3 < best_f1_threshold(y, score) <= 0.8


def test_classification_metrics_any_failure():
    y = np.array([[0, 0], [1, 0], [0, 1], [0, 0]], dtype=np.float32)
    p = np.array([[0.1, 0.1], [0.9, 0.2], [0.2, 0.7], [0.3, 0.1]])
    metrics = classification_metrics(y, p, threshold=0.5)
    assert metrics["f1"] == 1.0 and metrics["pr_auc"] == 1.0
    assert metrics["positive_rate"] == 0.5


def test_holm_adjustment():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_mean_ci_and_paired_t():
    ci = mean_ci([1.0, 2.0, 3.0])
    assert ci["mean"] == 2.0 and ci["lo"] < 2.0 < ci["hi"]
    assert paired_t([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert paired_t([1, 2, 3, 4, 5], [2.1, 3.0, 4.2, 4.9, 6.1]) < 0.05
