"""Statistics for multi-seed comparisons (brief step 7)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats


def mean_ci(values: Sequence[float], confidence: float = 0.95) -> dict[str, float]:
    """Mean, sample std and a t-distribution confidence interval."""
    x = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(x) == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "lo": float("nan"),
            "hi": float("nan"),
            "n": 0,
        }
    mean = float(x.mean())
    if len(x) < 2:
        return {"mean": mean, "std": 0.0, "lo": mean, "hi": mean, "n": 1}
    std = float(x.std(ddof=1))
    half = float(stats.t.ppf(0.5 + confidence / 2, len(x) - 1) * std / np.sqrt(len(x)))
    return {"mean": mean, "std": std, "lo": mean - half, "hi": mean + half, "n": len(x)}


def paired_t(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided paired t-test across seeds (same seed = same data split/init)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2 or np.allclose(a, b):
        return 1.0
    return float(stats.ttest_rel(a, b).pvalue)


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> float:
    """Wilcoxon signed-rank on paired per-asset errors (more samples than seeds)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if np.allclose(a, b):
        return 1.0
    return float(stats.wilcoxon(a, b).pvalue)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjustment (controls family-wise error)."""
    names = sorted(pvalues, key=pvalues.get)
    m = len(names)
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(names):
        running = max(running, min(1.0, (m - rank) * pvalues[name]))
        adjusted[name] = running
    return adjusted
