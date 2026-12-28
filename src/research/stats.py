"""Metrics and statistical tests used in the paper. All functions are pure and tested."""
from __future__ import annotations

import math
import random
from typing import Sequence

from scipy.stats import binom


def ece(conf: Sequence[float], correct: Sequence[int], bins: int = 15) -> float:
    """Expected calibration error with equal-width bins over [0, 1]."""
    n = len(conf)
    if n == 0:
        return float("nan")
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo <= c < hi) or (b == bins - 1 and c == 1.0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            avg = sum(conf[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(acc - avg)
    return total


def brier(conf: Sequence[float], correct: Sequence[int]) -> float:
    return sum((c - y) ** 2 for c, y in zip(conf, correct)) / len(conf)


def auroc(score: Sequence[float], label: Sequence[int]) -> float:
    """Probability a random positive outranks a random negative (ties count 0.5). NaN if one class."""
    pos = [s for s, y in zip(score, label) if y == 1]
    neg = [s for s, y in zip(score, label) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for q in neg:
            wins += 1.0 if p > q else 0.5 if p == q else 0.0
    return wins / (len(pos) * len(neg))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b, c = discordant counts (A right/B wrong, A wrong/B right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * float(binom.cdf(k, n, 0.5)))


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def bootstrap_ci(values: Sequence[float], n_boot: int = 10000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    vals = list(values)
    n = len(vals)
    rng = random.Random(seed)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return (lo, hi)


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the original order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def selective_accuracy(conf: Sequence[float], correct: Sequence[int], coverage: float) -> float:
    """Accuracy on the top `coverage` fraction of items ranked by confidence (stable on ties)."""
    n = len(conf)
    k = max(1, int(round(coverage * n)))
    order = sorted(range(n), key=lambda i: -conf[i])[:k]
    return sum(correct[i] for i in order) / k


def aurc(conf: Sequence[float], correct: Sequence[int]) -> float:
    """Area under the risk-coverage curve (lower is better): mean risk of the top-k by confidence."""
    n = len(conf)
    order = sorted(range(n), key=lambda i: -conf[i])
    errors = 0
    total = 0.0
    for k, i in enumerate(order, start=1):
        errors += 1 - correct[i]
        total += errors / k
    return total / n
