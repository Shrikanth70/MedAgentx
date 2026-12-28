"""Imaging evaluation helpers: operating-point metrics and uncertainty-band deferral."""
from __future__ import annotations

from typing import Sequence

from src.research.stats import wilson_ci


def sens_spec(scores: Sequence[float], labels: Sequence[int], thr: float) -> dict:
    tp = sum(1 for s, y in zip(scores, labels) if y == 1 and s >= thr)
    fn = sum(1 for s, y in zip(scores, labels) if y == 1 and s < thr)
    tn = sum(1 for s, y in zip(scores, labels) if y == 0 and s < thr)
    fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= thr)
    pos, neg = tp + fn, tn + fp
    return {
        "tp": tp, "fn": fn, "tn": tn, "fp": fp,
        "sensitivity": tp / pos if pos else float("nan"),
        "specificity": tn / neg if neg else float("nan"),
        "sens_ci": wilson_ci(tp, pos), "spec_ci": wilson_ci(tn, neg),
    }


def youden_threshold(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Threshold maximising sensitivity + specificity - 1 (choose on a dev split only)."""
    best_thr, best_j = 0.5, -1.0
    for thr in sorted(set(scores)):
        r = sens_spec(scores, labels, thr)
        j = r["sensitivity"] + r["specificity"] - 1
        if j > best_j:
            best_j, best_thr = j, thr
    return best_thr


def abstain_band_metrics(scores: Sequence[float], labels: Sequence[int], thr: float, band: float) -> dict:
    """Fail-closed deferral: scores within +/-band of the threshold are sent to a human, not decided."""
    decided = [(s, y) for s, y in zip(scores, labels) if abs(s - thr) > band]
    correct = sum(1 for s, y in decided if (s >= thr) == (y == 1))
    n = len(scores)
    return {
        "coverage": len(decided) / n if n else float("nan"),
        "deferred": n - len(decided),
        "accuracy_decided": correct / len(decided) if decided else float("nan"),
    }
