"""Aggregate per-item run records into the metrics reported in the paper."""
from __future__ import annotations

import statistics
from typing import Sequence

from src.research.stats import (
    aurc,
    auroc,
    bootstrap_ci,
    brier,
    ece,
    mcnemar_exact,
    selective_accuracy,
)


def summarize_system(recs: Sequence[dict], n_boot: int = 10000, seed: int = 0) -> dict:
    n = len(recs)
    correct = [r["correct"] for r in recs]
    conf = [r["confidence"] for r in recs]
    answered = [r for r in recs if not r["abstained"]]
    tokens = [r["prompt_tokens"] + r["completion_tokens"] for r in recs]
    return {
        "n": n,
        "accuracy": sum(correct) / n,
        "accuracy_ci": bootstrap_ci(correct, n_boot=n_boot, seed=seed),
        "coverage": len(answered) / n,
        "accuracy_answered": (sum(r["correct"] for r in answered) / len(answered)) if answered else float("nan"),
        "ece": ece(conf, correct),
        "brier": brier(conf, correct),
        "auroc": auroc(conf, correct),
        "aurc": aurc(conf, correct),
        "sel_acc_at_50": selective_accuracy(conf, correct, 0.5),
        "mean_tokens": statistics.fmean(tokens),
        "mean_latency_s": statistics.fmean(r["latency_s"] for r in recs),
        "mean_rounds": statistics.fmean(r["rounds"] for r in recs),
    }


def paired_comparison(a: Sequence[dict], b: Sequence[dict], n_boot: int = 10000, seed: int = 0) -> dict:
    """System A vs B on the items both completed: discordant counts, exact McNemar p, accuracy delta CI."""
    bm = {r["item_id"]: r for r in b}
    pairs = [(r["correct"], bm[r["item_id"]]["correct"]) for r in a if r["item_id"] in bm]
    a_only = sum(1 for x, y in pairs if x == 1 and y == 0)
    b_only = sum(1 for x, y in pairs if x == 0 and y == 1)
    diffs = [x - y for x, y in pairs]
    return {
        "n_paired": len(pairs),
        "a_only": a_only,
        "b_only": b_only,
        "delta_accuracy": sum(diffs) / len(diffs) if diffs else float("nan"),
        "delta_ci": bootstrap_ci(diffs, n_boot=n_boot, seed=seed) if diffs else (float("nan"), float("nan")),
        "p_value": mcnemar_exact(a_only, b_only),
    }

