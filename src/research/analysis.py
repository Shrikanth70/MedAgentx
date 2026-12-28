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


def replay_policy(probe_records: Sequence[dict], high: float, low: float, min_s_rel: float = 0.5,
                  min_v_agree: float = 0.5) -> list[dict]:
    """Replay the ACMR stop/abstain policy offline on probe-mode records (two rounds recorded per item).

    Mirrors the router order: abstain if relevance < min_s_rel or C_total < low; stop if C_total >= high
    and the verifier found no gap; otherwise retrieve once more. The last available round always stops.
    Used on the dev split only, to choose (high, low) without re-running the language model.
    """
    out = []
    for rec in probe_records:
        trace = rec['meta']['trace']
        for k, t in enumerate(trace):
            last = k == len(trace) - 1
            abstain = t['s_rel'] < min_s_rel or t['c_total'] < low
            stop = t['c_total'] >= high and t['v_agree'] >= min_v_agree
            if abstain or stop or last:
                out.append({'item_id': rec['item_id'], 'abstained': bool(abstain), 'rounds': k + 1,
                            'correct': int(t['choice'] == rec['gold']), 'confidence': t['c_total']})
                break
    return out
