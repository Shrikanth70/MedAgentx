"""Analysis tests with hand-checkable records."""
import pytest

from src.research.analysis import paired_comparison, summarize_system


def _rec(i, correct, conf, abstained=False, tokens=100, lat=1.0, rounds=1):
    return {"item_id": f"i{i}", "correct": correct, "confidence": conf, "abstained": abstained,
            "prompt_tokens": tokens, "completion_tokens": 0, "latency_s": lat, "rounds": rounds}


def test_summarize_basic_metrics():
    recs = [_rec(0, 1, 0.9), _rec(1, 1, 0.8), _rec(2, 0, 0.7), _rec(3, 0, 0.1)]
    s = summarize_system(recs, n_boot=500, seed=0)
    assert s["n"] == 4
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["coverage"] == pytest.approx(1.0)
    assert s["auroc"] == pytest.approx(1.0)
    assert s["mean_tokens"] == pytest.approx(100.0)
    assert s["mean_rounds"] == pytest.approx(1.0)
    assert s["accuracy_ci"][0] <= 0.5 <= s["accuracy_ci"][1]
    assert s["brier"] == pytest.approx((0.01 + 0.04 + 0.49 + 0.01) / 4)


def test_summarize_handles_abstention():
    recs = [_rec(0, 1, 0.9), _rec(1, 0, 0.2, abstained=True), _rec(2, 1, 0.8), _rec(3, 0, 0.3, abstained=True)]
    s = summarize_system(recs, n_boot=200, seed=0)
    assert s["accuracy"] == pytest.approx(0.5)            # forced-answer accuracy over all items
    assert s["coverage"] == pytest.approx(0.5)
    assert s["accuracy_answered"] == pytest.approx(1.0)   # accuracy on the items it chose to answer


def test_paired_comparison_counts_discordant_pairs():
    a = [_rec(i, c, 0.5) for i, c in enumerate([1, 1, 1, 0, 0, 1])]
    b = [_rec(i, c, 0.5) for i, c in enumerate([0, 0, 1, 0, 1, 1])]
    r = paired_comparison(a, b)
    assert (r["a_only"], r["b_only"]) == (2, 1)
    assert r["n_paired"] == 6
    assert 0.0 < r["p_value"] <= 1.0
    assert r["delta_accuracy"] == pytest.approx((4 - 3) / 6)


def test_paired_comparison_only_uses_common_items():
    a = [_rec(i, 1, 0.5) for i in range(5)]
    b = [_rec(i, 0, 0.5) for i in range(3)]
    r = paired_comparison(a, b)
    assert r["n_paired"] == 3

