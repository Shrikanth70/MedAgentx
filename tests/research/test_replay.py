"""Offline router replay must reproduce online ACMR execution exactly."""
import pytest

from src.research.llm import StubLLM
from src.research.replay import ABLATION_FLAGS, replay_acmr
from src.research.systems import ACMRConfig, ACMRSystem
from tests.research.test_systems import ITEM, FakeRetriever

SCENARIOS = [
    # (retriever score, scripted choices, sharpness)
    (0.90, ["B", "B", "A"], 0.99),   # confident: stops in round 1
    (0.75, ["B", "C", "B"], 0.60),   # moderate: goes to round 2
    (0.20, ["B"], 0.50),             # irrelevant evidence: abstains
    (0.70, ["A", "B", "B"], 0.70),   # reasoner disagrees with closed-book answer
]


@pytest.mark.parametrize("score,choices,sharp", SCENARIOS)
def test_replay_equals_online_run(score, choices, sharp):
    online = ACMRSystem(StubLLM(choices=list(choices), sharpness=sharp), FakeRetriever(score=score)).answer(ITEM)
    probe = ACMRSystem(StubLLM(choices=list(choices), sharpness=sharp), FakeRetriever(score=score),
                       ACMRConfig(force_rounds=2)).answer(ITEM)
    rec = {"item_id": ITEM.id, "gold": ITEM.answer, "meta": probe.meta,
           "prompt_tokens": probe.prompt_tokens, "completion_tokens": probe.completion_tokens}
    r = replay_acmr(rec, ACMRConfig())
    assert r["rounds"] == online.rounds
    assert r["choice"] == online.choice
    assert r["abstained"] == online.abstained
    assert r["confidence"] == pytest.approx(online.confidence)
    assert r["route"] == online.route
    assert r["total_tokens"] == online.prompt_tokens + online.completion_tokens


def test_no_early_stop_replay_runs_second_round():
    probe = ACMRSystem(StubLLM(choices=["B", "B", "A"], sharpness=0.99), FakeRetriever(score=0.9),
                       ACMRConfig(force_rounds=2)).answer(ITEM)
    rec = {"item_id": ITEM.id, "gold": ITEM.answer, "meta": probe.meta}
    assert replay_acmr(rec, ACMRConfig())["rounds"] == 1
    assert replay_acmr(rec, ACMRConfig(early_stop=False))["rounds"] == 2


def test_no_gate_replay_never_abstains():
    probe = ACMRSystem(StubLLM(choices=["B"], sharpness=0.5), FakeRetriever(score=0.2),
                       ACMRConfig(force_rounds=2)).answer(ITEM)
    rec = {"item_id": ITEM.id, "gold": ITEM.answer, "meta": probe.meta}
    assert replay_acmr(rec, ACMRConfig())["abstained"] is True
    assert replay_acmr(rec, ACMRConfig(hard_gate=False))["abstained"] is False


def test_no_verifier_replay_removes_verifier_tokens_and_signal():
    probe = ACMRSystem(StubLLM(choices=["B", "B", "A"], sharpness=0.99), FakeRetriever(score=0.9),
                       ACMRConfig(force_rounds=2)).answer(ITEM)
    rec = {"item_id": ITEM.id, "gold": ITEM.answer, "meta": probe.meta}
    full = replay_acmr(rec, ACMRConfig())
    nov = replay_acmr(rec, ACMRConfig(use_verifier=False))
    assert nov["total_tokens"] < full["total_tokens"]
    assert nov["confidence"] != full["confidence"]


def test_ablation_flags_cover_all_switches():
    assert set(ABLATION_FLAGS) == {"no_srel", "no_graph", "no_contra", "no_verifier", "no_gate", "no_early_stop"}
