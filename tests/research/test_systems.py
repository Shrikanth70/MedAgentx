"""Control-flow tests for every system, using a scripted LLM and a tiny fake retriever."""
import pytest

from src.research.index import Hit
from src.research.llm import StubLLM
from src.research.systems import (
    ACMRConfig,
    ACMRSystem,
    B0ClosedBook,
    B1VectorRAG,
    B2MedicalRAG,
    B3HybridGraphRAG,
    B4CorrectiveRAG,
    B5AdaptiveRAG,
    B7FixedMultiAgent,
    build_prompt,
)
from src.research.types import Item


class FakeRetriever:
    """Returns the same hits every call and records queries. Scores are configurable."""

    def __init__(self, score=0.8, n=5):
        self.score = score
        self.n = n
        self.queries = []

    def search(self, query, k=5):
        self.queries.append(query)
        return [Hit(f"book_{i}", self.score - 0.01 * i, f"evidence text {i} about the topic") for i in range(min(k, self.n))]

    def neighbors(self, doc_id, query=""):
        book, i = doc_id.rsplit("_", 1)
        return [Hit(f"{book}_nb{i}", self.score - 0.1, f"neighbour of {doc_id}")]


ITEM = Item(id="t1", question="Which drug?", options={"A": "aspirin", "B": "heparin", "C": "warfarin", "D": "insulin"},
            answer="B", benchmark="medqa")
PUB = Item(id="p1", question="Does X help?", options={"yes": "yes", "no": "no", "maybe": "maybe"},
           answer="yes", context="abstract text", benchmark="pubmedqa")


def test_build_prompt_lettered_and_maps_yes_no_maybe():
    text, letters, to_label = build_prompt(ITEM)
    assert "A) aspirin" in text and letters == ["A", "B", "C", "D"] and to_label["B"] == "B"
    text, letters, to_label = build_prompt(PUB)
    assert "abstract text" in text and to_label == {"A": "yes", "B": "no", "C": "maybe"}


def test_b0_uses_no_retrieval_and_reports_probability_as_confidence():
    llm = StubLLM(choices=["B"], sharpness=0.9)
    p = B0ClosedBook(llm).answer(ITEM)
    assert p.choice == "B" and p.rounds == 0 and p.confidence == pytest.approx(0.9)
    assert p.prompt_tokens > 0


def test_b1_retrieves_once_and_puts_evidence_in_prompt():
    r = FakeRetriever()
    llm = StubLLM(choices=["A"])
    p = B1VectorRAG(llm, r, k=3).answer(ITEM)
    assert p.rounds == 1 and len(r.queries) == 1
    assert "evidence text 0" in llm.calls[0][2]
    assert len(p.evidence_ids) == 3


def test_b2_filters_low_relevance_chunks():
    r = FakeRetriever(score=0.40)  # below the relevance floor
    llm = StubLLM(choices=["A"])
    p = B2MedicalRAG(llm, r, k=5, min_score=0.5).answer(ITEM)
    assert p.evidence_ids == []
    assert "evidence text" not in llm.calls[0][2]


def test_b3_adds_neighbour_chunks():
    r = FakeRetriever()
    p = B3HybridGraphRAG(StubLLM(choices=["A"]), r, k=2).answer(ITEM)
    assert any(e.startswith("nbr:") for e in p.evidence_ids)


def test_b4_rewrites_query_only_when_retrieval_is_poor():
    good = FakeRetriever(score=0.9)
    B4CorrectiveRAG(StubLLM(choices=["A"], generations=["rewritten query"]), good, low=0.6).answer(ITEM)
    assert len(good.queries) == 1
    bad = FakeRetriever(score=0.3)
    p = B4CorrectiveRAG(StubLLM(choices=["A"], generations=["rewritten query"]), bad, low=0.6).answer(ITEM)
    assert len(bad.queries) == 2 and "rewritten query" in bad.queries[1] and p.rounds == 2


def test_b5_routes_by_classifier_choice():
    # classifier answers A -> no retrieval
    r = FakeRetriever()
    p = B5AdaptiveRAG(StubLLM(choices=["A", "B"]), r).answer(ITEM)
    assert p.rounds == 0 and len(r.queries) == 0
    # classifier answers B -> single retrieval
    r = FakeRetriever()
    p = B5AdaptiveRAG(StubLLM(choices=["B", "B"]), r).answer(ITEM)
    assert p.rounds == 1 and len(r.queries) == 1
    # classifier answers C -> multi-step (two retrievals)
    r = FakeRetriever()
    p = B5AdaptiveRAG(StubLLM(choices=["C", "B"], generations=["follow-up"]), r).answer(ITEM)
    assert p.rounds == 2 and len(r.queries) == 2


def test_b7_always_runs_fixed_rounds():
    r = FakeRetriever(score=0.95)
    p = B7FixedMultiAgent(StubLLM(choices=["B"], generations=["sub query"]), r, rounds=2).answer(ITEM)
    assert p.rounds == 2 and len(r.queries) == 2


def _acmr(llm, retr, **cfg):
    return ACMRSystem(llm, retr, ACMRConfig(**cfg))


def test_acmr_stops_early_when_confident():
    r = FakeRetriever(score=0.9)
    llm = StubLLM(choices=["B", "B", "A"], sharpness=0.99)  # closed-book, RAG answer, verifier says supported
    p = _acmr(llm, r).answer(ITEM)
    assert p.rounds == 1 and p.route.startswith("STOP")
    assert "c_total" in p.meta


def test_acmr_no_early_stop_ablation_runs_max_rounds():
    r = FakeRetriever(score=0.9)
    p = _acmr(StubLLM(choices=["B", "B", "A"], sharpness=0.99), r, early_stop=False, max_rounds=2).answer(ITEM)
    assert p.rounds == 2


def test_acmr_abstains_when_evidence_is_irrelevant():
    r = FakeRetriever(score=0.2)
    p = _acmr(StubLLM(choices=["B"], sharpness=0.5), r).answer(ITEM)
    assert p.abstained is True and p.route == "HARD_ABSTENTION"
    assert p.choice == "B"  # best guess is still recorded


def test_acmr_hard_gate_ablation_never_abstains():
    r = FakeRetriever(score=0.2)
    p = _acmr(StubLLM(choices=["B"], sharpness=0.5), r, hard_gate=False).answer(ITEM)
    assert p.abstained is False


def test_acmr_ablation_flags_change_confidence():
    base = _acmr(StubLLM(choices=["B"], sharpness=0.9), FakeRetriever(score=0.75)).answer(ITEM).meta["c_total"]
    no_graph = _acmr(StubLLM(choices=["B"], sharpness=0.9), FakeRetriever(score=0.75), use_graph=False).answer(ITEM).meta["c_total"]
    assert base != no_graph


def test_acmr_probe_mode_records_both_rounds_even_when_router_would_stop_or_abstain():
    # evidence irrelevant -> router abstains in round 1, but probe mode still collects round 2
    r = FakeRetriever(score=0.2)
    p = _acmr(StubLLM(choices=["B"], sharpness=0.5), r, force_rounds=2).answer(ITEM)
    assert p.rounds == 2 and len(p.meta["trace"]) == 2
    assert all("choice" in t for t in p.meta["trace"])
    # confident case also continues
    r = FakeRetriever(score=0.9)
    p = _acmr(StubLLM(choices=["B", "B", "A"], sharpness=0.99), r, force_rounds=2).answer(ITEM)
    assert p.rounds == 2
