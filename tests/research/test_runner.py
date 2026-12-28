"""Runner tests: per-item JSONL records, resume, and correct scoring (no always-1 accuracy)."""
import json

from src.research.llm import StubLLM
from src.research.runner import load_records, run_system
from src.research.systems import B0ClosedBook
from src.research.types import Item


def _items():
    return [
        Item(id="a", question="q1", options={"A": "x", "B": "y"}, answer="A", benchmark="medqa"),
        Item(id="b", question="q2", options={"A": "x", "B": "y"}, answer="B", benchmark="medqa"),
        Item(id="c", question="q3", options={"A": "x", "B": "y"}, answer="A", benchmark="medqa"),
    ]


def test_run_system_scores_correctly_and_writes_jsonl(tmp_path):
    out = str(tmp_path / "r.jsonl")
    sysm = B0ClosedBook(StubLLM(choices=["A"]))  # always answers A
    run_system(sysm, _items(), out, seed=1)
    recs = load_records(out)
    assert [r["item_id"] for r in recs] == ["a", "b", "c"]
    assert [r["correct"] for r in recs] == [1, 0, 1]  # NOT all ones
    r0 = recs[0]
    for key in ("system", "benchmark", "choice", "gold", "confidence", "prompt_tokens",
                "completion_tokens", "latency_s", "rounds", "route", "abstained", "seed"):
        assert key in r0


def test_run_system_resumes_without_recomputing(tmp_path):
    out = str(tmp_path / "r.jsonl")
    llm = StubLLM(choices=["A"])
    sysm = B0ClosedBook(llm)
    run_system(sysm, _items()[:2], out, seed=1)
    calls_before = len(llm.calls)
    run_system(sysm, _items(), out, seed=1)
    assert len(llm.calls) == calls_before + 1  # only item "c" was new
    assert len(load_records(out)) == 3


def test_run_system_records_errors_instead_of_crashing(tmp_path):
    class Boom(B0ClosedBook):
        def _answer(self, item):
            raise RuntimeError("server down")

    out = str(tmp_path / "r.jsonl")
    n = run_system(Boom(StubLLM()), _items(), out, seed=1, max_errors=10)
    assert n == 0  # nothing completed
    assert load_records(out) == []  # failed items are not written as results
