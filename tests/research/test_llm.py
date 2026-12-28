"""Tests for the LLM client: option-probability extraction and the stub used by system tests."""
import math

import pytest

from src.research.llm import StubLLM, option_probs_from_top_logprobs


def test_option_probs_renormalised_over_labels_only():
    top = [
        {"token": "B", "logprob": math.log(0.6)},
        {"token": "A", "logprob": math.log(0.2)},
        {"token": "The", "logprob": math.log(0.1)},  # not a label: ignored
    ]
    p = option_probs_from_top_logprobs(top, ["A", "B", "C", "D"])
    assert pytest.approx(sum(p.values())) == 1.0
    assert pytest.approx(p["B"], rel=1e-6) == 0.75
    assert pytest.approx(p["A"], rel=1e-6) == 0.25
    assert p["C"] == 0.0


def test_option_probs_handles_case_and_whitespace_variants():
    top = [{"token": " b", "logprob": math.log(0.5)}, {"token": "B", "logprob": math.log(0.25)}]
    p = option_probs_from_top_logprobs(top, ["A", "B"])
    assert pytest.approx(p["B"]) == 1.0


def test_option_probs_uniform_when_no_label_visible():
    p = option_probs_from_top_logprobs([{"token": "The", "logprob": -0.1}], ["A", "B", "C", "D"])
    assert p == {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}


def test_stub_llm_records_calls_and_returns_scripted_choice():
    llm = StubLLM(choices=["C"], generations=["hello"])
    r = llm.choose("sys", "user", ["A", "B", "C", "D"])
    assert r.probs["C"] > 0.9
    g = llm.generate("sys", "user", max_tokens=5)
    assert g.text == "hello"
    assert len(llm.calls) == 2
    assert r.prompt_tokens > 0
