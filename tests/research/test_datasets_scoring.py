"""Tests for research item types, dataset loaders, deterministic sampling and answer scoring."""
import json

import pytest

from src.research.datasets import (
    load_medmcqa,
    load_medqa,
    load_pubmedqa,
    sample_items,
)
from src.research.scoring import is_correct, parse_choice
from src.research.types import Item


def _write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return str(p)


def test_parse_choice_letter_forms():
    assert parse_choice("B", ["A", "B", "C", "D"]) == "B"
    assert parse_choice("  c) the answer", ["A", "B", "C", "D"]) == "C"
    assert parse_choice("Answer: D", ["A", "B", "C", "D"]) == "D"
    assert parse_choice("I am not sure", ["A", "B", "C", "D"]) is None
    assert parse_choice("", ["A", "B", "C", "D"]) is None


def test_parse_choice_yes_no_maybe():
    assert parse_choice("Yes, because...", ["yes", "no", "maybe"]) == "yes"
    assert parse_choice("MAYBE", ["yes", "no", "maybe"]) == "maybe"
    assert parse_choice("unclear", ["yes", "no", "maybe"]) is None


def test_is_correct_is_not_always_one():
    """Regression: the old runner returned 1 on both branches of its conditional."""
    item = Item(id="x", question="q", options={"A": "a", "B": "b"}, answer="A")
    assert is_correct(item, "A") == 1
    assert is_correct(item, "B") == 0
    assert is_correct(item, None) == 0  # abstention is not a correct answer


def test_load_medqa(tmp_path):
    row = {
        "question": "Q?",
        "answer": "foo",
        "options": {"A": "foo", "B": "bar", "C": "baz", "D": "qux"},
        "answer_idx": "A",
    }
    items = load_medqa(_write(tmp_path, "m.jsonl", [row]))
    assert items[0].answer == "A"
    assert items[0].options["B"] == "bar"
    assert items[0].id == "medqa-0"


def test_load_medmcqa_maps_cop_index_to_letter(tmp_path):
    row = {"id": "u1", "question": "Q?", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 2}
    items = load_medmcqa(_write(tmp_path, "mc.jsonl", [row]))
    assert items[0].answer == "C"
    assert items[0].id == "medmcqa-u1"


def test_load_pubmedqa_keeps_context_and_label(tmp_path):
    row = {
        "pubid": 7,
        "question": "Does X help?",
        "context": {"contexts": ["c1", "c2"], "labels": ["BACKGROUND", "RESULTS"]},
        "final_decision": "maybe",
    }
    items = load_pubmedqa(_write(tmp_path, "p.jsonl", [row]))
    assert items[0].answer == "maybe"
    assert set(items[0].options) == {"yes", "no", "maybe"}
    assert "c1" in items[0].context and "c2" in items[0].context


def test_sample_items_is_deterministic_and_seed_dependent():
    items = [Item(id=str(i), question="q", options={"A": "a"}, answer="A") for i in range(100)]
    a = sample_items(items, 10, seed=1)
    b = sample_items(items, 10, seed=1)
    c = sample_items(items, 10, seed=2)
    assert [i.id for i in a] == [i.id for i in b]
    assert [i.id for i in a] != [i.id for i in c]
    assert len({i.id for i in a}) == 10


def test_sample_items_caps_at_population():
    items = [Item(id=str(i), question="q", options={"A": "a"}, answer="A") for i in range(5)]
    assert len(sample_items(items, 50, seed=0)) == 5


def test_sample_prefix_stable_when_n_grows():
    """Extending a run from n to a larger n must keep the first n items, so finished work is reused.

    Holds for the pool sizes used here (900 to 4183 items) while n stays below about 340.
    """
    items = [Item(id=f"i{k}", question="q", options={"A": "a", "B": "b"}, answer="A") for k in range(1273)]
    small = [it.id for it in sample_items(items, 20, 42)]
    for n in (40, 100, 300):
        assert [it.id for it in sample_items(items, n, 42)][:20] == small
