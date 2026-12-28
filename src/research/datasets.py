"""Benchmark loaders (JSONL exported by scripts/research/download_data.py) and sampling."""
from __future__ import annotations

import json
import random
from typing import Iterable

from src.research.types import Item

_LETTERS = ["A", "B", "C", "D"]


def _read(path: str) -> Iterable[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _maybe_json(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def load_medqa(path: str) -> list[Item]:
    items = []
    for i, r in enumerate(_read(path)):
        opts = _maybe_json(r["options"])
        items.append(Item(id=f"medqa-{i}", question=r["question"], options=dict(opts),
                          answer=r["answer_idx"], benchmark="medqa"))
    return items


def load_medmcqa(path: str) -> list[Item]:
    items = []
    for r in _read(path):
        opts = {"A": r["opa"], "B": r["opb"], "C": r["opc"], "D": r["opd"]}
        items.append(Item(id=f"medmcqa-{r['id']}", question=r["question"], options=opts,
                          answer=_LETTERS[int(r["cop"])], benchmark="medmcqa"))
    return items


def load_pubmedqa(path: str) -> list[Item]:
    items = []
    for r in _read(path):
        ctx = _maybe_json(r["context"])
        passages = ctx["contexts"] if isinstance(ctx, dict) else []
        items.append(Item(id=f"pubmedqa-{r['pubid']}", question=r["question"],
                          options={"yes": "yes", "no": "no", "maybe": "maybe"},
                          answer=r["final_decision"], context="\n".join(passages),
                          benchmark="pubmedqa"))
    return items


def sample_items(items: list[Item], n: int, seed: int) -> list[Item]:
    """Deterministic uniform sample without replacement; returns all items if n >= len."""
    if n >= len(items):
        return list(items)
    rng = random.Random(seed)
    return rng.sample(items, n)
