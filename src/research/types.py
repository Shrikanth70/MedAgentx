"""Shared data types for the research evaluation stack."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Item:
    """One benchmark question. `answer` is a key of `options`."""

    id: str
    question: str
    options: dict[str, str]
    answer: str
    context: str = ""  # optional provided context (PubMedQA abstract)
    benchmark: str = ""


@dataclass
class Prediction:
    """What a system returns for one item. `choice` is None when the system abstains."""

    choice: str | None
    confidence: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    rounds: int = 0
    route: str = ""
    abstained: bool = False
    evidence_ids: list[str] = field(default_factory=list)
    option_probs: dict[str, float] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens
