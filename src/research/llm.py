"""LLM access for the research stack: a llama.cpp server client and a scripted stub for tests."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx


@dataclass
class ChoiceResult:
    probs: dict[str, float]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


@dataclass
class GenResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class LLM(Protocol):
    def choose(self, system: str, user: str, labels: list[str]) -> ChoiceResult: ...
    def generate(self, system: str, user: str, max_tokens: int = 128) -> GenResult: ...


def option_probs_from_top_logprobs(top: list[dict], labels: list[str]) -> dict[str, float]:
    """Probability of each label from first-token top-logprobs, renormalised over the labels.

    Tokens match a label after stripping whitespace and ignoring case. If several tokens map to
    one label (e.g. 'B' and ' b') their probabilities add. If no label is visible, return uniform.
    """
    mass = {lab: 0.0 for lab in labels}
    for entry in top:
        tok = entry["token"].strip().upper()
        for lab in labels:
            if tok == lab.upper():
                mass[lab] += math.exp(entry["logprob"])
                break
    total = sum(mass.values())
    if total <= 0.0:
        return {lab: 1.0 / len(labels) for lab in labels}
    return {lab: m / total for lab, m in mass.items()}


class LlamaServerLLM:
    """OpenAI-compatible llama.cpp server (llama-server). Deterministic: temperature 0."""

    def __init__(self, base_url: str = "http://127.0.0.1:8081", timeout: float = 900.0,
                 model_name: str = "qwen2.5-3b-instruct-q4_k_m"):
        self.base_url = base_url
        self.timeout = timeout
        self.model_name = model_name

    def _post(self, payload: dict) -> tuple[dict, float]:
        payload = {"temperature": 0, "seed": 42, "cache_prompt": False, **payload}
        t0 = time.perf_counter()
        r = httpx.post(f"{self.base_url}/v1/chat/completions", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json(), time.perf_counter() - t0

    @staticmethod
    def _messages(system: str, user: str) -> list[dict]:
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": user})
        return msgs

    def choose(self, system: str, user: str, labels: list[str]) -> ChoiceResult:
        data, dt = self._post({"messages": self._messages(system, user), "max_tokens": 1,
                               "logprobs": True, "top_logprobs": 20})
        content = data["choices"][0]["logprobs"]["content"]
        top = content[0]["top_logprobs"] if content else []
        u = data["usage"]
        return ChoiceResult(option_probs_from_top_logprobs(top, labels),
                            u["prompt_tokens"], u["completion_tokens"], dt)

    def generate(self, system: str, user: str, max_tokens: int = 128) -> GenResult:
        data, dt = self._post({"messages": self._messages(system, user), "max_tokens": max_tokens})
        u = data["usage"]
        return GenResult(data["choices"][0]["message"]["content"].strip(),
                         u["prompt_tokens"], u["completion_tokens"], dt)


@dataclass
class StubLLM:
    """Scripted LLM for unit tests. `choices` and `generations` are consumed in order (last repeats)."""

    choices: list[str] = field(default_factory=lambda: ["A"])
    generations: list[str] = field(default_factory=lambda: ["stub"])
    sharpness: float = 0.95
    calls: list[tuple[str, str, str]] = field(default_factory=list)
    _ci: int = 0
    _gi: int = 0

    def choose(self, system: str, user: str, labels: list[str]) -> ChoiceResult:
        pick = self.choices[min(self._ci, len(self.choices) - 1)]
        self._ci += 1
        self.calls.append(("choose", system, user))
        if pick not in labels:
            probs = {lab: 1.0 / len(labels) for lab in labels}
        else:
            rest = (1.0 - self.sharpness) / max(1, len(labels) - 1)
            probs = {lab: (self.sharpness if lab == pick else rest) for lab in labels}
        return ChoiceResult(probs, max(1, len((system + user).split())), 1, 0.0)

    def generate(self, system: str, user: str, max_tokens: int = 128) -> GenResult:
        text = self.generations[min(self._gi, len(self.generations) - 1)]
        self._gi += 1
        self.calls.append(("generate", system, user))
        return GenResult(text, max(1, len((system + user).split())), max(1, len(text.split())), 0.0)
