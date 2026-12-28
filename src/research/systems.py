"""Systems under comparison: baselines B0-B5, B7 and MedAgentX-ACMR.

Every system answers a multiple-choice item and returns a `Prediction` with real token counts.
Confidence for baselines is the model's own answer probability. ACMR confidence is the composite
C_total from `src.orchestrator.confidence`, computed here from measured signals.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol

from config.settings import settings
from src.orchestrator.confidence import ConfidenceCalculator
from src.orchestrator.router import ACMRRouter
from src.research.index import Hit
from src.research.llm import LLM
from src.research.types import Item, Prediction

SYSTEM_PROMPT = "You are an expert physician answering a medical exam question. Reply with only the letter of the best option."
VERIFIER_PROMPT = "You are a careful medical fact-checker. Reply with only A or B."
CLASSIFIER_PROMPT = "You triage medical questions by difficulty. Reply with only A, B or C."
MAX_CHUNK_CHARS = 400
ABSTAIN_ACTIONS = {"HARD_ABSTENTION", "ABSTAIN_INSUFFICIENT_EVIDENCE", "SAFETY_CONSTRAINT"}


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...
    def neighbors(self, doc_id: str, query: str = "") -> list[Hit]: ...


def build_prompt(item: Item) -> tuple[str, list[str], dict[str, str]]:
    """Return (question text with lettered options, letters, letter -> gold-label map)."""
    keys = list(item.options)
    letters = [chr(ord("A") + i) for i in range(len(keys))]
    to_label = dict(zip(letters, keys))
    lines = []
    if item.context:
        lines.append(f"Context:\n{item.context}\n")
    lines.append(f"Question: {item.question}")
    lines.append("Options:")
    lines += [f"{l}) {item.options[k]}" for l, k in zip(letters, keys)]
    return "\n".join(lines), letters, to_label


def _evidence_block(hits: list[Hit], tag: str = "") -> str:
    return "\n".join(f"[{tag}{i + 1}] {h.text[:MAX_CHUNK_CHARS]}" for i, h in enumerate(hits))


def _with_evidence(question_text: str, hits: list[Hit]) -> str:
    if not hits:
        return question_text
    return f"Reference material:\n{_evidence_block(hits)}\n\n{question_text}\nAnswer:"


def _retrieval_query(item: Item, with_options: bool = False) -> str:
    q = item.question if not item.context else f"{item.question}"
    if with_options:
        q += " " + " ".join(item.options.values())
    return q


class _Meter:
    """Accumulates tokens across LLM calls."""

    def __init__(self):
        self.prompt = 0
        self.completion = 0

    def add(self, r) -> None:
        self.prompt += r.prompt_tokens
        self.completion += r.completion_tokens


class System:
    system_id = "BASE"

    def __init__(self, llm: LLM):
        self.llm = llm

    def answer(self, item: Item) -> Prediction:
        t0 = time.perf_counter()
        pred = self._answer(item)
        pred.latency_s = time.perf_counter() - t0
        return pred

    def _answer(self, item: Item) -> Prediction:  # pragma: no cover - abstract
        raise NotImplementedError

    @staticmethod
    def _finish(meter: _Meter, probs: dict[str, float], to_label: dict[str, str], rounds: int,
                route: str = "", evidence: list[str] | None = None, confidence: float | None = None,
                abstained: bool = False, meta: dict | None = None) -> Prediction:
        letter = max(probs, key=probs.get)
        return Prediction(
            choice=to_label[letter],
            confidence=probs[letter] if confidence is None else confidence,
            prompt_tokens=meter.prompt, completion_tokens=meter.completion, rounds=rounds,
            route=route, evidence_ids=evidence or [], abstained=abstained,
            option_probs={to_label[l]: p for l, p in probs.items()}, meta=meta or {},
        )


class B0ClosedBook(System):
    system_id = "B0_LLM_ONLY"

    def _answer(self, item: Item) -> Prediction:
        text, letters, to_label = build_prompt(item)
        m = _Meter()
        r = self.llm.choose(SYSTEM_PROMPT, text + "\nAnswer:", letters)
        m.add(r)
        return self._finish(m, r.probs, to_label, rounds=0)


class B1VectorRAG(System):
    system_id = "B1_VECTOR_RAG"

    def __init__(self, llm: LLM, retriever: Retriever, k: int = 3):
        super().__init__(llm)
        self.retriever, self.k = retriever, k

    def _answer(self, item: Item) -> Prediction:
        text, letters, to_label = build_prompt(item)
        hits = self.retriever.search(_retrieval_query(item), self.k)
        m = _Meter()
        r = self.llm.choose(SYSTEM_PROMPT, _with_evidence(text, hits), letters)
        m.add(r)
        return self._finish(m, r.probs, to_label, rounds=1, evidence=[h.doc_id for h in hits])


class B2MedicalRAG(System):
    """Options-augmented query, wider candidate pool, relevance floor on cosine score."""

    system_id = "B2_MEDICAL_RAG"

    def __init__(self, llm: LLM, retriever: Retriever, k: int = 5, min_score: float = 0.55, keep: int = 3):
        super().__init__(llm)
        self.retriever, self.k, self.min_score, self.keep = retriever, k, min_score, keep

    def _answer(self, item: Item) -> Prediction:
        text, letters, to_label = build_prompt(item)
        hits = [h for h in self.retriever.search(_retrieval_query(item, with_options=True), self.k)
                if h.score >= self.min_score][: self.keep]
        m = _Meter()
        r = self.llm.choose(SYSTEM_PROMPT, _with_evidence(text, hits), letters)
        m.add(r)
        return self._finish(m, r.probs, to_label, rounds=1, evidence=[h.doc_id for h in hits])


class B3HybridGraphRAG(System):
    """Vector hits expanded with their document-graph neighbours. Single pass, no routing."""

    system_id = "B3_HYBRID_GRAPH_RAG"

    def __init__(self, llm: LLM, retriever: Retriever, k: int = 2):
        super().__init__(llm)
        self.retriever, self.k = retriever, k

    def _answer(self, item: Item) -> Prediction:
        text, letters, to_label = build_prompt(item)
        query = _retrieval_query(item)
        hits = self.retriever.search(query, self.k)
        nbrs: list[Hit] = []
        seen = {h.doc_id for h in hits}
        for h in hits:
            for n in self.retriever.neighbors(h.doc_id, query):
                if n.doc_id not in seen:
                    seen.add(n.doc_id)
                    nbrs.append(n)
        m = _Meter()
        r = self.llm.choose(SYSTEM_PROMPT, _with_evidence(text, hits + nbrs[:2]), letters)
        m.add(r)
        ids = [h.doc_id for h in hits] + [f"nbr:{n.doc_id}" for n in nbrs[:2]]
        return self._finish(m, r.probs, to_label, rounds=1, evidence=ids)


class B4CorrectiveRAG(System):
    """CRAG-style: grade retrieval by top score; rewrite the query and re-retrieve when poor."""

    system_id = "B4_CORRECTIVE_RAG"

    def __init__(self, llm: LLM, retriever: Retriever, k: int = 3, low: float = 0.62):
        super().__init__(llm)
        self.retriever, self.k, self.low = retriever, k, low

    def _answer(self, item: Item) -> Prediction:
        text, letters, to_label = build_prompt(item)
        m = _Meter()
        query = _retrieval_query(item)
        hits = self.retriever.search(query, self.k)
        rounds = 1
        if not hits or hits[0].score < self.low:
            g = self.llm.generate("Write one short search query (max 15 words) for a medical textbook.",
                                  f"{item.question}\nSearch query:", max_tokens=32)
            m.add(g)
            hits = self.retriever.search(f"{g.text} {query}", self.k)
            rounds = 2
        r = self.llm.choose(SYSTEM_PROMPT, _with_evidence(text, hits), letters)
        m.add(r)
        return self._finish(m, r.probs, to_label, rounds=rounds, evidence=[h.doc_id for h in hits])


class B5AdaptiveRAG(System):
    """Adaptive-RAG-style: a zero-shot complexity classifier picks no / single / multi-step retrieval."""

    system_id = "B5_ADAPTIVE_RAG"

    def __init__(self, llm: LLM, retriever: Retriever, k: int = 3):
        super().__init__(llm)
        self.retriever, self.k = retriever, k

    def _answer(self, item: Item) -> Prediction:
        text, letters, to_label = build_prompt(item)
        m = _Meter()
        cls = self.llm.choose(
            CLASSIFIER_PROMPT,
            f"{text}\n\nHow should this question be answered?\nA) from knowledge alone\n"
            "B) after one reference lookup\nC) after several lookups\nAnswer:", ["A", "B", "C"])
        m.add(cls)
        mode = max(cls.probs, key=cls.probs.get)
        hits: list[Hit] = []
        rounds = 0
        if mode in ("B", "C"):
            hits = self.retriever.search(_retrieval_query(item), self.k)
            rounds = 1
        if mode == "C":
            g = self.llm.generate("Write one short follow-up search query (max 15 words).",
                                  f"{item.question}\nFollow-up query:", max_tokens=32)
            m.add(g)
            more = [h for h in self.retriever.search(g.text, self.k) if h.doc_id not in {x.doc_id for x in hits}]
            hits = hits + more
            rounds = 2
        r = self.llm.choose(SYSTEM_PROMPT, _with_evidence(text, hits), letters)
        m.add(r)
        return self._finish(m, r.probs, to_label, rounds=rounds, evidence=[h.doc_id for h in hits],
                            route={"A": "NO_RETRIEVAL", "B": "SINGLE", "C": "MULTI"}[mode])


class B7FixedMultiAgent(System):
    """Planner -> (retriever -> verifier) x fixed rounds -> reasoner. Always runs every stage."""

    system_id = "B7_FIXED_MULTIAGENT"

    def __init__(self, llm: LLM, retriever: Retriever, k: int = 3, rounds: int = 2):
        super().__init__(llm)
        self.retriever, self.k, self.rounds = retriever, k, rounds

    def _answer(self, item: Item) -> Prediction:
        text, letters, to_label = build_prompt(item)
        m = _Meter()
        plan = self.llm.generate("Write one short search query (max 15 words) for a medical textbook.",
                                 f"{item.question}\nSearch query:", max_tokens=32)
        m.add(plan)
        evidence: list[Hit] = []
        seen: set[str] = set()
        for r in range(self.rounds):
            query = f"{plan.text} {item.question}" if r == 0 else plan.text
            hits = [h for h in self.retriever.search(query, self.k) if h.doc_id not in seen]
            seen |= {h.doc_id for h in hits}
            evidence += hits
            v = self.llm.choose(
                VERIFIER_PROMPT,
                f"Question: {item.question}\nEvidence:\n{_evidence_block(hits)}\n"
                "Is the evidence relevant to the question?\nA) yes\nB) no\nAnswer:", ["A", "B"])
            m.add(v)
        r = self.llm.choose(SYSTEM_PROMPT, _with_evidence(text, evidence), letters)
        m.add(r)
        return self._finish(m, r.probs, to_label, rounds=self.rounds, evidence=[h.doc_id for h in evidence])


@dataclass
class ACMRConfig:
    k: int = 3
    max_rounds: int = 2
    high: float = settings.CONFIDENCE_HIGH_THRESHOLD
    low: float = settings.CONFIDENCE_LOW_THRESHOLD
    sim_lo: float = 0.55  # cosine mapped to 0 (fixed before test runs; set on the dev split)
    sim_hi: float = 0.85  # cosine mapped to 1
    # ablation switches
    use_srel: bool = True
    use_graph: bool = True
    use_contra: bool = True
    use_verifier: bool = True
    hard_gate: bool = True
    early_stop: bool = True
    force_rounds: int = 0  # probe mode for dev tuning: always run this many rounds, record every round


class ACMRSystem(System):
    """MedAgentX: planner / retriever / verifier / reasoner governed by the ACMR router."""

    system_id = "PROPOSED_MEDAGENTX"

    def __init__(self, llm: LLM, retriever: Retriever, config: ACMRConfig | None = None):
        super().__init__(llm)
        self.retriever = retriever
        self.cfg = config or ACMRConfig()
        self.router = ACMRRouter(high_threshold=self.cfg.high, low_threshold=self.cfg.low,
                                 max_iterations=self.cfg.max_rounds - 1)

    def _norm(self, cosine: float) -> float:
        c = self.cfg
        return max(0.0, min(1.0, (cosine - c.sim_lo) / (c.sim_hi - c.sim_lo)))

    @staticmethod
    def _decisiveness(probs: dict[str, float]) -> float:
        h = -sum(p * math.log(p) for p in probs.values() if p > 0)
        return 1.0 - h / math.log(len(probs)) if len(probs) > 1 else 1.0

    def _answer(self, item: Item) -> Prediction:
        cfg = self.cfg
        text, letters, to_label = build_prompt(item)
        m = _Meter()

        cb = self.llm.choose(SYSTEM_PROMPT, text + "\nAnswer:", letters)  # parametric answer
        m.add(cb)
        cb_letter = max(cb.probs, key=cb.probs.get)

        query = _retrieval_query(item)
        prev_ids: set[str] = set()
        prev_c: float | None = None
        rounds = 0
        decision = None
        c_total = 0.0
        letter, probs, ids = cb_letter, cb.probs, []
        trace: list[dict] = []

        while True:
            hits = self.retriever.search(query, cfg.k)
            rounds += 1
            nbrs: list[Hit] = []
            if cfg.use_graph:
                seen = {h.doc_id for h in hits}
                for h in hits[:2]:
                    for n in self.retriever.neighbors(h.doc_id, query):
                        if n.doc_id not in seen:
                            seen.add(n.doc_id)
                            nbrs.append(n)
                nbrs = nbrs[:2]
            ev = hits + nbrs
            cur_ids = {h.doc_id for h in hits}
            ids = [h.doc_id for h in hits] + [f"nbr:{n.doc_id}" for n in nbrs]

            top = [h.score for h in hits]
            s_vec = self._norm(sum(top[:3]) / len(top[:3])) if top else 0.0
            s_rel = self._norm(top[0]) if (top and cfg.use_srel) else (1.0 if not cfg.use_srel else 0.0)
            s_graph = (sum(self._norm(n.score) for n in nbrs) / len(nbrs)) if (nbrs and cfg.use_graph) else 0.0

            r = self.llm.choose(SYSTEM_PROMPT, _with_evidence(text, ev), letters)  # reasoner
            m.add(r)
            letter, probs = max(r.probs, key=r.probs.get), r.probs

            if cfg.use_verifier:
                v = self.llm.choose(
                    VERIFIER_PROMPT,
                    f"Question: {item.question}\nProposed answer: {letter}) {item.options[to_label[letter]]}\n"
                    f"Evidence:\n{_evidence_block(ev)}\nDoes the evidence support the proposed answer?\n"
                    "A) yes\nB) no\nAnswer:", ["A", "B"])
                m.add(v)
                v_agree = v.probs["A"]
                v_tokens = v.prompt_tokens + v.completion_tokens
            else:
                v_agree = 0.5
                v_tokens = 0

            r_contra = 0.0
            if cfg.use_contra and letter != cb_letter:
                r_contra = max(0.0, cb.probs[cb_letter] - cb.probs[letter])

            novelty = 1.0 if not prev_ids else len(cur_ids - prev_ids) / max(1, len(cur_ids))
            overlap = 0.0 if not prev_ids else len(cur_ids & prev_ids) / max(1, len(cur_ids))
            completeness = self._decisiveness(probs)
            c_total = ConfidenceCalculator.calculate_composite_confidence(
                s_vec=s_vec, s_graph=s_graph, v_agree=v_agree, r_contra=r_contra, s_rel=s_rel,
                completeness=completeness, novelty=novelty, contradiction_type="NONE",
                evidence_count=len(ev))
            delta_c = 0.0 if prev_c is None else round(c_total - prev_c, 4)

            decision = self.router.route_explainable(
                c_total=c_total, delta_c=delta_c,
                retrieval_gap="NONE" if v_agree >= 0.5 else "MISSING_EVIDENCE",
                missing_evidence=["supporting evidence for the chosen answer"] if v_agree < 0.5 else [],
                s_rel=s_rel, r_contra=r_contra, evidence_novelty=novelty, evidence_overlap=overlap,
                iteration=rounds - 1, evidence_count=len(ev))
            trace.append({"round": rounds, "c_total": c_total, "action": decision.action,
                          "s_vec": round(s_vec, 3), "s_rel": round(s_rel, 3), "s_graph": round(s_graph, 3),
                          "v_agree": round(v_agree, 3), "r_contra": round(r_contra, 3),
                          "choice": to_label[letter], "llm_confidence": round(probs[letter], 4),
                          # raw signals, kept unrounded so the router can be replayed exactly offline
                          "raw": {"s_vec": s_vec, "s_rel": s_rel, "s_graph": s_graph, "v_agree": v_agree,
                                  "r_contra": r_contra, "completeness": completeness, "novelty": novelty,
                                  "overlap": overlap, "evidence_count": len(ev)},
                          "cum_prompt_tokens": m.prompt, "cum_completion_tokens": m.completion,
                          "verifier_tokens": v_tokens})

            wants_more = decision.action in ("RETRIEVE_MORE", "TARGETED_RE_RETRIEVE",
                                             "QUERY_REWRITE_RE_RETRIEVE", "RESOLVE_CONTRADICTION")
            force_more = (not cfg.early_stop) and rounds < cfg.max_rounds and decision.action not in ABSTAIN_ACTIONS
            probe_more = rounds < cfg.force_rounds
            if probe_more or ((wants_more or force_more) and rounds < cfg.max_rounds):
                g = self.llm.generate("Write one short search query (max 15 words) for a medical textbook.",
                                      f"{item.question}\nThe previous evidence was not sufficient. New search query:",
                                      max_tokens=32)
                m.add(g)
                query = f"{g.text} {item.question}"
                prev_ids, prev_c = prev_ids | cur_ids, c_total
                continue
            break

        action = decision.action
        abstained = cfg.hard_gate and action in ABSTAIN_ACTIONS
        route = action if cfg.hard_gate or action not in ABSTAIN_ACTIONS else f"{action}(gate_off)"
        return self._finish(m, probs, to_label, rounds=rounds, route=route, evidence=ids,
                            confidence=c_total, abstained=abstained,
                            meta={"c_total": c_total, "trace": trace, "llm_confidence": probs[letter],
                                  "closed_book_choice": to_label[cb_letter]})
