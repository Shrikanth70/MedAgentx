"""Offline replay of the ACMR router over probe-mode records.

Probe mode runs every item for `max_rounds` rounds and stores each round's raw signals. Because
decoding is deterministic (temperature 0, fixed seed), applying the real C_total formula and the
real ACMRRouter to those signals reproduces the online run exactly (verified in
tests/research/test_replay.py). This lets one recorded run yield the tuned system and all routing
ablations without re-running the language model.

Ablations act on the confidence/routing computation; the language model's outputs and the
evidence placed in its prompt stay fixed. `no_verifier` also removes the verifier's token cost.
"""
from __future__ import annotations

from dataclasses import replace

from src.orchestrator.confidence import ConfidenceCalculator
from src.orchestrator.router import ACMRRouter
from src.research.systems import ABSTAIN_ACTIONS, ACMRConfig

CONTINUE_ACTIONS = {"RETRIEVE_MORE", "TARGETED_RE_RETRIEVE", "QUERY_REWRITE_RE_RETRIEVE", "RESOLVE_CONTRADICTION"}

ABLATION_FLAGS = {
    "no_srel": {"use_srel": False},
    "no_graph": {"use_graph": False},
    "no_contra": {"use_contra": False},
    "no_verifier": {"use_verifier": False},
    "no_gate": {"hard_gate": False},
    "no_early_stop": {"early_stop": False},
}


def ablated(cfg: ACMRConfig, name: str) -> ACMRConfig:
    return replace(cfg, **ABLATION_FLAGS[name])


def replay_acmr(rec: dict, cfg: ACMRConfig) -> dict:
    trace = rec["meta"]["trace"]
    router = ACMRRouter(high_threshold=cfg.high, low_threshold=cfg.low, max_iterations=cfg.max_rounds - 1)
    prev_c = None
    verifier_tokens = 0
    for k, t in enumerate(trace):
        raw = t["raw"]
        s_rel = raw["s_rel"] if cfg.use_srel else 1.0
        s_graph = raw["s_graph"] if cfg.use_graph else 0.0
        r_contra = raw["r_contra"] if cfg.use_contra else 0.0
        v_agree = raw["v_agree"] if cfg.use_verifier else 0.5
        verifier_tokens += t["verifier_tokens"]
        c = ConfidenceCalculator.calculate_composite_confidence(
            s_vec=raw["s_vec"], s_graph=s_graph, v_agree=v_agree, r_contra=r_contra, s_rel=s_rel,
            completeness=raw["completeness"], novelty=raw["novelty"], contradiction_type="NONE",
            evidence_count=raw["evidence_count"])
        delta_c = 0.0 if prev_c is None else round(c - prev_c, 4)
        d = router.route_explainable(
            c_total=c, delta_c=delta_c,
            retrieval_gap="NONE" if v_agree >= 0.5 else "MISSING_EVIDENCE",
            missing_evidence=["supporting evidence for the chosen answer"] if v_agree < 0.5 else [],
            s_rel=s_rel, r_contra=r_contra, evidence_novelty=raw["novelty"], evidence_overlap=raw["overlap"],
            iteration=k, evidence_count=raw["evidence_count"])
        rounds = k + 1
        wants_more = d.action in CONTINUE_ACTIONS
        force_more = (not cfg.early_stop) and rounds < cfg.max_rounds and d.action not in ABSTAIN_ACTIONS
        if (wants_more or force_more) and rounds < cfg.max_rounds:
            if k + 1 >= len(trace):
                raise ValueError("probe record has fewer rounds than the policy needs")
            prev_c = c
            continue
        abstained = cfg.hard_gate and d.action in ABSTAIN_ACTIONS
        tokens = t["cum_prompt_tokens"] + t["cum_completion_tokens"]
        if not cfg.use_verifier:
            tokens -= verifier_tokens
        return {
            "item_id": rec["item_id"], "choice": t["choice"], "correct": int(t["choice"] == rec["gold"]),
            "abstained": bool(abstained), "confidence": c, "rounds": rounds, "total_tokens": tokens,
            "route": d.action if cfg.hard_gate or d.action not in ABSTAIN_ACTIONS else f"{d.action}(gate_off)",
        }
    raise ValueError("empty trace")
