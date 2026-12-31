"""Run benchmark evaluation. Item-major order so partial runs stay balanced across systems.

Examples:
  python scripts/research/run_eval.py --benchmark medqa --split dev  --n 150 --systems b0,b1,acmr
  python scripts/research/run_eval.py --benchmark medqa --split test --n 300 --systems all
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.research.datasets import load_medmcqa, load_medqa, load_pubmedqa, sample_items  # noqa: E402
from src.research.embed import Embedder  # noqa: E402
from src.research.index import DenseIndex  # noqa: E402
from src.research.llm import LlamaServerLLM  # noqa: E402
from src.research.retriever import CorpusRetriever  # noqa: E402
from src.research.runner import run_system  # noqa: E402
from src.research.systems import (  # noqa: E402
    ACMRConfig, ACMRSystem, B0ClosedBook, B1VectorRAG, B2MedicalRAG, B3HybridGraphRAG,
    B4CorrectiveRAG, B5AdaptiveRAG, B7FixedMultiAgent,
)

DATA = os.environ.get("MEDX_DATA_DIR", r"C:\medagentx_data")
DS = os.path.join(DATA, "datasets")
DEV_SEED = 123  # dev items are never drawn with the test sampling seed

ABLATIONS = {
    "acmr_no_srel": {"use_srel": False},
    "acmr_no_graph": {"use_graph": False},
    "acmr_no_contra": {"use_contra": False},
    "acmr_no_gate": {"hard_gate": False},
    "acmr_no_early_stop": {"early_stop": False},
    "acmr_no_verifier": {"use_verifier": False},
}
BASELINES = ["b0", "b1", "b2", "b3", "b4", "b5", "b7", "acmr"]


def load_items(benchmark: str, split: str, n: int, seed: int):
    if benchmark == "medqa":
        if split == "dev":
            return sample_items(load_medqa(os.path.join(DS, "medqa_train.jsonl")), n, DEV_SEED)
        return sample_items(load_medqa(os.path.join(DS, "medqa_test.jsonl")), n, seed)
    if benchmark == "medmcqa":
        if split == "dev":
            return sample_items(load_medmcqa(os.path.join(DS, "medmcqa_train.jsonl")), n, DEV_SEED)
        return sample_items(load_medmcqa(os.path.join(DS, "medmcqa_validation.jsonl")), n, seed)
    if benchmark == "pubmedqa":
        items = load_pubmedqa(os.path.join(DS, "pubmedqa_train.jsonl"))
        order = list(items)
        random.Random(DEV_SEED).shuffle(order)
        dev, rest = order[:100], order[100:]
        return sample_items(dev if split == "dev" else rest, n, seed)
    raise ValueError(benchmark)


def build(name: str, llm, retr, cfg_overrides: dict):
    if name == "b0":
        return B0ClosedBook(llm)
    if name == "b1":
        return B1VectorRAG(llm, retr)
    if name == "b2":
        return B2MedicalRAG(llm, retr)
    if name == "b3":
        return B3HybridGraphRAG(llm, retr)
    if name == "b4":
        return B4CorrectiveRAG(llm, retr)
    if name == "b5":
        return B5AdaptiveRAG(llm, retr)
    if name == "b7":
        return B7FixedMultiAgent(llm, retr)
    if name == "acmr":
        return ACMRSystem(llm, retr, ACMRConfig(**cfg_overrides))
    if name in ABLATIONS:
        s = ACMRSystem(llm, retr, ACMRConfig(**{**cfg_overrides, **ABLATIONS[name]}))
        s.system_id = "ACMR_" + name.removeprefix("acmr_").upper()
        return s
    raise ValueError(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, choices=["medqa", "pubmedqa", "medmcqa"])
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=42, help="item-sampling seed")
    ap.add_argument("--systems", default="all", help="comma list, 'all', 'ablations'")
    ap.add_argument("--out-dir", default="research/evaluation_results/runs")
    ap.add_argument("--acmr-config", default="", help="JSON overrides for ACMRConfig (e.g. tuned thresholds)")
    ap.add_argument("--index", default=os.path.join(DATA, "index", "textbooks"))
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="stop cleanly after the current item once this many minutes have passed (0 = no limit)")
    args = ap.parse_args()

    names = BASELINES if args.systems == "all" else (
        ["acmr"] + list(ABLATIONS) if args.systems == "ablations" else args.systems.split(","))
    overrides = json.loads(args.acmr_config) if args.acmr_config else {}
    items = load_items(args.benchmark, args.split, args.n, args.seed)
    print(f"{args.benchmark}/{args.split}: {len(items)} items, systems={names}", flush=True)

    llm = LlamaServerLLM()
    retr = CorpusRetriever(DenseIndex.load(args.index, Embedder()))
    systems = [build(n, llm, retr, overrides) for n in names]
    paths = {s.system_id: os.path.join(args.out_dir, f"{args.benchmark}__{args.split}__{s.system_id}.jsonl")
             for s in systems}

    t_start = time.monotonic()
    for i, it in enumerate(items, 1):
        if args.max_minutes and (time.monotonic() - t_start) / 60.0 >= args.max_minutes:
            print(f"time box reached before item {i}; rerun the same command to resume", flush=True)
            break
        for s in systems:
            run_system(s, [it], paths[s.system_id], seed=args.seed, log_every=10**9)
        if i % 5 == 0:
            print(f"item {i}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
