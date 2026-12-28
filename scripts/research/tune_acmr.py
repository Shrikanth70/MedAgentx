"""Choose ACMR thresholds (high, low) on the DEV split from probe-mode records.

Selection rule (fixed before looking at any test result):
  maximise accuracy on answered items, subject to coverage >= --min-coverage;
  ties broken by fewer mean retrieval rounds, then by higher coverage.
Writes the chosen values plus the full grid so the choice is auditable.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.research.replay import replay_acmr  # noqa: E402
from src.research.systems import ACMRConfig  # noqa: E402
from src.research.runner import load_records  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True, help="JSONL from an ACMR run with force_rounds=2 on the dev split")
    ap.add_argument("--min-coverage", type=float, default=0.80)
    ap.add_argument("--out", default="research/evaluation_results/acmr_tuned.json")
    args = ap.parse_args()

    recs = load_records(args.probe)
    grid = []
    for high in [x / 100 for x in range(50, 96, 2)]:
        for low in [x / 100 for x in range(0, 71, 2)]:
            if low >= high:
                continue
            sim = [replay_acmr(r, ACMRConfig(high=high, low=low)) for r in recs]
            answered = [r for r in sim if not r["abstained"]]
            cov = len(answered) / len(sim)
            acc = sum(r["correct"] for r in answered) / len(answered) if answered else 0.0
            grid.append({"high": high, "low": low, "coverage": cov, "accuracy_answered": acc,
                         "mean_rounds": statistics.fmean(r["rounds"] for r in sim),
                         "accuracy_forced": sum(r["correct"] for r in sim) / len(sim)})
    feasible = [g for g in grid if g["coverage"] >= args.min_coverage]
    if not feasible:
        raise SystemExit("no (high, low) pair meets the coverage constraint")
    best = max(feasible, key=lambda g: (round(g["accuracy_answered"], 6), -g["mean_rounds"], g["coverage"]))
    result = {"n_dev_items": len(recs), "min_coverage": args.min_coverage, "chosen": best, "grid": grid}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("chosen:", json.dumps(best))


if __name__ == "__main__":
    main()
