"""Resumable per-item evaluation runner. One JSONL line per (system, item)."""
from __future__ import annotations

import json
import os
import sys
import time

from src.research.scoring import is_correct
from src.research.types import Item


def load_records(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_system(system, items: list[Item], out_path: str, seed: int, max_errors: int = 5,
               log_every: int = 10) -> int:
    """Run `system` on `items`, appending results to `out_path`. Skips items already present.

    Returns the number of items completed in this call. Items that raise are not recorded
    (so a later resume retries them); more than `max_errors` failures aborts the run.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    done = {r["item_id"] for r in load_records(out_path)}
    todo = [it for it in items if it.id not in done]
    completed, errors = 0, 0
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as f:
        for it in todo:
            try:
                p = system.answer(it)
            except Exception as e:  # noqa: BLE001 - record and continue; abort if systemic
                errors += 1
                print(f"[error] {system.system_id} {it.id}: {e}", file=sys.stderr, flush=True)
                if errors > max_errors:
                    raise RuntimeError(f"too many errors ({errors}) running {system.system_id}") from e
                continue
            rec = {
                "item_id": it.id, "benchmark": it.benchmark, "system": system.system_id, "seed": seed,
                "gold": it.answer, "choice": p.choice, "correct": is_correct(it, p.choice),
                "abstained": p.abstained, "confidence": p.confidence,
                "prompt_tokens": p.prompt_tokens, "completion_tokens": p.completion_tokens,
                "latency_s": round(p.latency_s, 3), "rounds": p.rounds, "route": p.route,
                "evidence_ids": p.evidence_ids, "option_probs": p.option_probs, "meta": p.meta,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            completed += 1
            if completed % log_every == 0:
                rate = (time.time() - t0) / completed
                print(f"[{system.system_id}] {completed}/{len(todo)} ({rate:.1f}s/item)", flush=True)
    return completed
