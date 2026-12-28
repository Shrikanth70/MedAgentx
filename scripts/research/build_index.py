"""Embed the textbook corpus and save a FAISS index (resumable in 4096-chunk shards)."""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.research.embed import DEFAULT_MODEL, Embedder  # noqa: E402
from src.research.index import DenseIndex  # noqa: E402

DATA = os.environ.get("MEDX_DATA_DIR", r"C:\medagentx_data")
SRC = os.path.join(DATA, "datasets", "textbooks_train.jsonl")
OUT = os.path.join(DATA, "index", "textbooks")
SHARDS = os.path.join(DATA, "index", "shards")
SHARD = 4096


def main() -> None:
    os.makedirs(SHARDS, exist_ok=True)
    docs = []
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docs.append({"id": r["id"], "text": f"{r['title']}: {r['content']}"})
    print("chunks", len(docs), flush=True)
    emb = Embedder()
    t0 = time.time()
    for s in range(0, len(docs), SHARD):
        p = os.path.join(SHARDS, f"{s:07d}.npy")
        if os.path.exists(p):
            continue
        v = emb.encode([d["text"] for d in docs[s:s + SHARD]])
        np.save(p, v)
        done = min(s + SHARD, len(docs))
        print(f"{done}/{len(docs)} {time.time() - t0:.0f}s", flush=True)
    vecs = np.concatenate([np.load(os.path.join(SHARDS, f"{s:07d}.npy")) for s in range(0, len(docs), SHARD)])
    assert len(vecs) == len(docs)
    DenseIndex(emb, vecs, docs).save(OUT)
    with open(os.path.join(OUT, "meta.json"), "w") as f:
        json.dump({"embedding_model": DEFAULT_MODEL, "chunks": len(docs), "dim": int(vecs.shape[1])}, f)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
