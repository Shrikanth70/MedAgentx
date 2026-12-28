"""Dense FAISS index over text chunks (exact inner product on unit vectors = cosine)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import faiss
import numpy as np

from src.research.embed import Embedder


@dataclass
class Hit:
    doc_id: str
    score: float
    text: str


class DenseIndex:
    def __init__(self, embedder: Embedder, vectors: np.ndarray, docs: list[dict]):
        self.embedder = embedder
        self.docs = docs
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    @classmethod
    def build(cls, embedder: Embedder, docs: list[dict], show_progress: bool = False) -> "DenseIndex":
        vecs = embedder.encode([d["text"] for d in docs], show_progress=show_progress)
        return cls(embedder, vecs, docs)

    def search_vector(self, qvec: np.ndarray, k: int) -> list[Hit]:
        scores, ids = self.index.search(qvec.reshape(1, -1).astype(np.float32), k)
        return [Hit(self.docs[i]["id"], float(s), self.docs[i]["text"])
                for s, i in zip(scores[0], ids[0]) if i >= 0]

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return self.search_vector(self.embedder.encode_query(query), k)

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "vectors.faiss"))
        with open(os.path.join(path, "docs.jsonl"), "w", encoding="utf-8") as f:
            for d in self.docs:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str, embedder: Embedder) -> "DenseIndex":
        obj = cls.__new__(cls)
        obj.embedder = embedder
        obj.index = faiss.read_index(os.path.join(path, "vectors.faiss"))
        with open(os.path.join(path, "docs.jsonl"), encoding="utf-8") as f:
            obj.docs = [json.loads(line) for line in f if line.strip()]
        return obj
