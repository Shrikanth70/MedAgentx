"""Corpus retriever with a structural document graph (adjacent-chunk neighbours)."""
from __future__ import annotations

import numpy as np

from src.research.index import DenseIndex, Hit


class CorpusRetriever:
    """Dense retrieval plus neighbour lookup.

    The "graph" is the document-structure graph of the textbook corpus: chunk `Book_i` is linked to
    `Book_{i-1}` and `Book_{i+1}`. A neighbour's score is its cosine similarity to the query.
    """

    def __init__(self, index: DenseIndex):
        self.index = index
        self._pos = {d["id"]: i for i, d in enumerate(index.docs)}

    def search(self, query: str, k: int = 5) -> list[Hit]:
        return self.index.search(query, k)

    def neighbors(self, doc_id: str, query: str = "") -> list[Hit]:
        book, _, num = doc_id.rpartition("_")
        if not num.isdigit():
            return []
        qvec = self.index.embedder.encode_query(query) if query else None
        out = []
        for j in (int(num) - 1, int(num) + 1):
            nid = f"{book}_{j}"
            pos = self._pos.get(nid)
            if pos is None:
                continue
            score = 0.0
            if qvec is not None:
                score = float(np.dot(qvec, self.index.index.reconstruct(pos)))
            out.append(Hit(nid, score, self.index.docs[pos]["text"]))
        return out
