"""Semantic text embeddings (sentence-transformers, CPU). Replaces the SHA-256 hash pseudo-embedding."""
from __future__ import annotations

import os

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 64):
        os.environ.setdefault("HF_HOME", os.path.join(os.environ.get("MEDX_DATA_DIR", r"C:\medagentx_data"), "hf"))
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device="cpu")
        self.model.max_seq_length = 256

    def encode(self, texts: list[str], show_progress: bool = False) -> np.ndarray:
        """Unit-norm float32 embeddings, shape (n, d)."""
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              show_progress_bar=show_progress, convert_to_numpy=True)
        return v.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode([QUERY_PREFIX + query])[0]
