"""Retrieval tests with a real embedding model (downloaded once, then cached)."""
import numpy as np
import pytest

from src.research.embed import Embedder
from src.research.index import DenseIndex


@pytest.fixture(scope="module")
def embedder():
    return Embedder()


def test_embeddings_are_semantic_not_hash(embedder):
    a, b, c = embedder.encode([
        "Treatment of acute myocardial infarction with aspirin",
        "Aspirin is given early for heart attack",
        "The capital of France is Paris",
    ])
    assert float(a @ b) > float(a @ c) + 0.15


def test_embeddings_are_unit_norm(embedder):
    v = embedder.encode(["anything"])[0]
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-3


def test_index_returns_matching_chunk_first(embedder):
    docs = [
        {"id": "d1", "text": "Metformin is first-line therapy for type 2 diabetes mellitus."},
        {"id": "d2", "text": "Warfarin requires INR monitoring to avoid bleeding."},
        {"id": "d3", "text": "Tension pneumothorax needs immediate needle decompression."},
    ]
    idx = DenseIndex.build(embedder, docs)
    hits = idx.search("How do you treat a collapsed lung under pressure?", k=2)
    assert hits[0].doc_id == "d3"
    assert hits[0].score >= hits[1].score
    assert len(hits) == 2


def test_index_save_and_load_roundtrip(tmp_path, embedder):
    docs = [{"id": "x", "text": "Insulin lowers blood glucose."}, {"id": "y", "text": "Heparin is an anticoagulant."}]
    idx = DenseIndex.build(embedder, docs)
    idx.save(str(tmp_path / "idx"))
    loaded = DenseIndex.load(str(tmp_path / "idx"), embedder)
    assert loaded.search("anticoagulant drug", k=1)[0].doc_id == "y"
