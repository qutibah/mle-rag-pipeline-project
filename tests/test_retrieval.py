"""Retrieval tests.

Most tests use a tiny bag-of-words embedder so they run instantly without
downloading a model. One test (marked ``slow``) checks the real MiniLM index.
"""

import re

import numpy as np
import pytest

from src.ingestion import Chunk, build_chunks
from src.retrieval import VectorIndex, build_index


class KeywordEmbedder:
    """Deterministic fake: one dimension per vocabulary word, unit-normalised."""

    def __init__(self, vocabulary: list[str]):
        self.vocabulary = vocabulary
        self.dimension = len(vocabulary)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            words = re.findall(r"[a-z]+", text.lower())
            for col, term in enumerate(self.vocabulary):
                vectors[row, col] = words.count(term)
            norm = np.linalg.norm(vectors[row])
            vectors[row] = vectors[row] / norm if norm else vectors[row]
        return vectors


def make_chunk(doc_id: str, text: str, position: int = 0) -> Chunk:
    return Chunk(f"{doc_id}#{position}", doc_id, doc_id.title(), position, text)


@pytest.fixture
def small_index():
    index = VectorIndex(KeywordEmbedder(["refund", "invoice", "password", "reset", "api"]))
    index.rebuild(
        [
            make_chunk("billing", "refund duplicate invoice refund"),
            make_chunk("account", "password reset link"),
            make_chunk("technical", "api rate limit"),
        ]
    )
    yield index
    index.close()


def test_search_returns_best_match_first_with_metadata(small_index):
    hits = small_index.search("how do I reset my password", top_k=2)
    assert hits[0].document_id == "account"
    assert hits[0].chunk_id == "account#0"
    assert hits[0].title == "Account"
    assert hits[0].text == "password reset link"
    assert hits[0].score >= hits[1].score


def test_top_k_limits_results(small_index):
    assert len(small_index.search("refund", top_k=1)) == 1
    assert len(small_index.search("refund", top_k=3)) == 3
    with pytest.raises(ValueError):
        small_index.search("refund", top_k=0)


def test_rebuild_replaces_old_chunks(small_index):
    small_index.rebuild([make_chunk("only", "api")])
    assert small_index.count() == 1
    assert {h.document_id for h in small_index.search("refund", top_k=5)} == {"only"}


def test_rebuild_rejects_bad_input(small_index):
    with pytest.raises(ValueError):
        small_index.rebuild([])
    with pytest.raises(ValueError):
        small_index.rebuild([make_chunk("dup", "a"), make_chunk("dup", "b")])


def test_persisted_index_can_be_reopened(tmp_path):
    embedder = KeywordEmbedder(["refund", "password"])
    index = VectorIndex(embedder, storage_path=tmp_path)
    index.rebuild([make_chunk("billing", "refund"), make_chunk("account", "password")])
    index.close()

    reopened = VectorIndex(embedder, storage_path=tmp_path)
    assert reopened.count() == 2
    assert reopened.search("password", top_k=1)[0].document_id == "account"
    reopened.close()


@pytest.mark.slow
def test_minilm_index_finds_expected_source():
    """End-to-end with the real model (downloads MiniLM on first run)."""
    index = build_index()
    assert index.count() == len(build_chunks())
    hits = index.search("Which payment details must I include when reporting a duplicate charge?")
    assert hits[0].document_id == "billing-refunds"
    index.close()
