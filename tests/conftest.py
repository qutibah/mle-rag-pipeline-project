"""Shared test helpers."""

import re

import numpy as np

from src.ingestion import Chunk


class KeywordEmbedder:
    """Deterministic fake embedder: one dimension per vocabulary word, unit-normalised.

    Lets tests build a real Qdrant index without downloading a model.
    """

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


def make_chunk(doc_id: str, text: str, position: int = 0, title: str | None = None) -> Chunk:
    title = title or doc_id.title()
    return Chunk(f"{doc_id}#{position}", doc_id, title, position, f"{title}\n\n{text}")
