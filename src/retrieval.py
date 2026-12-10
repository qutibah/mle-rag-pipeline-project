"""Embed chunks, index them in Qdrant, and retrieve evidence for a question.

Design
------
* Embedding model: ``sentence-transformers/all-MiniLM-L6-v2`` (384 dimensions),
  pinned to a fixed Hugging Face revision so results are reproducible. Runs on
  CPU; the first run downloads the model into the Hugging Face cache.
* Vectors are L2-normalised and stored in a Qdrant collection with cosine
  distance, so scores are cosine similarities (higher = more similar).
* Qdrant runs in *local mode*: either in memory (default, rebuilt every run) or
  persisted to ``storage/qdrant`` (git-ignored). No Docker or account needed.
* Each Qdrant point stores the chunk metadata (document_id, title, position,
  text) in its payload, so search results can be cited without a second lookup.
* The index is always rebuilt from scratch, so edited or deleted source files
  can never leave stale chunks behind.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from src.ingestion import DEFAULT_KB_DIR, Chunk, build_chunks

load_dotenv()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"
# Pinned commit of the MiniLM model on Hugging Face (only used for the default model).
MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_REVISION = os.getenv("EMBEDDING_REVISION") or (
    MINILM_REVISION if EMBEDDING_MODEL.endswith("all-MiniLM-L6-v2") else None
)
TOP_K = int(os.getenv("TOP_K") or 3)
DEFAULT_STORAGE_PATH = Path("storage/qdrant")
COLLECTION_NAME = "northstar_support"


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #
class Embedder(Protocol):
    """Anything that turns texts into unit-length vectors of a fixed size."""

    dimension: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Local dense embeddings with Sentence Transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, revision: str | None = EMBEDDING_REVISION):
        # Imported here so tests using a fake embedder don't load PyTorch.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.revision = revision
        self._model = SentenceTransformer(model_name, revision=revision, device="cpu")
        get_dim = getattr(self._model, "get_embedding_dimension", None) or (
            self._model.get_sentence_embedding_dimension  # older sentence-transformers
        )
        self.dimension = int(get_dim())

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Vector index
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    document_id: str
    title: str
    position: int
    text: str
    score: float  # cosine similarity, roughly -1..1 (higher is better)


class VectorIndex:
    """A Qdrant collection holding one point per chunk."""

    def __init__(self, embedder: Embedder, storage_path: Path | None = None):
        self.embedder = embedder
        if storage_path is None:
            self.client = QdrantClient(":memory:")
        else:
            Path(storage_path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(storage_path))

    def rebuild(self, chunks: list[Chunk]) -> int:
        """Drop the collection and index ``chunks`` again. Returns the point count."""
        if not chunks:
            raise ValueError("Cannot build an index from zero chunks")
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("Chunk IDs must be unique")

        vectors = self.embedder.encode([c.text for c in chunks])
        if vectors.shape != (len(chunks), self.embedder.dimension):
            raise ValueError(f"Expected vectors of shape {(len(chunks), self.embedder.dimension)}")

        if self.client.collection_exists(COLLECTION_NAME):
            self.client.delete_collection(COLLECTION_NAME)
        self.client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=self.embedder.dimension, distance=models.Distance.COSINE
            ),
        )
        self.client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                models.PointStruct(
                    # Qdrant needs a UUID or int id; derive a stable one from chunk_id.
                    id=str(uuid5(NAMESPACE_URL, chunk.chunk_id)),
                    vector=vector.tolist(),
                    payload=asdict(chunk),
                )
                for chunk, vector in zip(chunks, vectors, strict=True)
            ],
        )
        return self.count()

    def count(self) -> int:
        if not self.client.collection_exists(COLLECTION_NAME):
            return 0
        return self.client.count(COLLECTION_NAME).count

    def search(self, question: str, top_k: int = TOP_K) -> list[SearchHit]:
        """Return the ``top_k`` most similar chunks, best first."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_vector = self.embedder.encode([question])[0]
        response = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector.tolist(),
            limit=top_k,
            with_payload=True,
        )
        return [
            SearchHit(
                chunk_id=p.payload["chunk_id"],
                document_id=p.payload["document_id"],
                title=p.payload["title"],
                position=int(p.payload["position"]),
                text=p.payload["text"],
                score=float(p.score),
            )
            for p in response.points
        ]

    def close(self) -> None:
        """Release the on-disk lock so another process can open the index."""
        self.client.close()


def build_index(
    kb_dir: Path = DEFAULT_KB_DIR,
    storage_path: Path | None = None,
    embedder: Embedder | None = None,
) -> VectorIndex:
    """Load, chunk, embed and index the knowledge base in one call."""
    index = VectorIndex(embedder or SentenceTransformerEmbedder(), storage_path)
    index.rebuild(build_chunks(kb_dir))
    return index


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the index and/or search it.")
    parser.add_argument("question", nargs="?", help="optional question to search for")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument(
        "--storage", type=Path, default=DEFAULT_STORAGE_PATH,
        help=f"where to persist the Qdrant index (default: {DEFAULT_STORAGE_PATH})",
    )
    args = parser.parse_args()

    index = build_index(storage_path=args.storage)
    print(
        f"Indexed {index.count()} chunks into '{COLLECTION_NAME}' at {args.storage}\n"
        f"  model={EMBEDDING_MODEL} revision={EMBEDDING_REVISION} dim={index.embedder.dimension}"
    )
    if args.question:
        print(f"\nTop {args.top_k} for: {args.question!r}")
        for rank, hit in enumerate(index.search(args.question, args.top_k), start=1):
            print(f"  {rank}. {hit.score:.3f}  [{hit.document_id}] {hit.chunk_id}")
    index.close()


if __name__ == "__main__":
    # Rebuild:  uv run python -m src.retrieval
    # Search:   uv run python -m src.retrieval "How do I report a duplicate charge?"
    main()
