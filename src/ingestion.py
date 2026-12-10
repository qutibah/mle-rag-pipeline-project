"""Load the Markdown knowledge base and split it into retrieval chunks.

Chunking strategy
-----------------
* Each source file has one ``# Title`` line followed by plain paragraphs.
* We never split inside a paragraph: paragraphs are packed greedily into a
  chunk until adding the next one would exceed ``max_words``.
* ``overlap_paragraphs`` repeats the last N paragraphs of a chunk at the start
  of the next one, so a fact that spans a boundary is still retrievable.
* The document title is kept as metadata *and* prepended to ``text`` so the
  embedding knows what topic the paragraph belongs to.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

DEFAULT_KB_DIR = Path("data/knowledge_base")


@dataclass(frozen=True)
class Document:
    document_id: str  # file name without ".md", e.g. "billing-refunds"
    title: str
    body: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # "<document_id>#<position>", unique across the corpus
    document_id: str
    title: str
    position: int  # 0-based order of the chunk inside its document
    text: str  # title + paragraphs; this is what gets embedded


def load_documents(kb_dir: Path = DEFAULT_KB_DIR) -> list[Document]:
    """Read every Markdown file in ``kb_dir`` (sorted for reproducibility)."""
    paths = sorted(Path(kb_dir).glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No Markdown files found in {kb_dir}")

    documents = []
    for path in paths:
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"{path.name} must start with a '# Title' line")
        title = lines[0][2:].strip()
        body = "\n".join(lines[1:]).strip()
        documents.append(Document(document_id=path.stem, title=title, body=body))
    return documents


def split_paragraphs(body: str) -> list[str]:
    """Split on blank lines and re-join hard-wrapped lines into one line."""
    blocks = [block.strip() for block in body.split("\n\n")]
    return [" ".join(block.split()) for block in blocks if block]


def chunk_document(
    doc: Document, max_words: int = 80, overlap_paragraphs: int = 0
) -> list[Chunk]:
    """Pack whole paragraphs into chunks of at most ``max_words`` words.

    A single paragraph longer than ``max_words`` becomes its own chunk rather
    than being cut mid-sentence.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_paragraphs < 0:
        raise ValueError("overlap_paragraphs cannot be negative")

    groups: list[list[str]] = []
    current: list[str] = []
    for paragraph in split_paragraphs(doc.body):
        words_so_far = sum(len(p.split()) for p in current)
        if current and words_so_far + len(paragraph.split()) > max_words:
            groups.append(current)
            current = current[-overlap_paragraphs:] if overlap_paragraphs else []
        current.append(paragraph)
    if current:
        groups.append(current)

    return [
        Chunk(
            chunk_id=f"{doc.document_id}#{position}",
            document_id=doc.document_id,
            title=doc.title,
            position=position,
            text=f"{doc.title}\n\n" + "\n\n".join(paragraphs),
        )
        for position, paragraphs in enumerate(groups)
    ]


def build_chunks(
    kb_dir: Path = DEFAULT_KB_DIR, max_words: int = 80, overlap_paragraphs: int = 0
) -> list[Chunk]:
    """Load the whole knowledge base and return every chunk."""
    return [
        chunk
        for doc in load_documents(kb_dir)
        for chunk in chunk_document(doc, max_words, overlap_paragraphs)
    ]


if __name__ == "__main__":
    # Quick look: `uv run python -m src.ingestion`
    chunks = build_chunks()
    print(f"{len(chunks)} chunks from {len({c.document_id for c in chunks})} documents\n")
    sample = chunks[0]
    print(f"Sample chunk {sample.chunk_id} (title={sample.title!r}, position={sample.position}):")
    print(sample.text)
