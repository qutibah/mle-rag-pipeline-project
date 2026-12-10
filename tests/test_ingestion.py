from pathlib import Path

import pytest

from src.ingestion import Document, build_chunks, chunk_document, load_documents


def test_loads_every_knowledge_base_file():
    docs = load_documents()
    expected = {p.stem for p in Path("data/knowledge_base").glob("*.md")}
    assert {d.document_id for d in docs} == expected
    assert all(d.title and d.body for d in docs)


def test_chunks_keep_citation_metadata():
    chunks = build_chunks()
    assert len({c.chunk_id for c in chunks}) == len(chunks)  # ids are unique
    for chunk in chunks:
        assert chunk.chunk_id == f"{chunk.document_id}#{chunk.position}"
        assert chunk.text.startswith(chunk.title)


def test_every_document_word_survives_chunking():
    for doc in load_documents():
        chunk_text = " ".join(c.text for c in chunk_document(doc, max_words=20))
        for word in doc.body.split():
            assert word in chunk_text


def test_paragraphs_are_never_split_and_respect_size():
    doc = Document("demo", "Demo", "one two three\n\nfour five\n\nsix seven eight nine")
    chunks = chunk_document(doc, max_words=5)
    bodies = [c.text.split("\n\n", 1)[1] for c in chunks]
    assert bodies == ["one two three\n\nfour five", "six seven eight nine"]
    assert [c.position for c in chunks] == [0, 1]


def test_overlap_repeats_last_paragraph():
    doc = Document("demo", "Demo", "a b c\n\nd e f\n\ng h i")
    chunks = chunk_document(doc, max_words=6, overlap_paragraphs=1)
    assert "d e f" in chunks[0].text and "d e f" in chunks[1].text


def test_rejects_invalid_settings():
    doc = Document("demo", "Demo", "text")
    with pytest.raises(ValueError):
        chunk_document(doc, max_words=0)
