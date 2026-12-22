from pathlib import Path

import pytest

from agentic_seo_rag.document_loader import (
    load_markdown_files,
    split_into_chunks,
)


def test_load_markdown_files_separates_knowledge_bases(tmp_path: Path):
    (tmp_path / "google_seo_guide.md").write_text(
        "\ufeff# Google SEO\n\nGoogle content.",
        encoding="utf-8",
    )
    (tmp_path / "yandex_seo_guide.md").write_text(
        "\ufeff# Yandex SEO\n\nYandex content.",
        encoding="utf-8",
    )

    documents = load_markdown_files(tmp_path)

    assert len(documents) == 2
    assert {doc["knowledge_base"] for doc in documents} == {
        "google",
        "yandex",
    }
    assert all("\ufeff" not in doc["text"] for doc in documents)


def test_load_markdown_files_skips_empty_files(tmp_path: Path):
    (tmp_path / "google_seo_guide.md").write_text(
        "   ",
        encoding="utf-8",
    )

    assert load_markdown_files(tmp_path) == []


def test_load_markdown_files_rejects_unknown_markdown(tmp_path: Path):
    (tmp_path / "unknown.md").write_text(
        "# Unknown",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unknown knowledge base"):
        load_markdown_files(tmp_path)


def test_split_into_chunks_preserves_source_and_knowledge_base():
    chunks = split_into_chunks(
        "## 1. GOOGLE SEO\n\nGoogle indexing content.",
        "google_seo_guide.md",
    )

    assert chunks
    assert all(chunk["source"] == "google_seo_guide.md" for chunk in chunks)
    assert all(chunk["knowledge_base"] == "google" for chunk in chunks)
    assert all("## 1. GOOGLE SEO" in chunk["text"] for chunk in chunks)


def test_split_into_chunks_splits_long_paragraph():
    text = "A" * 2500

    chunks = split_into_chunks(
        text,
        "google_seo_guide.md",
        chunk_size=500,
        overlap=50,
    )

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 500 for chunk in chunks)
    assert all(chunk["knowledge_base"] == "google" for chunk in chunks)


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 101),
    ],
)
def test_split_into_chunks_rejects_invalid_sizes(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_into_chunks(
            "Some text.",
            "google_seo_guide.md",
            chunk_size=chunk_size,
            overlap=overlap,
        )


def test_split_into_chunks_rejects_unknown_source():
    with pytest.raises(ValueError, match="Unknown knowledge base source"):
        split_into_chunks("Some text.", "unknown.md")
