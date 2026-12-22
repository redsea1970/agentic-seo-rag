import pytest

from agentic_seo_rag.retrieval import Retrieval, bm25, tokenize


class FakeCollection:
    def __init__(self, documents):
        self.documents = documents

    def get(self, include):
        return {
            "ids": [doc["id"] for doc in self.documents],
            "documents": [doc["text"] for doc in self.documents],
            "metadatas": [
                {
                    "source": doc["source"],
                    "knowledge_base": doc["knowledge_base"],
                }
                for doc in self.documents
            ],
        }


class FakeVectorStore:
    def __init__(self):
        self.collections = {
            "google": FakeCollection([
                {
                    "id": "g1",
                    "text": "Google indexing and crawling",
                    "source": "google_seo_guide.md",
                    "knowledge_base": "google",
                },
                {
                    "id": "g2",
                    "text": "Google ranking signals",
                    "source": "google_seo_guide.md",
                    "knowledge_base": "google",
                },
            ]),
            "yandex": FakeCollection([
                {
                    "id": "y1",
                    "text": "Yandex indexing and crawling",
                    "source": "yandex_seo_guide.md",
                    "knowledge_base": "yandex",
                },
            ]),
        }

    @staticmethod
    def _validate_knowledge_base(knowledge_base):
        if knowledge_base not in {"google", "yandex"}:
            raise ValueError("knowledge_base must be google or yandex")

    def search(self, query, knowledge_base, n_results):
        self._validate_knowledge_base(knowledge_base)
        results = {
            "google": [
                {
                    "id": "g2",
                    "text": "Google ranking signals",
                    "source": "google_seo_guide.md",
                    "knowledge_base": "google",
                    "distance": 0.1,
                },
            ],
            "yandex": [
                {
                    "id": "y1",
                    "text": "Yandex indexing and crawling",
                    "source": "yandex_seo_guide.md",
                    "knowledge_base": "yandex",
                    "distance": 0.2,
                },
            ],
        }
        return results[knowledge_base][:n_results]


@pytest.fixture
def retrieval():
    return Retrieval(FakeVectorStore())


def test_tokenize_supports_english_and_russian():
    assert tokenize("Google Яндекс SEO 2026") == [
        "google", "яндекс", "seo", "2026"
    ]


def test_bm25_returns_relevant_documents_first():
    documents = [
        {"id": "1", "text": "Completely unrelated content"},
        {"id": "2", "text": "Google indexing and crawling"},
    ]

    results = bm25("Google indexing", documents)

    assert results[0]["id"] == "2"
    assert results[0]["score"] > 0


def test_bm25_returns_empty_for_empty_query():
    assert bm25("   ", [{"id": "1", "text": "Google SEO"}]) == []


def test_bm25_returns_empty_for_empty_documents():
    assert bm25("Google SEO", []) == []


def test_bm25_returns_empty_when_no_terms_match():
    assert bm25(
        "Yandex",
        [{"id": "1", "text": "Google indexing"}],
    ) == []


def test_bm25_search_uses_only_selected_knowledge_base(retrieval):
    results = retrieval.search("Google indexing", "google", method="bm25")

    assert results
    assert all(item["knowledge_base"] == "google" for item in results)
    assert all(item["method"] == "bm25" for item in results)


def test_vector_search_returns_vector_method(retrieval):
    results = retrieval.search("Google ranking", "google", method="vector")

    assert len(results) == 1
    assert results[0]["id"] == "g2"
    assert results[0]["method"] == "vector"


def test_hybrid_search_combines_bm25_and_vector(retrieval):
    results = retrieval.search("Google ranking", "google", method="hybrid")

    assert results
    assert results[0]["id"] == "g2"
    assert results[0]["bm25_rank"] is not None
    assert results[0]["vector_rank"] == 1
    assert results[0]["method"] == "hybrid"


def test_hybrid_search_preserves_bm25_only_results(retrieval):
    results = retrieval.search("Google indexing", "google", method="hybrid")

    assert any(item["id"] == "g1" for item in results)


def test_hybrid_search_preserves_vector_only_results(retrieval):
    results = retrieval.search("Google ranking", "google", method="hybrid")

    vector_only = next(item for item in results if item["id"] == "g2")
    assert vector_only["vector_rank"] == 1


def test_yandex_search_does_not_return_google_documents(retrieval):
    results = retrieval.search("Yandex indexing", "yandex", method="hybrid")

    assert results
    assert all(item["knowledge_base"] == "yandex" for item in results)


@pytest.mark.parametrize("method", ["unknown", "", "BM25"])
def test_search_rejects_unknown_method(retrieval, method):
    with pytest.raises(ValueError, match="method"):
        retrieval.search("SEO", "google", method=method)


@pytest.mark.parametrize(
    ("query", "n_results"),
    [
        ("", 5),
        ("   ", 5),
        ("SEO", 0),
        ("SEO", -1),
    ],
)
def test_search_rejects_invalid_arguments(retrieval, query, n_results):
    with pytest.raises(ValueError):
        retrieval.search(query, "google", n_results=n_results)


def test_search_rejects_unknown_knowledge_base(retrieval):
    with pytest.raises(ValueError, match="knowledge_base"):
        retrieval.search("SEO", "bing")
