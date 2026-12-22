import pytest

from agentic_seo_rag.vector_store import VectorStore


class FakeCollection:
    def __init__(self):
        self.items = {}

    def count(self):
        return len(self.items)

    def upsert(self, ids, documents, embeddings, metadatas):
        for i, item_id in enumerate(ids):
            self.items[item_id] = {
                "text": documents[i],
                "metadata": metadatas[i],
                "embedding": embeddings[i],
            }

    def query(self, query_embeddings, n_results, include):
        items = list(self.items.items())[:n_results]
        return {
            "ids": [[item_id for item_id, _ in items]],
            "documents": [[item["text"] for _, item in items]],
            "metadatas": [[item["metadata"] for _, item in items]],
            "distances": [[0.1 for _ in items]],
        }


class FakeClient:
    def __init__(self, path):
        self.collections = {}

    def get_or_create_collection(self, name, metadata):
        return self.collections.setdefault(name, FakeCollection())


@pytest.fixture
def store(monkeypatch, tmp_path):
    import agentic_seo_rag.vector_store as module

    monkeypatch.setattr(
        module.chromadb,
        "PersistentClient",
        FakeClient,
    )

    instance = VectorStore(persist_dir=tmp_path)
    monkeypatch.setattr(
        instance,
        "_embed",
        lambda text: [0.1, 0.2, 0.3],
    )
    return instance


def make_chunk(knowledge_base="google"):
    source = f"{knowledge_base}_seo_guide.md"
    return {
        "source": source,
        "knowledge_base": knowledge_base,
        "text": f"Content for {knowledge_base}",
    }


def test_creates_two_independent_collections(store):
    assert set(store.collections) == {"google", "yandex"}
    assert store.collections["google"] is not store.collections["yandex"]


def test_add_documents_to_google_collection(store):
    count = store.add_documents([make_chunk("google")], "google")

    assert count == 1
    assert store.collections["google"].count() == 1
    assert store.collections["yandex"].count() == 0


def test_add_documents_to_yandex_collection(store):
    count = store.add_documents([make_chunk("yandex")], "yandex")

    assert count == 1
    assert store.collections["yandex"].count() == 1
    assert store.collections["google"].count() == 0


def test_rejects_mixed_knowledge_bases(store):
    with pytest.raises(ValueError, match="does not match"):
        store.add_documents([make_chunk("yandex")], "google")


def test_rejects_empty_chunk_text(store):
    chunk = make_chunk()
    chunk["text"] = " "

    with pytest.raises(ValueError, match="text must not be empty"):
        store.add_documents([chunk], "google")


def test_empty_batch_returns_zero(store):
    assert store.add_documents([], "google") == 0


def test_search_returns_source_and_knowledge_base(store):
    store.add_documents([make_chunk("google")], "google")

    results = store.search("Google SEO", "google")

    assert len(results) == 1
    assert results[0]["source"] == "google_seo_guide.md"
    assert results[0]["knowledge_base"] == "google"
    assert results[0]["text"] == "Content for google"
    assert results[0]["distance"] == 0.1


def test_search_does_not_read_other_collection(store):
    store.add_documents([make_chunk("google")], "google")
    store.add_documents([make_chunk("yandex")], "yandex")

    results = store.search("SEO", "google")

    assert all(item["knowledge_base"] == "google" for item in results)
    assert len(results) == 1


def test_empty_collection_returns_empty_list(store):
    assert store.search("SEO", "google") == []


@pytest.mark.parametrize("knowledge_base", ["bing", "", "Google"])
def test_rejects_unknown_knowledge_base(store, knowledge_base):
    with pytest.raises(ValueError, match="knowledge_base"):
        store.search("SEO", knowledge_base)


@pytest.mark.parametrize(
    ("query", "n_results"),
    [
        ("", 5),
        ("   ", 5),
        ("SEO", 0),
        ("SEO", -1),
    ],
)
def test_search_rejects_invalid_arguments(store, query, n_results):
    with pytest.raises(ValueError):
        store.search(query, "google", n_results)
