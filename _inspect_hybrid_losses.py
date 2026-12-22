from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())

for collection_name, query, heading in BENCHMARK:
    kb = "google" if collection_name == "google_seo" else "yandex"
    collection = retrieval.vector_store.collections[kb]
    data = collection.get(include=["documents"])
    targets = {
        doc_id for doc_id, doc in zip(data["ids"], data["documents"])
        if f"### {heading}" in doc.splitlines()
    }

    ranks = {}
    for method in ("bm25", "vector", "hybrid"):
        results = retrieval.search(query, kb, method, n_results=100)
        ranks[method] = next(
            (i for i, item in enumerate(results, 1) if item["id"] in targets),
            0,
        )

    if ranks["bm25"] and (
        not ranks["hybrid"] or ranks["hybrid"] > ranks["bm25"]
    ):
        print(
            f"{kb.upper()} | BM25={ranks['bm25']} "
            f"Hybrid={ranks['hybrid'] or 'NOT FOUND'} | {query}"
        )
