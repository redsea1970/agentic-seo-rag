from collections import Counter

from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())
comparisons = {"hybrid_vs_bm25": [], "hybrid_vs_vector": []}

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

    for comparison, method in (
        ("hybrid_vs_bm25", "bm25"),
        ("hybrid_vs_vector", "vector"),
    ):
        comparisons[comparison].append((ranks[method], ranks["hybrid"]))

for name, pairs in comparisons.items():
    outcomes = Counter(
        "improved" if new and (not old or new < old)
        else "worsened" if old and (not new or new > old)
        else "equal"
        for old, new in pairs
    )
    print(name, dict(outcomes))
