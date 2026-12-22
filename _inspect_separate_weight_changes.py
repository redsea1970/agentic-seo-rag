from agentic_seo_rag.retrieval import RRF_K, Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())
changes = {"improved": [], "worsened": [], "equal": []}

for collection_name, query, heading in BENCHMARK:
    kb = "google" if collection_name == "google_seo" else "yandex"
    data = retrieval.vector_store.collections[kb].get(include=["documents"])
    targets = {
        doc_id for doc_id, doc in zip(data["ids"], data["documents"])
        if f"### {heading}" in doc.splitlines()
    }

    bm25 = retrieval.search(query, kb, "bm25", 100)
    vector = retrieval.search(query, kb, "vector", 5)

    scores = {
        item["id"]: 1 / (RRF_K + position)
        for position, item in enumerate(bm25, 1)
    }
    weight = 0.15 if kb == "google" else 0.05

    for position, item in enumerate(vector, 1):
        scores[item["id"]] = scores.get(item["id"], 0) + (
            weight / (RRF_K + position)
        )

    hybrid = sorted(scores, key=scores.get, reverse=True)[:5]

    bm25_rank = next(
        (i for i, item in enumerate(bm25[:5], 1) if item["id"] in targets), 0
    )
    hybrid_rank = next(
        (i for i, item_id in enumerate(hybrid, 1) if item_id in targets), 0
    )

    quality = lambda rank: rank if rank else float("inf")
    category = (
        "improved" if quality(hybrid_rank) < quality(bm25_rank)
        else "worsened" if quality(hybrid_rank) > quality(bm25_rank)
        else "equal"
    )
    changes[category].append((kb, bm25_rank, hybrid_rank, query))

for category, items in changes.items():
    print(f"\n{category.upper()} ({len(items)})")
    for item in items:
        print(item)

print("\nTOTAL:", {key: len(value) for key, value in changes.items()})
