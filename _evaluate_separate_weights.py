from agentic_seo_rag.retrieval import RRF_K, Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())

strategies = {
    "BM25": {"google": 0.0, "yandex": 0.0},
    "UNIFORM_015": {"google": 0.15, "yandex": 0.15},
    "SEPARATE": {"google": 0.15, "yandex": 0.05},
}

prepared = []

for collection_name, query, heading in BENCHMARK:
    kb = "google" if collection_name == "google_seo" else "yandex"
    data = retrieval.vector_store.collections[kb].get(
        include=["documents"]
    )
    targets = {
        doc_id for doc_id, doc in zip(data["ids"], data["documents"])
        if f"### {heading}" in doc.splitlines()
    }

    bm25 = retrieval.search(query, kb, "bm25", 100)
    vector = retrieval.search(query, kb, "vector", 5)
    prepared.append((kb, targets, bm25, vector))

for name, weights in strategies.items():
    ranks = []

    for kb, targets, bm25, vector in prepared:
        weight = weights[kb]
        scores = {
            item["id"]: 1 / (RRF_K + position)
            for position, item in enumerate(bm25, 1)
        }

        for position, item in enumerate(vector, 1):
            scores[item["id"]] = scores.get(item["id"], 0) + (
                weight / (RRF_K + position)
            )

        ordered = sorted(scores, key=scores.get, reverse=True)[:5]
        rank = next(
            (i for i, item_id in enumerate(ordered, 1)
             if item_id in targets),
            0,
        )
        ranks.append(rank)

    total = len(ranks)
    hit1 = sum(r == 1 for r in ranks)
    hit3 = sum(0 < r <= 3 for r in ranks)
    mrr = sum(1 / r if r else 0 for r in ranks) / total

    print(
        f"{name} | Hit@1={hit1}/{total} ({hit1 / total:.1%}) | "
        f"Hit@3={hit3}/{total} ({hit3 / total:.1%}) | MRR={mrr:.4f}"
    )
