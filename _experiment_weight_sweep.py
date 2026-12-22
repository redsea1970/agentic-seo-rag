from agentic_seo_rag.retrieval import RRF_K, Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())
weights = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0)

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
    prepared.append((targets, bm25, vector))

print("WEIGHT SWEEP: FULL BM25 + VECTOR TOP-5, FINAL TOP-5")

for weight in weights:
    ranks = []

    for targets, bm25, vector in prepared:
        scores = {}

        for position, item in enumerate(bm25, 1):
            scores[item["id"]] = 1 / (RRF_K + position)

        for position, item in enumerate(vector, 1):
            scores[item["id"]] = scores.get(item["id"], 0) + (
                weight / (RRF_K + position)
            )

        ordered = sorted(scores, key=scores.get, reverse=True)[:5]
        rank = next(
            (i for i, item_id in enumerate(ordered, 1) if item_id in targets),
            0,
        )
        ranks.append(rank)

    total = len(ranks)
    hit1 = sum(r == 1 for r in ranks)
    hit3 = sum(0 < r <= 3 for r in ranks)
    mrr = sum(1 / r if r else 0 for r in ranks) / total

    print(
        f"Weight={weight:.2f} | "
        f"Hit@1={hit1}/{total} ({hit1 / total:.1%}) | "
        f"Hit@3={hit3}/{total} ({hit3 / total:.1%}) | "
        f"MRR={mrr:.4f}"
    )
