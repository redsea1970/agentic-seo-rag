from collections import defaultdict

from agentic_seo_rag.retrieval import RRF_K, Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())
weights = (1.0, 0.5, 0.25)
ranks = defaultdict(list)

for collection_name, query, heading in BENCHMARK:
    kb = "google" if collection_name == "google_seo" else "yandex"
    collection = retrieval.vector_store.collections[kb]
    data = collection.get(include=["documents"])
    targets = {
        doc_id for doc_id, doc in zip(data["ids"], data["documents"])
        if f"### {heading}" in doc.splitlines()
    }

    bm25 = retrieval.search(query, kb, "bm25", 100)
    vector = retrieval.search(query, kb, "vector", 100)

    for weight in weights:
        scores = {}

        for position, item in enumerate(bm25, 1):
            scores[item["id"]] = 1 / (RRF_K + position)

        for position, item in enumerate(vector, 1):
            scores[item["id"]] = scores.get(item["id"], 0) + (
                weight / (RRF_K + position)
            )

        ordered = sorted(scores, key=scores.get, reverse=True)
        target_rank = next(
            (i for i, item_id in enumerate(ordered, 1) if item_id in targets),
            0,
        )
        ranks[(kb, weight)].append(target_rank)

for kb in ("google", "yandex"):
    print(f"\n{kb.upper()} ({sum(1 for x in BENCHMARK if x[0] == kb + '_seo')} queries)")

    for weight in weights:
        values = ranks[(kb, weight)]
        total = len(values)
        hit1 = sum(r == 1 for r in values)
        hit3 = sum(0 < r <= 3 for r in values)
        mrr = sum(1 / r if r else 0 for r in values) / total

        print(
            f"Vector weight={weight:.2f} | "
            f"Hit@1={hit1}/{total} ({hit1 / total:.1%}) | "
            f"Hit@3={hit3}/{total} ({hit3 / total:.1%}) | "
            f"MRR={mrr:.4f}"
        )
