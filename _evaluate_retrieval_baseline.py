from collections import defaultdict

from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())
methods = ("bm25", "vector", "hybrid")
ranks = defaultdict(list)

for collection_name, query, heading in BENCHMARK:
    knowledge_base = (
        "google" if collection_name == "google_seo" else "yandex"
    )

    collection = retrieval.vector_store.collections[knowledge_base]
    data = collection.get(include=["documents"])

    target_ids = {
        doc_id
        for doc_id, document in zip(data["ids"], data["documents"])
        if f"### {heading}" in document.splitlines()
    }

    print(f"\n{knowledge_base.upper()} | {query}")

    for method in methods:
        results = retrieval.search(
            query=query,
            knowledge_base=knowledge_base,
            method=method,
            n_results=100,
        )

        rank = next(
            (
                position
                for position, item in enumerate(results, 1)
                if item["id"] in target_ids
            ),
            0,
        )

        ranks[method].append(rank)
        print(f"  {method.upper():7} rank={rank or 'NOT FOUND'}")

print("\n" + "=" * 65)
print("BASELINE RETRIEVAL METRICS")

for method in methods:
    values = ranks[method]
    total = len(BENCHMARK)
    hit1 = sum(rank == 1 for rank in values)
    hit3 = sum(0 < rank <= 3 for rank in values)
    mrr = sum(1 / rank if rank else 0 for rank in values) / total

    print(
        f"{method.upper():7} | "
        f"Hit@1={hit1}/{total} ({hit1 / total:.1%}) | "
        f"Hit@3={hit3}/{total} ({hit3 / total:.1%}) | "
        f"MRR={mrr:.4f}"
    )
