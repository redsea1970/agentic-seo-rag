from agentic_seo_rag.retrieval import RRF_K, Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())

for collection_name, query, heading in BENCHMARK:
    kb = "google" if collection_name == "google_seo" else "yandex"
    data = retrieval.vector_store.collections[kb].get(
        include=["documents"]
    )
    targets = {
        doc_id for doc_id, doc in zip(data["ids"], data["documents"])
        if f"### {heading}" in doc.splitlines()
    }

    bm25 = retrieval.search(query, kb, "bm25", 5)
    vector = retrieval.search(query, kb, "vector", 5)

    scores = {}
    for position, item in enumerate(bm25, 1):
        scores[item["id"]] = 1 / (RRF_K + position)

    for position, item in enumerate(vector, 1):
        scores[item["id"]] = scores.get(item["id"], 0) + (
            0.5 / (RRF_K + position)
        )

    ordered = sorted(scores, key=scores.get, reverse=True)

    bm25_rank = next(
        (i for i, item in enumerate(bm25, 1) if item["id"] in targets), 0
    )
    hybrid_rank = next(
        (i for i, item_id in enumerate(ordered, 1) if item_id in targets), 0
    )

    if bm25_rank != hybrid_rank:
        print(
            f"{kb.upper()} | BM25={bm25_rank or 'MISS'} "
            f"| Weighted RRF={hybrid_rank or 'MISS'}"
        )
        print(f"  {query}")
