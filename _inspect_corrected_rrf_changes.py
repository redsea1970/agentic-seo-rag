from agentic_seo_rag.retrieval import RRF_K, Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())
improved, worsened, equal = [], [], []

def quality(rank):
    return rank if rank else float("inf")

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
    full_bm25 = retrieval.search(query, kb, "bm25", 100)

    scores = {}
    for position, item in enumerate(full_bm25, 1):
        scores[item["id"]] = 1 / (RRF_K + position)

    for position, item in enumerate(vector, 1):
        scores[item["id"]] = scores.get(item["id"], 0) + (
            0.25 / (RRF_K + position)
        )

    ordered = sorted(scores, key=scores.get, reverse=True)[:5]

    bm25_rank = next(
        (i for i, item in enumerate(bm25, 1) if item["id"] in targets), 0
    )
    weighted_rank = next(
        (i for i, item_id in enumerate(ordered, 1) if item_id in targets), 0
    )

    item = (kb, bm25_rank, weighted_rank, query)

    if quality(weighted_rank) < quality(bm25_rank):
        improved.append(item)
    elif quality(weighted_rank) > quality(bm25_rank):
        worsened.append(item)
    else:
        equal.append(item)

for title, items in (
    ("IMPROVED", improved),
    ("WORSENED", worsened),
    ("EQUAL", equal),
):
    print(f"\n{title} ({len(items)})")
    for item in items:
        print(item)

print(
    f"\nTOTAL: improved={len(improved)}, "
    f"worsened={len(worsened)}, equal={len(equal)}"
)
