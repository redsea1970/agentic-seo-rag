from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

retrieval = Retrieval(VectorStore())

for kb in ("google", "yandex"):
    cases = [x for x in BENCHMARK if x[0] == kb + "_seo"]
    ranks = []

    for _, query, heading in cases:
        data = retrieval.vector_store.collections[kb].get(
            include=["documents"]
        )
        targets = {
            doc_id for doc_id, doc in zip(data["ids"], data["documents"])
            if f"### {heading}" in doc.splitlines()
        }
        results = retrieval.search(query, kb, "bm25", 5)
        rank = next(
            (i for i, item in enumerate(results, 1)
             if item["id"] in targets),
            0,
        )
        ranks.append(rank)

    total = len(ranks)
    hit1 = sum(r == 1 for r in ranks)
    hit3 = sum(0 < r <= 3 for r in ranks)
    mrr = sum(1 / r if r else 0 for r in ranks) / total

    print(
        f"{kb.upper()} BM25 TOP-5 | "
        f"Hit@1={hit1}/{total} ({hit1 / total:.1%}) | "
        f"Hit@3={hit3}/{total} ({hit3 / total:.1%}) | "
        f"MRR={mrr:.4f}"
    )

total = len(BENCHMARK)
ranks = []

for collection_name, query, heading in BENCHMARK:
    kb = "google" if collection_name == "google_seo" else "yandex"
    data = retrieval.vector_store.collections[kb].get(
        include=["documents"]
    )
    targets = {
        doc_id for doc_id, doc in zip(data["ids"], data["documents"])
        if f"### {heading}" in doc.splitlines()
    }
    results = retrieval.search(query, kb, "bm25", 5)
    rank = next(
        (i for i, item in enumerate(results, 1)
         if item["id"] in targets),
        0,
    )
    ranks.append(rank)

hit1 = sum(r == 1 for r in ranks)
hit3 = sum(0 < r <= 3 for r in ranks)
mrr = sum(1 / r if r else 0 for r in ranks) / total

print(
    f"ALL BM25 TOP-5 | Hit@1={hit1}/{total} ({hit1 / total:.1%}) | "
    f"Hit@3={hit3}/{total} ({hit3 / total:.1%}) | MRR={mrr:.4f}"
)
