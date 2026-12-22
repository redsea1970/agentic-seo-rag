from agentic_seo_rag.retrieval import Retrieval, RRF_K
from agentic_seo_rag.vector_store import VectorStore

query = "Как сообщить Google, какой URL считать основным?"
heading = "Как указать каноническую страницу?"

retrieval = Retrieval(VectorStore())
data = retrieval.vector_store.collections["google"].get(
    include=["documents"]
)

targets = {
    doc_id for doc_id, doc in zip(data["ids"], data["documents"])
    if f"### {heading}" in doc.splitlines()
}

bm25 = retrieval.search(query, "google", "bm25", 100)
vector = retrieval.search(query, "google", "vector", 100)
hybrid = retrieval.search(query, "google", "hybrid", 100)

b_ranks = {x["id"]: i for i, x in enumerate(bm25, 1)}
v_ranks = {x["id"]: i for i, x in enumerate(vector, 1)}

print("TARGET CONTRIBUTION")
for target in targets:
    br = b_ranks.get(target)
    vr = v_ranks.get(target)
    bs = 1 / (RRF_K + br) if br else 0
    vs = 1 / (RRF_K + vr) if vr else 0
    print(f"{target}: BM25={br}, Vector={vr}")
    print(f"BM25 contribution={bs:.6f}, Vector contribution={vs:.6f}")
    print(f"Total RRF={bs + vs:.6f}")
    print("Hybrid rank:", next(
        (i for i, x in enumerate(hybrid, 1) if x["id"] == target), None
    ))

print("\nHYBRID TOP 15 CONTRIBUTIONS")
for i, item in enumerate(hybrid[:15], 1):
    br = b_ranks.get(item["id"])
    vr = v_ranks.get(item["id"])
    print(
        f"{i:2}. {item['id']} | BM25={br} | Vector={vr} | "
        f"RRF={item['score']:.6f} | TARGET={item['id'] in targets}"
    )
