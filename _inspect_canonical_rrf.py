from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

query = "Как сообщить Google, какой URL считать основным?"
heading = "Как указать каноническую страницу?"

retrieval = Retrieval(VectorStore())
store = retrieval.vector_store
collection = store.collections["google"]
data = collection.get(include=["documents"])

targets = {
    doc_id for doc_id, doc in zip(data["ids"], data["documents"])
    if f"### {heading}" in doc.splitlines()
}

bm25 = retrieval.search(query, "google", "bm25", 100)
vector = retrieval.search(query, "google", "vector", 100)
hybrid = retrieval.search(query, "google", "hybrid", 10)

def rank(results, target_ids):
    return next(
        (i for i, item in enumerate(results, 1) if item["id"] in target_ids),
        None,
    )

print("TARGET RANKS")
print("BM25:", rank(bm25, targets))
print("Vector:", rank(vector, targets))
print("\nHYBRID TOP 10")

for i, item in enumerate(hybrid, 1):
    bm25_rank = next(
        (j for j, x in enumerate(bm25, 1) if x["id"] == item["id"]), None
    )
    vector_rank = next(
        (j for j, x in enumerate(vector, 1) if x["id"] == item["id"]), None
    )
    print(
        f"{i:2}. {item['id']} | "
        f"BM25 rank={bm25_rank} | Vector rank={vector_rank} | "
        f"TARGET={item['id'] in targets}"
    )
    print("    ", item["text"][:180].replace("\n", " "))
