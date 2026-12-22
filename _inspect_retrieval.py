from agentic_seo_rag.vector_store import VectorStore
from agentic_seo_rag.retrieval import Retrieval

store = VectorStore()
retrieval = Retrieval(store)

question = "Как Google определяет канонический URL и выбирает главную страницу среди дублей?"
results = retrieval.search(question, "google", method="hybrid", n_results=5)

for rank, item in enumerate(results, 1):
    print(f"\n--- RANK {rank} ---")
    print("ID:", item["id"])
    print("Score:", round(item["score"], 6))
    print("BM25 rank:", item["bm25_rank"])
    print("Vector rank:", item["vector_rank"])
    print(item["text"])
