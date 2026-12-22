from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

retrieval = Retrieval(VectorStore())

query = "Что такое каноническая страница? Как Google объединяет страницы с похожим контентом в кластер и выбирает главную?"

results = retrieval.search(query, "google", method="hybrid", n_results=5)

for rank, item in enumerate(results, 1):
    print(f"\n--- RANK {rank} ---")
    print("ID:", item["id"])
    print("RRF:", round(item["score"], 6))
    print("BM25 rank:", item["bm25_rank"])
    print("Vector rank:", item["vector_rank"])
    print(item["text"][:500])
