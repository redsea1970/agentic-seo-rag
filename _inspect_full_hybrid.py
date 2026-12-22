from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

retrieval = Retrieval(VectorStore())
query = "Как Google определяет канонический URL и выбирает главную страницу среди дублей?"

results = retrieval.search(
    query=query,
    knowledge_base="google",
    method="hybrid",
    n_results=66,
)

for rank, item in enumerate(results, 1):
    if rank <= 15 or item["id"].endswith(":12"):
        print(
            f"{rank}. {item['id']} | "
            f"BM25={item.get('bm25_rank')} | "
            f"Vector={item.get('vector_rank')} | "
            f"RRF={item['score']:.6f}"
        )
