from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

retrieval = Retrieval(VectorStore())
query = "Как Google определяет канонический URL и выбирает главную страницу среди дублей?"

for method in ("bm25", "vector"):
    print(f"\n=== {method.upper()} TOP-10 ===")
    results = retrieval.search(
        query=query,
        knowledge_base="google",
        method=method,
        n_results=10,
    )
    for rank, item in enumerate(results, 1):
        print(
            f"{rank}. {item['id']} | "
            f"Score={item.get('score', 0):.6f} | "
            f"Distance={item.get('distance')}"
        )
