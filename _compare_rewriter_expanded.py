from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

queries = {
    "original": "Как Google определяет канонический URL и выбирает главную страницу среди дублей?",
    "expanded": "Как Google определяет главную страницу и выбирает канонический URL среди дублей страниц с похожим контентом в кластере?",
}

retrieval = Retrieval(VectorStore())

for label, query in queries.items():
    print(f"\n=== {label} ===")
    results = retrieval.search(
        query=query,
        knowledge_base="google",
        method="hybrid",
        n_results=5,
    )

    for rank, item in enumerate(results, 1):
        print(
            f"{rank}. {item['id']} | "
            f"BM25={item.get('bm25_rank')} | "
            f"Vector={item.get('vector_rank')} | "
            f"Score={item['score']:.6f}"
        )
