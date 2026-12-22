from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

retrieval = Retrieval(VectorStore())

queries = [
    "Как Google определяет канонический URL и выбирает главную страницу среди дублей?",
    "Что такое каноническая страница? Как Google объединяет страницы с похожим контентом в кластер и выбирает главную?"
]

for query in queries:
    print("\n" + "=" * 80)
    print("QUERY:", query)

    for method in ("bm25", "vector"):
        results = retrieval.search(query, "google", method=method, n_results=5)
        print(f"\n--- {method.upper()} ---")

        for rank, item in enumerate(results, 1):
            print(f"{rank}. {item['id']}")
            if method == "vector":
                print("distance:", round(item["distance"], 4))
            print(item["text"][:350].replace("\n", " "))
