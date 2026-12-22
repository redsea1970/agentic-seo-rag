from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

retrieval = Retrieval(VectorStore())

queries = {
    "google": "Какие факторы Google учитывает при выборе канонического URL?",
    "yandex": "Какие директивы robots.txt поддерживает Яндекс?",
}

for kb, query in queries.items():
    print(f"\n{'=' * 20} {kb.upper()} {'=' * 20}")
    results = retrieval.search(query, kb, "bm25", 5)

    for index, result in enumerate(results, 1):
        print(f"\n[{index}] ID={result['id']} SCORE={result['score']:.4f}")
        print(result["text"][:900])
