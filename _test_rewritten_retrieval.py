from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

query = "Google's Canonical URL Selection and Primary Page Determination: Algorithms Explained"

retrieval = Retrieval(VectorStore())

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
    print(item["text"][:250].replace("\n", " "))
    print()
