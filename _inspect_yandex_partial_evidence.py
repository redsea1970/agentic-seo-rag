from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
data = store.collections["yandex"].get(include=["documents"])

terms = ("robots.txt", "disallow", "allow", "clean-param", "crawl-delay")

for doc_id, text in zip(data["ids"], data["documents"]):
    if any(term in text.lower() for term in terms):
        print(f"\n{'=' * 15} {doc_id} {'=' * 15}")
        print(text)
