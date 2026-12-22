from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
collection = store.collections["google"]

data = collection.get(include=["documents", "metadatas"])

for doc_id, text in zip(data["ids"], data["documents"]):
    if any(term in text.lower() for term in ("canonical", "https", "редирект")):
        print(f"\n{'=' * 15} {doc_id} {'=' * 15}")
        print(text)
