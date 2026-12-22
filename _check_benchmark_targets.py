from collections import Counter

from agentic_seo_rag.vector_store import VectorStore
from tests.retrieval_benchmark import BENCHMARK

store = VectorStore()
collections = store.collections

found = 0
missing = []

for collection_name, query, heading in BENCHMARK:
    knowledge_base = (
        "google" if collection_name == "google_seo" else "yandex"
    )
    collection = collections[knowledge_base]
    data = collection.get(include=["documents"])

    target = f"### {heading}"
    matches = [
        doc_id
        for doc_id, document in zip(data["ids"], data["documents"])
        if target in document.splitlines()
    ]

    if matches:
        found += 1
    else:
        missing.append((collection_name, heading))

print(f"Targets found: {found}/{len(BENCHMARK)}")
print(f"Missing targets: {len(missing)}")

for collection, heading in missing:
    print(f"MISSING: {collection} | {heading}")
