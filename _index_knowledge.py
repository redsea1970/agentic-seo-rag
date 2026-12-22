from agentic_seo_rag.config import settings
from agentic_seo_rag.document_loader import load_markdown_files, split_into_chunks
from agentic_seo_rag.vector_store import VectorStore

documents = load_markdown_files(settings.data_dir)
store = VectorStore()

for document in documents:
    chunks = split_into_chunks(
        document["text"],
        document["source"],
        settings.chunk_size,
        settings.chunk_overlap,
    )
    count = store.add_documents(chunks, document["knowledge_base"])
    print(f'{document["knowledge_base"]}: added {count} chunks')

print("Collection counts:")
for name, collection in store.collections.items():
    print(f"{name}: {collection.count()}")
