from pathlib import Path

import chromadb
import ollama

from agentic_seo_rag.config import settings


class VectorStore:
    def __init__(
        self,
        persist_dir: Path = settings.chroma_dir,
        embedding_model: str = settings.embedding_model,
    ):
        self.embedding_model = embedding_model
        self.client = chromadb.PersistentClient(path=str(persist_dir))

        self.collections = {
            knowledge_base: self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            for knowledge_base, collection_name in settings.collections.items()
        }

    @staticmethod
    def _validate_knowledge_base(knowledge_base: str) -> None:
        if knowledge_base not in settings.collections:
            raise ValueError(
                "knowledge_base must be 'google' or 'yandex'"
            )

    def _embed(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("text must not be empty")

        response = ollama.embed(
            model=self.embedding_model,
            input=text,
        )
        return response["embeddings"][0]

    def add_documents(
        self,
        chunks: list[dict],
        knowledge_base: str,
    ) -> int:
        self._validate_knowledge_base(knowledge_base)

        if not chunks:
            return 0

        for chunk in chunks:
            if chunk.get("knowledge_base") != knowledge_base:
                raise ValueError(
                    "Chunk knowledge_base does not match target collection"
                )
            if not chunk.get("text", "").strip():
                raise ValueError("Chunk text must not be empty")
            if not chunk.get("source"):
                raise ValueError("Chunk source must not be empty")

        collection = self.collections[knowledge_base]

        ids = [
            f"{chunk['source']}:{index}"
            for index, chunk in enumerate(chunks)
        ]
        texts = [chunk["text"] for chunk in chunks]
        embeddings = [self._embed(text) for text in texts]
        metadatas = [
            {
                "source": chunk["source"],
                "knowledge_base": knowledge_base,
            }
            for chunk in chunks
        ]

        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def search(
        self,
        query: str,
        knowledge_base: str,
        n_results: int = settings.retrieval_top_k,
    ) -> list[dict]:
        self._validate_knowledge_base(knowledge_base)

        if not query or not query.strip():
            raise ValueError("query must not be empty")
        if n_results <= 0:
            raise ValueError("n_results must be positive")

        collection = self.collections[knowledge_base]

        if collection.count() == 0:
            return []

        result = collection.query(
            query_embeddings=[self._embed(query)],
            n_results=min(n_results, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        documents = []
        for index, text in enumerate(result["documents"][0]):
            metadata = result["metadatas"][0][index]
            documents.append({
                "id": result["ids"][0][index],
                "text": text,
                "source": metadata["source"],
                "knowledge_base": metadata["knowledge_base"],
                "distance": result["distances"][0][index],
            })

        return documents
