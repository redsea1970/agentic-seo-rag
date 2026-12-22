import math
import re
from collections import Counter

from agentic_seo_rag.config import settings
from agentic_seo_rag.vector_store import VectorStore


RRF_K = 60


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zа-яё0-9]+", text.lower())


def bm25(
    query: str,
    documents: list[dict],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict]:
    query_tokens = tokenize(query)

    if not query_tokens or not documents:
        return []

    tokenized_documents = [
        tokenize(document["text"]) for document in documents
    ]

    avg_length = (
        sum(map(len, tokenized_documents)) / len(tokenized_documents)
    )

    if avg_length == 0:
        return []

    document_frequency = Counter(
        token
        for tokens in tokenized_documents
        for token in set(tokens)
    )

    scores = []

    for index, tokens in enumerate(tokenized_documents):
        frequencies = Counter(tokens)
        score = 0.0

        for token in query_tokens:
            frequency = frequencies[token]

            if frequency == 0:
                continue

            df = document_frequency[token]
            idf = math.log(
                1 + (
                    len(documents) - df + 0.5
                ) / (df + 0.5)
            )

            denominator = frequency + k1 * (
                1 - b + b * len(tokens) / avg_length
            )

            score += (
                idf
                * frequency
                * (k1 + 1)
                / denominator
            )

        if score > 0:
            result = documents[index].copy()
            result["score"] = score
            scores.append(result)

    return sorted(
        scores,
        key=lambda item: item["score"],
        reverse=True,
    )


class Retrieval:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def _get_documents(self, knowledge_base: str) -> list[dict]:
        self.vector_store._validate_knowledge_base(knowledge_base)

        collection = self.vector_store.collections[knowledge_base]

        result = collection.get(
            include=["documents", "metadatas"],
        )

        documents = []

        for index, text in enumerate(result["documents"]):
            metadata = result["metadatas"][index]

            documents.append({
                "id": result["ids"][index],
                "text": text,
                "source": metadata["source"],
                "knowledge_base": metadata["knowledge_base"],
            })

        return documents

    def search(
        self,
        query: str,
        knowledge_base: str,
        method: str = "hybrid",
        n_results: int = settings.retrieval_top_k,
    ) -> list[dict]:
        self.vector_store._validate_knowledge_base(knowledge_base)

        if not query or not query.strip():
            raise ValueError("query must not be empty")

        if method not in {"bm25", "vector", "hybrid"}:
            raise ValueError("method must be bm25, vector, or hybrid")

        if n_results <= 0:
            raise ValueError("n_results must be positive")

        if method == "vector":
            results = self.vector_store.search(
                query,
                knowledge_base,
                n_results,
            )
            for result in results:
                result["method"] = "vector"
            return results

        documents = self._get_documents(knowledge_base)
        bm25_results = bm25(query, documents)

        if method == "bm25":
            return [
                {
                    **result,
                    "method": "bm25",
                    "bm25_rank": rank,
                }
                for rank, result in enumerate(
                    bm25_results[:n_results],
                    start=1,
                )
            ]

        vector_results = self.vector_store.search(
            query,
            knowledge_base,
            n_results,
        )

        scores = {}

        for rank, result in enumerate(bm25_results, start=1):
            item_id = result["id"]
            scores[item_id] = {
                **result,
                "score": 1 / (RRF_K + rank),
                "bm25_rank": rank,
                "vector_rank": None,
                "distance": None,
            }

        for rank, result in enumerate(vector_results, start=1):
            item_id = result["id"]

            if item_id not in scores:
                scores[item_id] = {
                    **result,
                    "score": 0.0,
                    "bm25_rank": None,
                    "vector_rank": None,
                }

            scores[item_id]["score"] += 1 / (RRF_K + rank)
            scores[item_id]["vector_rank"] = rank
            scores[item_id]["distance"] = result["distance"]

        results = sorted(
            scores.values(),
            key=lambda item: item["score"],
            reverse=True,
        )

        return [
            {**result, "method": "hybrid"}
            for result in results[:n_results]
        ]
