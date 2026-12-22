import json
import ollama

from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
collection = store.collections["google"]
data = collection.get(include=["documents"])

selected_ids = {
    "google_seo_guide.md:12",
    "google_seo_guide.md:40",
    "google_seo_guide.md:43",
}

question = "Какие факторы Google учитывает при выборе канонического URL?"

schema = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "enum": [0, 1, 2]},
        "reason": {"type": "string"},
    },
    "required": ["score", "reason"],
    "additionalProperties": False,
}

system_prompt = """
Оцени релевантность фрагмента конкретному вопросу.
Учитывай только сведения, прямо содержащиеся в тексте.
0 — нет полезных сведений.
1 — есть хотя бы один конкретный полезный факт,
    но ответ неполный.
2 — фрагмент достаточно полно отвечает на вопрос.
Верни score и краткую причину на русском языке.
"""

for doc_id, text in zip(data["ids"], data["documents"]):
    if doc_id not in selected_ids:
        continue

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Вопрос: {question}\n\nФрагмент:\n{text}",
            },
        ],
        format=schema,
        options={"temperature": 0},
        stream=False,
    )

    result = json.loads(response.message.content)
    print(f"\n{doc_id} | score={result['score']}")
    print(result["reason"])
