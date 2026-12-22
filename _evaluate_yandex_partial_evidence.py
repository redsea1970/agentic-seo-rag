import json
import ollama

from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
data = store.collections["yandex"].get(include=["documents"])

cases = [
    ("yandex_seo_guide.md:5", 0),
    ("yandex_seo_guide.md:10", 1),
    ("yandex_seo_guide.md:7", 2),
]

question = "Какие директивы поддерживает Яндекс в robots.txt?"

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
Оцени, насколько фрагмент отвечает на вопрос.

Шкала:
0 — только упоминает robots.txt, поисковых роботов или обход сайта,
    но не содержит конкретных директив или правил их применения.
1 — прямо называет хотя бы одну конкретную директиву robots.txt
    Яндекса или объясняет правило её применения, но ответ неполный.
2 — содержит достаточный перечень директив и объясняет их назначение.

Не оценивай фрагмент по одному лишь упоминанию robots.txt.
Оценивай только содержание фрагмента.
Верни score и краткую причину на русском языке.
"""

for doc_id, expected in cases:
    text = data["documents"][data["ids"].index(doc_id)]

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

    print(
        f"{doc_id} | expected={expected} "
        f"| actual={result['score']}"
    )
    print(result["reason"])
    print()
