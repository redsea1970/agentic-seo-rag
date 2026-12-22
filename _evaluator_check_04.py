import json
import ollama
from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
doc = store.collections["yandex"].get(
    ids=["yandex_seo_guide.md:16"],
    include=["documents"],
)["documents"][0]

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
Оцени, насколько фрагмент помогает ответить на вопрос.
0 — конкретной полезной информации нет.
1 — есть хотя бы один полезный факт, но ответа недостаточно.
2 — информации достаточно для содержательного ответа.
Оценивай только содержание фрагмента и соответствие вопросу.
Не требуй перечисления сведений, о которых вопрос не спрашивает.
Не добавляй факты от себя.
Верни score и краткую причину на русском языке.
"""

question = "Какие способы ускорения индексирования перечислены в тексте?"

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Вопрос: {question}\n\nФрагмент:\n{doc}",
        },
    ],
    format=schema,
    options={"temperature": 0},
    stream=False,
)

result = json.loads(response.message.content)
print("EXPECTED: 2")
print("ACTUAL:", result["score"])
print("REASON:", result["reason"])
