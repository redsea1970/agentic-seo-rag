import json
import ollama
from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
doc = store.collections["google"].get(
    ids=["google_seo_guide.md:49"],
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

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {"role": "system", "content":
         "Оцени соответствие фрагмента вопросу: "
         "0 — полезной информации нет; "
         "1 — есть полезная, но неполная информация; "
         "2 — фрагмент содержит содержательный ответ. "
         "Не требуй сведений, которые вопрос не запрашивает. "
         "Не добавляй факты от себя."},
        {"role": "user", "content":
         "Вопрос: Какие способы ускорения индексации Google существуют, "
         "каковы ограничения каждого способа и сколько времени занимает "
         "индексация после их применения?\n\n"
         f"Фрагмент:\n{doc}"},
    ],
    format=schema,
    options={"temperature": 0},
    stream=False,
)

result = json.loads(response.message.content)
print("EXPECTED: 1")
print("ACTUAL:", result["score"])
print("REASON:", result["reason"])