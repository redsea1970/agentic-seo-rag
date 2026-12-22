import json
import ollama

from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
data = store.collections["google"].get(include=["documents"])

doc_id = "google_seo_guide.md:12"
text = data["documents"][data["ids"].index(doc_id)]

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

Вопрос: Какие факторы Google учитывает при выборе канонического URL?

Различай:
- этапы процесса: группировка похожих страниц, выбор главной страницы;
- конкретные сигналы выбора: rel=canonical, редиректы, HTTPS,
  sitemap и другие непосредственно названные критерии.

Шкала:
0 — нет полезной информации по вопросу.
1 — есть полезная информация о процессе или хотя бы один
конкретный сигнал, но нет достаточного ответа о факторах.
2 — непосредственно перечислены или объяснены конкретные
сигналы выбора canonical URL в объёме, достаточном для ответа.

Само описание этапов процесса не может получить оценку 2.
Оценивай только содержание фрагмента.
Верни score и краткую причину на русском языке.
"""

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Фрагмент:\n{text}"},
    ],
    format=schema,
    options={"temperature": 0},
    stream=False,
)

result = json.loads(response.message.content)
print(f"{doc_id} | score={result['score']}")
print(result["reason"])
