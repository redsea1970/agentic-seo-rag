import json
import ollama

from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()

cases = [
    ("google", "google_seo_guide.md:40",
     "Какие факторы Google учитывает при выборе canonical URL?", 0),
    ("google", "google_seo_guide.md:12",
     "Какие факторы Google учитывает при выборе canonical URL?", 1),
    ("google", "google_seo_guide.md:13",
     "Как указать Google каноническую страницу?", 2),
    ("yandex", "yandex_seo_guide.md:5",
     "Какие директивы поддерживает Яндекс в robots.txt?", 0),
    ("yandex", "yandex_seo_guide.md:10",
     "Какие директивы поддерживает Яндекс в robots.txt?", 1),
    ("yandex", "yandex_seo_guide.md:7",
     "Какие директивы поддерживает Яндекс в robots.txt?", 2),
]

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
Оцени, насколько данный фрагмент помогает ответить на заданный вопрос.

Шкала:
0 — фрагмент не содержит конкретной информации, полезной для ответа.
1 — фрагмент содержит хотя бы один конкретный релевантный факт,
    но информации недостаточно для полноценного ответа.
2 — фрагмент содержит достаточно релевантной информации
    для содержательного ответа.

Правила:
- Оценивай соответствие фрагмента именно заданному вопросу.
- Простого упоминания темы или связанных терминов недостаточно.
- Не путай описание общего процесса с ответом на вопрос
  о конкретных факторах, правилах или способах.
- Не считай один частный пример полным перечнем.
- Не добавляй сведения, которых нет во фрагменте.
- Числовая оценка должна соответствовать объяснению.

Верни score и краткую причину на русском языке.
"""

for knowledge_base, doc_id, question, expected in cases:
    data = store.collections[knowledge_base].get(
        ids=[doc_id],
        include=["documents"],
    )

    if not data["documents"]:
        print(f"MISSING: {knowledge_base}/{doc_id}")
        continue

    text = data["documents"][0]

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
    actual = result["score"]

    print(
        f"{knowledge_base} | {doc_id} | "
        f"expected={expected} | actual={actual} | "
        f"{'PASS' if expected == actual else 'FAIL'}"
    )
    print(result["reason"])
    print()
