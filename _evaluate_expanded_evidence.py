import json
import ollama
from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()

cases = [
    ("google", "google_seo_guide.md:53",
     "Какие конкретные факторы ранжирования использует Google?", 1),
    ("google", "google_seo_guide.md:53",
     "Как Google проверяет robots.txt?", 0),
    ("google", "google_seo_guide.md:31",
     "Является ли E-E-A-T прямым фактором ранжирования?", 2),
    ("google", "google_seo_guide.md:39",
     "Какие инструменты помогают анализировать скорость загрузки?", 2),
    ("google", "google_seo_guide.md:48",
     "Как проверить статус индексации URL в Search Console?", 2),
    ("yandex", "yandex_seo_guide.md:31",
     "Какие критерии Яндекс использует для оценки качества страницы?", 2),
    ("yandex", "yandex_seo_guide.md:32",
     "Как определить, что страница малоценная?", 2),
    ("yandex", "yandex_seo_guide.md:32",
     "Как исправить малоценную страницу?", 1),
    ("yandex", "yandex_seo_guide.md:44",
     "Как указать регион сайта?", 2),
    ("yandex", "yandex_seo_guide.md:59",
     "Какие инструменты Яндекс.Вебмастера помогают диагностировать сайт?", 2),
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
0 — нет конкретной информации для ответа.
1 — есть хотя бы один конкретный релевантный факт,
    но информации недостаточно для полноценного ответа.
2 — достаточно информации для содержательного ответа.

Правила:
- Оценивай соответствие именно заданному вопросу.
- Простого упоминания темы недостаточно.
- Не путай описание общего процесса с ответом
  о конкретных факторах, правилах или способах.
- Не считай один частный пример полным перечнем.
- Не добавляй сведения, которых нет во фрагменте.
- Оценка должна соответствовать объяснению.

Верни score и краткую причину на русском языке.
"""

correct = 0

for kb, doc_id, question, expected in cases:
    data = store.collections[kb].get(
        ids=[doc_id],
        include=["documents"],
    )

    if not data["documents"]:
        print(f"MISSING: {kb}/{doc_id}")
        continue

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"Вопрос: {question}\n\n"
                    f"Фрагмент:\n{data['documents'][0]}"
                ),
            },
        ],
        format=schema,
        options={"temperature": 0},
        stream=False,
    )

    result = json.loads(response.message.content)
    actual = result["score"]
    passed = actual == expected
    correct += int(passed)

    print(
        f"{kb} | {doc_id} | expected={expected} | "
        f"actual={actual} | {'PASS' if passed else 'FAIL'}"
    )
    print(result["reason"])
    print()

print(f"TOTAL: {correct}/{len(cases)} ({correct / len(cases):.1%})")
