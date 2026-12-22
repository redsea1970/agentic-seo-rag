import json
import ollama
from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()

cases = [
    ("google", "google_seo_guide.md:16",
     "Как тематическая группировка страниц помогает Google?", 2),
    ("google", "google_seo_guide.md:16",
     "Как Google определяет частоту изменений разных каталогов?", 1),
    ("google", "google_seo_guide.md:24",
     "Как Яндекс проверяет robots.txt?", 0),
    ("google", "google_seo_guide.md:37",
     "Какой принцип индексирования Google применяет к мобильным версиям?", 2),
    ("yandex", "yandex_seo_guide.md:16",
     "Какими способами можно ускорить индексирование в Яндексе?", 2),
    ("yandex", "yandex_seo_guide.md:20",
     "Какие проблемы вызывают дубли страниц?", 2),
    ("yandex", "yandex_seo_guide.md:35",
     "Из каких элементов состоит сниппет Яндекса?", 2),
    ("yandex", "yandex_seo_guide.md:42",
     "Как Яндекс обрабатывает JavaScript и какие настройки доступны?", 2),
    ("yandex", "yandex_seo_guide.md:53",
     "Что такое фильтр АГС и за что он применяется?", 2),
    ("yandex", "yandex_seo_guide.md:53",
     "Как настроить robots.txt для управления обходом сайта?", 0),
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

correct = 0
results = []

for kb, doc_id, question, expected in cases:
    data = store.collections[kb].get(
        ids=[doc_id],
        include=["documents"],
    )

    if not data["documents"]:
        print(f"MISSING: {kb} | {doc_id}")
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
    results.append((expected, actual))

    print(
        f"{kb} | {doc_id} | expected={expected} | "
        f"actual={actual} | {'PASS' if passed else 'FAIL'}"
    )
    print(result["reason"])
    print()

print(f"TOTAL: {correct}/{len(results)} ({correct / len(results):.1%})")

for grade in (0, 1, 2):
    group = [(e, a) for e, a in results if e == grade]
    if group:
        matches = sum(e == a for e, a in group)
        print(f"GRADE {grade}: {matches}/{len(group)}")
