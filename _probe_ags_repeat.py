import json
import ollama
from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
doc = store.collections["yandex"].get(
    ids=["yandex_seo_guide.md:53"],
    include=["documents"],
)["documents"][0]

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

schema = {
    "type": "object",
    "properties": {
        "score": {"type": "integer", "enum": [0, 1, 2]},
        "reason": {"type": "string"},
    },
    "required": ["score", "reason"],
    "additionalProperties": False,
}

question = "Что такое фильтр АГС и за что он применяется?"

for run in range(1, 4):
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
    print(f"RUN {run}: score={result['score']}")
    print(result["reason"])
    print()
