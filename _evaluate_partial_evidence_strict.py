import json
import ollama

from agentic_seo_rag.vector_store import VectorStore

store = VectorStore()
data = store.collections["google"].get(include=["documents"])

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
Ты оцениваешь, насколько фрагмент отвечает на конкретный вопрос.

Главное правило: оценивай содержание ответа, а не тематическое
совпадение фрагмента с вопросом.

Сначала определи, какую именно информацию запрашивает вопрос.
Если вопрос спрашивает о факторах выбора canonical URL,
описание общего процесса нормализации само по себе
не является полным ответом.

Шкала:
0 — нет конкретного факта, отвечающего на запрошенную часть вопроса.
Тематическое совпадение без полезного ответа оценивай как 0.

1 — назван хотя бы один конкретный фактор или сигнал,
относящийся непосредственно к тому, что спрашивается,
но список или объяснение неполные.

2 — перечислены и объяснены основные запрошенные факторы;
фрагмент позволяет дать содержательный ответ на вопрос.

Не повышай оценку до 2 только потому, что фрагмент подробно
описывает смежную тему.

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
