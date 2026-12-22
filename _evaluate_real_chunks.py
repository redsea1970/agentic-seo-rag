import json
import ollama

from agentic_seo_rag.retrieval import Retrieval
from agentic_seo_rag.vector_store import VectorStore

retrieval = Retrieval(VectorStore())

queries = {
    "google": "Как Google определяет canonical URL?",
    "yandex": "Какие директивы robots.txt поддерживает Яндекс?",
}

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
Ты оцениваешь релевантность найденного фрагмента SEO-базы знаний
конкретному вопросу пользователя.

Оценивай только информацию, которая действительно содержится
во фрагменте. Не додумывай отсутствующие факты.

Шкала:
0 — фрагмент не содержит полезных для ответа сведений.
1 — содержит хотя бы один конкретный полезный факт,
    но не объясняет ответ полностью.
2 — содержит достаточное объяснение и прямо отвечает на вопрос.

Верни score и краткую причину на русском языке.
"""

for kb, question in queries.items():
    results = retrieval.search(question, kb, "bm25", 5)

    print(f"\n{'=' * 20} {kb.upper()} {'=' * 20}")

    for index, result in enumerate(results, 1):
        response = ollama.chat(
            model="qwen2.5:3b",
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": (
                        f"Вопрос: {question}\n\n"
                        f"Фрагмент:\n{result['text']}"
                    ),
                },
            ],
            format=schema,
            options={"temperature": 0},
            stream=False,
        )

        evaluation = json.loads(response.message.content)

        print(
            f"[{index}] {result['id']} | "
            f"score={evaluation['score']} | "
            f"{evaluation['reason']}"
        )
