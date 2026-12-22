import json
import ollama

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
    format=schema,
    options={"temperature": 0},
    messages=[
        {
            "role": "system",
            "content": (
                "Оцени, насколько фрагмент полезен для ответа. "
                "0 — бесполезен; 1 — содержит хотя бы один полезный "
                "факт; 2 — даёт полный ответ."
            ),
        },
        {
            "role": "user",
            "content": (
                "Вопрос: Какие факторы Google учитывает при выборе "
                "канонического URL?\n"
                "Фрагмент: Google учитывает HTTPS и редиректы "
                "при оценке страниц сайта."
            ),
        },
    ],
)

print(response.message.content)
