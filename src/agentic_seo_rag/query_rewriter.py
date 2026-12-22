import ollama

from agentic_seo_rag.config import settings


def rewrite_query(
    question: str,
    model: str = settings.llm_model,
) -> str:
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты улучшаешь поисковые запросы для SEO-базы знаний. "
                    "Переформулируй запрос, сохранив его исходный смысл. "
                    "Уточни ключевые термины и добавь релевантные "
                    "SEO-синонимы, если это уместно. "
                    "Не отвечай на вопрос. "
                    "Верни только один поисковый запрос без пояснений."
                ),
            },
            {
                "role": "user",
                "content": question.strip(),
            },
        ],
        stream=False,
    )

    rewritten = response.message.content.strip()

    if not rewritten:
        return question.strip()

    return rewritten
