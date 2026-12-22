import ollama

from agentic_seo_rag.config import settings


ABSTENTION = "В базе знаний не найдено информации, достаточной для ответа."


def generate_answer(
    question: str,
    search_results: list[dict],
    model: str = settings.llm_model,
) -> dict:
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    if not search_results:
        return {
            "answer": ABSTENTION,
            "sources": [],
        }

    context_blocks = []
    sources = []
    seen_sources = set()

    for index, result in enumerate(search_results, start=1):
        source = result["source"]
        chunk_id = result["id"]
        knowledge_base = result["knowledge_base"]

        context_blocks.append(
            f"[Источник {index}: {source}; ID: {chunk_id}; "
            f"База: {knowledge_base}]\n{result['text']}"
        )

        source_key = (source, chunk_id, knowledge_base)
        if source_key not in seen_sources:
            sources.append({
                "source": source,
                "id": chunk_id,
                "knowledge_base": knowledge_base,
            })
            seen_sources.add(source_key)

    context = "\n\n".join(context_blocks)

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Ты — SEO-эксперт. Отвечай на русском языке. "
                    "Используй исключительно предоставленные фрагменты "
                    "базы знаний. Не добавляй факты, которых нет "
                    "в контексте. Каждое существенное утверждение "
                    "подкрепляй ссылкой на источник в формате "
                    "[Источник N]. Если доказательств недостаточно, "
                    "прямо сообщи об этом. Если источники противоречат "
                    "друг другу, укажи на противоречие. "
                    "Не смешивай рекомендации Google и Яндекса."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Вопрос: {question}\n\n"
                    f"Контекст:\n{context}\n\n"
                    "Подготовь ответ строго на основе контекста."
                ),
            },
        ],
        stream=False,
    )

    answer = response.message.content.strip()

    if not answer:
        answer = ABSTENTION

    return {
        "answer": answer,
        "sources": sources,
    }
