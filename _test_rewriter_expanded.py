import ollama

question = "Как Google определяет канонический URL и выбирает главную страницу среди дублей?"

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "system",
            "content": (
                "Подготовь поисковый запрос для русскоязычной SEO-базы знаний. "
                "Сохрани русский язык и исходный вопрос. "
                "Расширь запрос важными смысловыми терминами и синонимами, "
                "которые помогут найти объяснение механизма. "
                "Учитывай понятия: дублирующие страницы, похожий контент, "
                "группировка страниц в кластер, выбор канонической страницы. "
                "Не смещай запрос к инструкции по установке rel=canonical. "
                "Верни только один вопрос."
            ),
        },
        {"role": "user", "content": question},
    ],
    stream=False,
    options={"temperature": 0},
)

print("ORIGINAL:", question)
print("REWRITTEN:", response.message.content.strip())
