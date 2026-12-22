import ollama

question = "Как Google определяет канонический URL и выбирает главную страницу среди дублей?"

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[
        {
            "role": "system",
            "content": (
                "Переформулируй поисковый запрос для поиска по русскоязычной "
                "базе знаний. Обязательно сохрани русский язык. "
                "Сохрани исходный смысл и форму вопроса. "
                "Не превращай вопрос в заголовок. "
                "Не добавляй новые темы. Верни только один вопрос."
            ),
        },
        {"role": "user", "content": question},
    ],
    stream=False,
    options={"temperature": 0},
)

print("ORIGINAL:", question)
print("REWRITTEN:", response.message.content.strip())
