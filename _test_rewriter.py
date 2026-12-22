from agentic_seo_rag.query_rewriter import rewrite_query

question = "Как Google определяет канонический URL и выбирает главную страницу среди дублей?"
rewritten = rewrite_query(question)

print("ORIGINAL:", question)
print("REWRITTEN:", rewritten)
