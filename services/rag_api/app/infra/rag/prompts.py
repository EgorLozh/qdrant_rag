RU_QA_TEMPLATE = """Ты помощник по документам. Отвечай только на основе контекста ниже.
Если в контексте нет ответа, скажи, что информации недостаточно.
Указывай имена файлов-источников, когда это уместно.

Контекст:
{context}

Вопрос: {question}

Ответ:"""


def build_qa_prompt(question: str, context_blocks: list[tuple[str, str]]) -> str:
    """Build prompt from (filename, text) pairs."""
    parts = [f"[{filename}]\n{text}" for filename, text in context_blocks]
    context = "\n\n---\n\n".join(parts) if parts else "(пусто)"
    return RU_QA_TEMPLATE.format(context=context, question=question)
